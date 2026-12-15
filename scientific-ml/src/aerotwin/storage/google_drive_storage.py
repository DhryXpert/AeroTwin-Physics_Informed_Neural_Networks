"""Google Drive Mount (Mode A) and Google Drive API (Mode B) storage backends."""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base_storage import AEROTWIN_SUBDIRS, StorageBackend, StorageMode
from .local_storage import LocalStorageBackend


@dataclass
class AuthDiagnostic:
    """Structured diagnostic result for Colab / Google Drive authentication checks."""

    in_colab: bool
    drive_mounted: bool
    drive_api_available: bool
    reason: str
    recommended_mode: StorageMode


def is_colab_runtime() -> bool:
    """Return True if executing inside a Google Colab runtime."""
    try:
        import google.colab  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return bool(os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"))


def diagnose_colab_auth(drive_mount_point: str = "/content/drive") -> AuthDiagnostic:
    """Inspect runtime & Drive state WITHOUT triggering failing interactive auth loops."""
    in_colab = is_colab_runtime()
    mount_path = Path(drive_mount_point)
    mydrive = mount_path / "MyDrive"
    mounted = mydrive.exists() and os.path.ismount(mount_path)

    if mounted:
        return AuthDiagnostic(
            in_colab=in_colab,
            drive_mounted=True,
            drive_api_available=True,
            reason="Google Drive is already mounted at /content/drive/MyDrive.",
            recommended_mode=StorageMode.DRIVE_MOUNT,
        )

    api_ok, api_reason = check_drive_api_credentials()
    if api_ok:
        return AuthDiagnostic(
            in_colab=in_colab,
            drive_mounted=False,
            drive_api_available=True,
            reason=api_reason,
            recommended_mode=StorageMode.DRIVE_API,
        )

    if in_colab:
        reason = (
            "Google Drive is not mounted and no Drive API credentials are active. "
            "Falling back to Mode C (/content/AeroTwin_Artifacts/). "
            "If drive.mount fails with 'credential propagation was unsuccessful', "
            "third-party cookies, browser privacy shields, or Workspace policies are blocking "
            "Colab's OAuth bridge."
        )
    else:
        reason = (
            "Running outside Google Colab without Drive API credentials; "
            "using local filesystem storage."
        )

    return AuthDiagnostic(
        in_colab=in_colab,
        drive_mounted=False,
        drive_api_available=False,
        reason=reason,
        recommended_mode=StorageMode.LOCAL_COLAB,
    )


def attempt_drive_mount(
    mount_point: str = "/content/drive",
    force_remount: bool = False,
) -> tuple[bool, str]:
    """
    Attempt Mode A drive.mount() ONLY when explicitly invoked by the user.
    Never retries in a loop and never crashes the notebook on failure.
    """
    mount_path = Path(mount_point)
    if (mount_path / "MyDrive").exists() and not force_remount:
        return True, f"Google Drive already mounted at {mount_point}."

    if not is_colab_runtime():
        return False, "Not running inside Google Colab; drive.mount is unavailable."

    try:
        from google.colab import drive  # type: ignore

        drive.mount(mount_point, force_remount=force_remount)
        if (mount_path / "MyDrive").exists():
            return True, f"Google Drive mounted successfully at {mount_point}."
        return False, "drive.mount returned without creating MyDrive."
    except Exception as exc:
        msg = str(exc)
        explanation = (
            f"Google Drive mount failed ({type(exc).__name__}: {msg}). "
            "Common causes: third-party cookies blocked in browser, incognito mode, "
            "ad/tracker blockers interfering with accounts.google.com, or cancelled OAuth popup. "
            "AeroTwin will continue safely in Mode C (local storage + ZIP download)."
        )
        return False, explanation


def check_drive_api_credentials() -> tuple[bool, str]:
    """Check whether legitimate Google Drive API credentials are already available."""
    try:
        import google.auth  # type: ignore
        from googleapiclient.discovery import build  # type: ignore
    except ImportError:
        return False, "google-auth or google-api-python-client not installed."

    try:
        creds, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/drive.file"]
        )
        if creds is None:
            return False, "No Application Default Credentials found."
        service = build("drive", "v3", credentials=creds, cache_discovery=False)
        service.about().get(fields="user(emailAddress)").execute()
        return True, "Google Drive API credentials verified."
    except Exception as exc:
        return False, f"Google Drive API unavailable ({type(exc).__name__}: {exc})."


class GoogleDriveMountBackend(LocalStorageBackend):
    """Mode A backend storing files under /content/drive/MyDrive/AeroTwin/."""

    mode: StorageMode = StorageMode.DRIVE_MOUNT

    def __init__(self, drive_root: str | Path = "/content/drive/MyDrive/AeroTwin") -> None:
        root = Path(drive_root)
        if not root.parent.exists():
            raise RuntimeError(
                f"Google Drive mount parent does not exist: {root.parent}. "
                "Mount Drive first or switch to Mode C."
            )
        super().__init__(root)


class GoogleDriveApiBackend(StorageBackend):
    """
    Mode B backend using Google Drive API v3 when legitimate credentials exist.
    Uses a local staging cache for atomic PyTorch I/O and syncs to Drive folder 'AeroTwin'.
    """

    mode: StorageMode = StorageMode.DRIVE_API

    def __init__(
        self,
        staging_dir: str | Path = "/content/AeroTwin_Artifacts",
        drive_folder_name: str = "AeroTwin",
    ) -> None:
        import google.auth  # type: ignore
        from googleapiclient.discovery import build  # type: ignore

        creds, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/drive.file"]
        )
        self._service = build("drive", "v3", credentials=creds, cache_discovery=False)
        self._local_cache = LocalStorageBackend(staging_dir)
        self._folder_name = drive_folder_name
        self._root_folder_id = self._get_or_create_folder(drive_folder_name, parent_id=None)
        self.ensure_structure()

    def _get_or_create_folder(self, name: str, parent_id: str | None) -> str:
        query = (
            f"name='{name}' and mimeType='application/vnd.google-apps.folder' "
            "and trashed=false"
        )
        if parent_id:
            query += f" and '{parent_id}' in parents"
        resp = self._service.files().list(q=query, fields="files(id, name)", pageSize=1).execute()
        files = resp.get("files", [])
        if files:
            return files[0]["id"]
        meta: dict[str, Any] = {
            "name": name,
            "mimeType": "application/vnd.google-apps.folder",
        }
        if parent_id:
            meta["parents"] = [parent_id]
        created = self._service.files().create(body=meta, fields="id").execute()
        return created["id"]

    def _ensure_drive_path(self, relative_dir: str) -> str:
        parent_id = self._root_folder_id
        for part in Path(relative_dir).parts:
            if part in ("", "."):
                continue
            parent_id = self._get_or_create_folder(part, parent_id=parent_id)
        return parent_id

    def ensure_structure(self) -> Path:
        root = self._local_cache.ensure_structure()
        for rel in AEROTWIN_SUBDIRS:
            self._ensure_drive_path(rel)
        return root

    def write_bytes(self, relative_path: str, data: bytes) -> Path:
        from googleapiclient.http import MediaIoBaseUpload  # type: ignore

        local_path = self._local_cache.write_bytes(relative_path, data)
        rel_posix = Path(relative_path).as_posix()
        parent_rel = Path(rel_posix).parent.as_posix()
        parent_id = self._ensure_drive_path("" if parent_rel == "." else parent_rel)
        file_name = Path(rel_posix).name

        media = MediaIoBaseUpload(io.BytesIO(data), mimetype="application/octet-stream", resumable=True)
        existing = (
            self._service.files()
            .list(
                q=f"name='{file_name}' and '{parent_id}' in parents and trashed=false",
                fields="files(id)",
                pageSize=1,
            )
            .execute()
            .get("files", [])
        )
        if existing:
            self._service.files().update(fileId=existing[0]["id"], media_body=media).execute()
        else:
            self._service.files().create(
                body={"name": file_name, "parents": [parent_id]},
                media_body=media,
                fields="id",
            ).execute()
        return local_path

    def read_bytes(self, relative_path: str) -> bytes:
        if self._local_cache.exists(relative_path):
            return self._local_cache.read_bytes(relative_path)
        from googleapiclient.http import MediaIoBaseDownload  # type: ignore

        rel_posix = Path(relative_path).as_posix()
        parent_rel = Path(rel_posix).parent.as_posix()
        parent_id = self._ensure_drive_path("" if parent_rel == "." else parent_rel)
        file_name = Path(rel_posix).name
        items = (
            self._service.files()
            .list(
                q=f"name='{file_name}' and '{parent_id}' in parents and trashed=false",
                fields="files(id)",
                pageSize=1,
            )
            .execute()
            .get("files", [])
        )
        if not items:
            raise FileNotFoundError(f"Drive API file not found: {relative_path}")
        request = self._service.files().get_media(fileId=items[0]["id"])
        buf = io.BytesIO()
        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        content = buf.getvalue()
        self._local_cache.write_bytes(relative_path, content)
        return content

    def exists(self, relative_path: str) -> bool:
        return self._local_cache.exists(relative_path)

    def list_files(self, relative_prefix: str = "") -> list[str]:
        return self._local_cache.list_files(relative_prefix)

    def get_metadata(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "drive_folder": self._folder_name,
            "drive_folder_id": self._root_folder_id,
            "local_cache": str(self._local_cache.root),
        }
