"""Local filesystem storage backend (Colab Mode C and local development)."""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from .base_storage import AEROTWIN_SUBDIRS, StorageBackend, StorageMode, compute_sha256


class LocalStorageBackend(StorageBackend):
    """Atomic local-disk storage supporting Colab /content/AeroTwin_Artifacts and dev dirs."""

    mode: StorageMode = StorageMode.LOCAL_COLAB

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir).resolve()
        self.ensure_structure()

    def ensure_structure(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        for rel in AEROTWIN_SUBDIRS:
            (self.root / rel).mkdir(parents=True, exist_ok=True)
        return self.root

    def resolve_path(self, relative_path: str) -> Path:
        target = (self.root / relative_path).resolve()
        if self.root not in target.parents and target != self.root:
            raise ValueError(f"Path escapes storage root: {relative_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def write_bytes(self, relative_path: str, data: bytes) -> Path:
        target = self.resolve_path(relative_path)
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_aero_")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return target

    def write_file_atomic(self, relative_path: str, source_file: str | Path) -> Path:
        src = Path(source_file)
        if not src.is_file():
            raise FileNotFoundError(f"Source file does not exist: {src}")
        return self.write_bytes(relative_path, src.read_bytes())

    def read_bytes(self, relative_path: str) -> bytes:
        target = self.resolve_path(relative_path)
        if not target.is_file():
            raise FileNotFoundError(f"Stored artifact not found: {target}")
        return target.read_bytes()

    def exists(self, relative_path: str) -> bool:
        try:
            return self.resolve_path(relative_path).is_file()
        except ValueError:
            return False

    def list_files(self, relative_prefix: str = "") -> list[str]:
        base = self.resolve_path(relative_prefix) if relative_prefix else self.root
        if not base.exists():
            return []
        files: list[str] = []
        for item in sorted(base.rglob("*")):
            if item.is_file():
                files.append(item.relative_to(self.root).as_posix())
        return files

    def save_json(self, relative_path: str, payload: dict[str, Any] | list[Any]) -> Path:
        encoded = json.dumps(payload, indent=2, sort_keys=False, default=str).encode("utf-8")
        return self.write_bytes(relative_path, encoded)

    def load_json(self, relative_path: str) -> Any:
        return json.loads(self.read_bytes(relative_path).decode("utf-8"))

    def create_zip_backup(
        self,
        zip_relative_path: str = "experiments/aerotwin_backup.zip",
        include_prefixes: tuple[str, ...] | None = None,
    ) -> tuple[Path, str]:
        """Package artifacts into a ZIP archive and return (zip_path, sha256)."""
        zip_target = self.resolve_path(zip_relative_path)
        fd, tmp_name = tempfile.mkstemp(dir=str(zip_target.parent), prefix=".tmp_zip_")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for rel in self.list_files():
                    name = Path(rel).name
                    if rel == zip_relative_path or name.startswith(".tmp_") or rel.endswith(".zip"):
                        continue
                    if include_prefixes and not any(rel.startswith(p) for p in include_prefixes):
                        continue
                    zf.write(self.root / rel, arcname=rel)
            os.replace(tmp_path, zip_target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return zip_target, compute_sha256(zip_target)

    def restore_zip_backup(self, zip_path: str | Path) -> list[str]:
        """Safely restore a previously downloaded AeroTwin ZIP archive into root."""
        src = Path(zip_path)
        if not src.is_file():
            raise FileNotFoundError(f"Backup ZIP not found: {src}")
        restored: list[str] = []
        with zipfile.ZipFile(src, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                target = self.resolve_path(member.filename)
                with zf.open(member, "r") as src_stream:
                    self.write_bytes(target.relative_to(self.root).as_posix(), src_stream.read())
                restored.append(member.filename)
        return restored

    def get_metadata(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "root": str(self.root),
            "file_count": len(self.list_files()),
        }
