"""Unified StorageManager with automatic 3-mode fallback (Drive Mount -> Drive API -> Local)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import torch

from .artifact_registry import ArtifactRegistry
from .base_storage import StorageBackend, StorageMode
from .google_drive_storage import (
    AuthDiagnostic,
    GoogleDriveApiBackend,
    GoogleDriveMountBackend,
    diagnose_colab_auth,
    is_colab_runtime,
)
from .local_storage import LocalStorageBackend


class StorageManager:
    """
    High-level AeroTwin storage orchestrator.

    Automatically selects:
      1. Mode A: Google Drive Mount (/content/drive/MyDrive/AeroTwin) if mounted.
      2. Mode B: Google Drive API if legitimate credentials are available.
      3. Mode C: Local Colab/Dev Storage (/content/AeroTwin_Artifacts or ./artifacts/AeroTwin_Artifacts).
    """

    def __init__(
        self,
        drive_root: str | Path = "/content/drive/MyDrive/AeroTwin",
        local_root: str | Path | None = None,
        preferred_mode: StorageMode | None = None,
    ) -> None:
        if local_root is None:
            local_root = (
                "/content/AeroTwin_Artifacts"
                if is_colab_runtime()
                else "./artifacts/AeroTwin_Artifacts"
            )

        self.drive_root = Path(drive_root)
        self.local_root = Path(local_root)
        self.diagnostic: AuthDiagnostic = diagnose_colab_auth()
        self.backend: StorageBackend = self._init_backend(preferred_mode)
        self.registry = ArtifactRegistry(self.backend)

    def _init_backend(self, preferred_mode: StorageMode | None) -> StorageBackend:
        chosen = preferred_mode or self.diagnostic.recommended_mode

        if chosen == StorageMode.DRIVE_MOUNT:
            try:
                return GoogleDriveMountBackend(self.drive_root)
            except Exception:
                chosen = StorageMode.DRIVE_API

        if chosen == StorageMode.DRIVE_API:
            try:
                return GoogleDriveApiBackend(staging_dir=self.local_root)
            except Exception:
                chosen = StorageMode.LOCAL_COLAB

        return LocalStorageBackend(self.local_root)

    @property
    def mode(self) -> StorageMode:
        return self.backend.mode

    @property
    def active_root(self) -> Path:
        if isinstance(self.backend, LocalStorageBackend):
            return self.backend.root
        return self.local_root.resolve()

    def save_checkpoint(
        self,
        experiment_id: str,
        checkpoint_payload: dict[str, Any],
        tag: str = "latest",
        filename: str | None = None,
    ) -> Path:
        """Atomically save a PyTorch training checkpoint and register its SHA-256."""
        fname = filename or f"{experiment_id}_{tag}.pt"
        rel = f"checkpoints/{tag}/{fname}"
        local_tmp = self.active_root / f".tmp_{fname}"
        local_tmp.parent.mkdir(parents=True, exist_ok=True)
        try:
            torch.save(checkpoint_payload, local_tmp)
            stored_path = self.backend.write_bytes(rel, local_tmp.read_bytes())
        finally:
            if local_tmp.exists():
                local_tmp.unlink(missing_ok=True)

        self.registry.register_artifact(
            experiment_id=experiment_id,
            relative_path=rel,
            kind="checkpoint",
            local_file=stored_path,
            metadata={"tag": tag, "epoch": checkpoint_payload.get("epoch")},
        )
        return stored_path

    def load_checkpoint(
        self,
        relative_path: str,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        """Load a PyTorch checkpoint safely across CPU and CUDA devices."""
        raw = self.backend.read_bytes(relative_path)
        local_tmp = self.active_root / ".tmp_load_ckpt.pt"
        local_tmp.parent.mkdir(parents=True, exist_ok=True)
        try:
            local_tmp.write_bytes(raw)
            return torch.load(local_tmp, map_location=map_location, weights_only=False)
        finally:
            if local_tmp.exists():
                local_tmp.unlink(missing_ok=True)

    def save_json(
        self,
        experiment_id: str,
        relative_path: str,
        payload: dict[str, Any] | list[Any],
        kind: str = "metadata",
    ) -> Path:
        encoded = json.dumps(payload, indent=2, default=str).encode("utf-8")
        stored = self.backend.write_bytes(relative_path, encoded)
        self.registry.register_artifact(experiment_id, relative_path, kind, stored)
        return stored

    def save_csv(
        self,
        experiment_id: str,
        relative_path: str,
        rows: list[dict[str, Any]],
        kind: str = "log",
    ) -> Path:
        if not rows:
            content = b""
        else:
            import io

            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
            content = buf.getvalue().encode("utf-8")
        stored = self.backend.write_bytes(relative_path, content)
        self.registry.register_artifact(experiment_id, relative_path, kind, stored)
        return stored

    def save_figure(
        self,
        experiment_id: str,
        relative_path: str,
        fig: Any,
        dpi: int = 150,
    ) -> Path:
        import io

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        stored = self.backend.write_bytes(relative_path, buf.getvalue())
        self.registry.register_artifact(experiment_id, relative_path, "plot", stored)
        return stored

    def create_zip_backup(self, experiment_id: str | None = None) -> tuple[Path, str]:
        """Create a downloadable ZIP backup of all artifacts (or a single experiment)."""
        local = LocalStorageBackend(self.active_root)
        zip_name = f"{experiment_id}_backup.zip" if experiment_id else "aerotwin_backup.zip"
        return local.create_zip_backup(f"experiments/{zip_name}")

    def restore_zip_backup(self, zip_path: str | Path) -> list[str]:
        """Restore artifacts from a previously exported ZIP archive."""
        local = LocalStorageBackend(self.active_root)
        return local.restore_zip_backup(zip_path)

    def download_in_colab(self, file_path: str | Path) -> bool:
        """Trigger browser download when in Google Colab; returns False outside Colab."""
        if not is_colab_runtime():
            return False
        try:
            from google.colab import files  # type: ignore

            files.download(str(file_path))
            return True
        except Exception:
            return False

    def list_experiments(self) -> list[dict[str, Any]]:
        return self.registry.list_experiments()

    def verify_experiment(self, experiment_id: str) -> dict[str, bool]:
        return self.registry.verify_experiment(experiment_id, self.active_root)
