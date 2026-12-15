"""AeroTwin resilient 3-mode storage package."""

from .artifact_registry import ArtifactRecord, ArtifactRegistry
from .base_storage import AEROTWIN_SUBDIRS, StorageBackend, StorageMode, compute_sha256, verify_sha256
from .google_drive_storage import (
    AuthDiagnostic,
    GoogleDriveApiBackend,
    GoogleDriveMountBackend,
    attempt_drive_mount,
    check_drive_api_credentials,
    diagnose_colab_auth,
    is_colab_runtime,
)
from .local_storage import LocalStorageBackend
from .storage_manager import StorageManager

__all__ = [
    "AEROTWIN_SUBDIRS",
    "ArtifactRecord",
    "ArtifactRegistry",
    "AuthDiagnostic",
    "GoogleDriveApiBackend",
    "GoogleDriveMountBackend",
    "LocalStorageBackend",
    "StorageBackend",
    "StorageManager",
    "StorageMode",
    "attempt_drive_mount",
    "check_drive_api_credentials",
    "compute_sha256",
    "diagnose_colab_auth",
    "is_colab_runtime",
    "verify_sha256",
]
