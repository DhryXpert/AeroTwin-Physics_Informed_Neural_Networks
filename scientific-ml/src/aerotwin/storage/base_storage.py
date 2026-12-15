"""Base storage abstractions, directory layout, and integrity utilities for AeroTwin."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path
from typing import Any


class StorageMode(str, Enum):
    """Supported AeroTwin persistence modes."""

    DRIVE_MOUNT = "mode_a_drive_mount"
    DRIVE_API = "mode_b_drive_api"
    LOCAL_COLAB = "mode_c_local_storage"


AEROTWIN_SUBDIRS: tuple[str, ...] = (
    "datasets/raw",
    "datasets/processed",
    "datasets/synthetic",
    "checkpoints/latest",
    "checkpoints/best",
    "checkpoints/archived",
    "experiments",
    "logs",
    "plots",
    "validation",
    "exports/model",
    "exports/metadata",
    "exports/inference_samples",
)


def compute_sha256(file_path: str | Path, chunk_size: int = 65536) -> str:
    """Compute hex SHA-256 digest of a file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cannot compute SHA-256; file not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(file_path: str | Path, expected_sha256: str) -> bool:
    """Return True if the file exists and matches expected_sha256."""
    path = Path(file_path)
    if not path.is_file():
        return False
    return compute_sha256(path).lower() == expected_sha256.strip().lower()


class StorageBackend(ABC):
    """Abstract interface implemented by all AeroTwin storage backends."""

    mode: StorageMode

    @abstractmethod
    def ensure_structure(self) -> Path:
        """Create the standard AeroTwin directory hierarchy and return root."""

    @abstractmethod
    def write_bytes(self, relative_path: str, data: bytes) -> Path:
        """Persist raw bytes atomically at relative_path."""

    @abstractmethod
    def read_bytes(self, relative_path: str) -> bytes:
        """Read raw bytes from relative_path."""

    @abstractmethod
    def exists(self, relative_path: str) -> bool:
        """Check whether relative_path exists in storage."""

    @abstractmethod
    def list_files(self, relative_prefix: str = "") -> list[str]:
        """List stored relative paths under relative_prefix."""

    @abstractmethod
    def get_metadata(self) -> dict[str, Any]:
        """Return backend diagnostic metadata."""
