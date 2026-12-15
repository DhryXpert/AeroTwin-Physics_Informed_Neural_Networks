"""Experiment & artifact registry with SHA-256 integrity tracking."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .base_storage import StorageBackend, compute_sha256, verify_sha256


@dataclass
class ArtifactRecord:
    """Metadata and integrity record for a single stored artifact."""

    relative_path: str
    kind: str
    sha256: str
    size_bytes: int
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


class ArtifactRegistry:
    """Tracks experiment manifests and verifies SHA-256 integrity across storage modes."""

    INDEX_PATH = "experiments/registry_index.json"

    def __init__(self, backend: StorageBackend) -> None:
        self.backend = backend

    def _load_index(self) -> dict[str, Any]:
        if not self.backend.exists(self.INDEX_PATH):
            return {"experiments": {}}
        raw = self.backend.read_bytes(self.INDEX_PATH).decode("utf-8")
        return json.loads(raw)

    def _save_index(self, index: dict[str, Any]) -> None:
        encoded = json.dumps(index, indent=2, default=str).encode("utf-8")
        self.backend.write_bytes(self.INDEX_PATH, encoded)

    def register_artifact(
        self,
        experiment_id: str,
        relative_path: str,
        kind: str,
        local_file: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactRecord:
        """Record an artifact's SHA-256 digest and size under experiment_id."""
        file_path = Path(local_file)
        if not file_path.is_file():
            raise FileNotFoundError(f"Cannot register missing file: {file_path}")

        record = ArtifactRecord(
            relative_path=Path(relative_path).as_posix(),
            kind=kind,
            sha256=compute_sha256(file_path),
            size_bytes=file_path.stat().st_size,
            created_at=datetime.now(timezone.utc).isoformat(),
            metadata=metadata or {},
        )

        index = self._load_index()
        exp = index["experiments"].setdefault(
            experiment_id,
            {
                "experiment_id": experiment_id,
                "created_at": record.created_at,
                "artifacts": {},
            },
        )
        exp["updated_at"] = record.created_at
        exp["artifacts"][record.relative_path] = asdict(record)
        self._save_index(index)
        return record

    def list_experiments(self) -> list[dict[str, Any]]:
        """Return summary list of registered experiments."""
        index = self._load_index()
        return list(index["experiments"].values())

    def get_experiment(self, experiment_id: str) -> dict[str, Any]:
        """Return manifest for a given experiment_id."""
        index = self._load_index()
        if experiment_id not in index["experiments"]:
            raise KeyError(f"Experiment not found in registry: {experiment_id}")
        return index["experiments"][experiment_id]

    def verify_experiment(self, experiment_id: str, root_dir: str | Path) -> dict[str, bool]:
        """Verify existence and SHA-256 integrity of every artifact in an experiment."""
        exp = self.get_experiment(experiment_id)
        root = Path(root_dir)
        results: dict[str, bool] = {}
        for rel_path, info in exp["artifacts"].items():
            results[rel_path] = verify_sha256(root / rel_path, info["sha256"])
        return results
