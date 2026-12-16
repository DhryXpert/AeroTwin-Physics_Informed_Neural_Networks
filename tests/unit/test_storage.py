"""Unit tests for AeroTwin 3-mode storage, ZIP backup/restore, and SHA-256 integrity."""

from __future__ import annotations

from pathlib import Path

from aerotwin.storage import (
    AEROTWIN_SUBDIRS,
    LocalStorageBackend,
    StorageManager,
    StorageMode,
    compute_sha256,
    verify_sha256,
)


def test_local_storage_structure_and_atomic_write(tmp_path: Path) -> None:
    backend = LocalStorageBackend(tmp_path / "AeroTwin_Artifacts")
    for rel in AEROTWIN_SUBDIRS:
        assert (backend.root / rel).is_dir()

    target = backend.write_bytes("logs/test.txt", b"aerotwin-hello")
    assert target.is_file()
    assert backend.read_bytes("logs/test.txt") == b"aerotwin-hello"


def test_sha256_integrity_and_tamper_detection(tmp_path: Path) -> None:
    manager = StorageManager(local_root=tmp_path / "Artifacts", preferred_mode=StorageMode.LOCAL_COLAB)
    assert manager.mode == StorageMode.LOCAL_COLAB

    saved = manager.save_json("exp_01", "validation/metrics.json", {"mae": 0.12}, kind="validation")
    digest = compute_sha256(saved)
    assert verify_sha256(saved, digest)

    integrity = manager.verify_experiment("exp_01")
    assert integrity["validation/metrics.json"] is True

    # Simulate file corruption and verify detection
    saved.write_text('{"mae": 999.0}', encoding="utf-8")
    integrity_after = manager.verify_experiment("exp_01")
    assert integrity_after["validation/metrics.json"] is False


def test_zip_backup_and_restore(tmp_path: Path) -> None:
    src_root = tmp_path / "Session1"
    mgr1 = StorageManager(local_root=src_root, preferred_mode=StorageMode.LOCAL_COLAB)
    mgr1.save_json("exp_zip", "exports/metadata/info.json", {"version": 1})

    zip_path, zip_sha = mgr1.create_zip_backup("exp_zip")
    assert zip_path.is_file()
    assert verify_sha256(zip_path, zip_sha)

    dst_root = tmp_path / "Session2"
    mgr2 = StorageManager(local_root=dst_root, preferred_mode=StorageMode.LOCAL_COLAB)
    restored = mgr2.restore_zip_backup(zip_path)
    assert "exports/metadata/info.json" in restored
    assert (dst_root / "exports/metadata/info.json").is_file()
