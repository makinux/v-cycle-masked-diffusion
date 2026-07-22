"""Holdout-H remains inaccessible until a registered G0b unlock."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from uuid import uuid4

import pytest

from phase0.src.data import (
    HoldoutAccessError,
    HoldoutLoader,
    ManifestError,
    create_manifest,
    split_document_ids,
    verify_manifest,
)


@pytest.fixture()
def workspace_tmp() -> Path:
    """Workspace-local temp path (pytest's 0o700 temp ACL breaks on Win 3.14)."""

    path = Path("phase0/tests/.runtime") / uuid4().hex
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path)


def test_holdout_requires_unlock_token_and_allowlist(workspace_tmp: Path) -> None:
    splits = split_document_ids(
        [f"doc-{i}" for i in range(8)],
        tuning_size=2,
        eval_size=2,
        holdout_size=2,
        seed=9,
    )
    manifest_path = workspace_tmp / "manifest.json"
    create_manifest(splits, manifest_path)
    allowed = splits.holdout[0]
    blocked = splits.holdout[1]
    loader = HoldoutLoader(
        {allowed: "secret payload", blocked: "other payload"},
        manifest_path=manifest_path,
        allowlist=[allowed],
        unlock_token_sha256=HoldoutLoader.token_digest("registered-g0b-commit"),
        access_log=workspace_tmp / "access.jsonl",
    )
    with pytest.raises(HoldoutAccessError):
        loader.load(allowed)
    with pytest.raises(HoldoutAccessError):
        loader.load(allowed, unlock_token="wrong")
    with pytest.raises(HoldoutAccessError):
        loader.load(blocked, unlock_token="registered-g0b-commit")
    assert loader.load(allowed, unlock_token="registered-g0b-commit") == "secret payload"
    assert "G0b" in (workspace_tmp / "access.jsonl").read_text(encoding="utf-8")


def test_manifest_detects_manifest_and_document_tampering(workspace_tmp: Path) -> None:
    splits = split_document_ids(["a", "b", "c"], tuning_size=1, eval_size=1, holdout_size=1, seed=1)
    documents = {"a": b"alpha", "b": b"beta", "c": b"gamma"}
    path = workspace_tmp / "manifest.json"
    create_manifest(splits, path, documents=documents)
    verify_manifest(path, expected_splits=splits, documents=documents)

    changed_documents = dict(documents)
    changed_documents["a"] = b"changed"
    with pytest.raises(ManifestError, match="document SHA-256 mismatch"):
        verify_manifest(path, documents=changed_documents)

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["splits"]["holdout"][0] = "intruder"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ManifestError, match="manifest SHA-256 mismatch"):
        verify_manifest(path)
