"""Synthetic-manifest checks for the A0R eval-pool extension."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shutil
from uuid import uuid4

import pytest

from phase0.scripts.extend_eval_pool import (
    canonical_json_bytes,
    document_id_from_path,
    extend_eval_pool,
    file_sha256,
)
from phase0.src.data import create_manifest, verify_manifest


@pytest.fixture()
def workspace_tmp() -> Path:
    path = Path("phase0/tests/.runtime") / uuid4().hex
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path)


def _create_synthetic_manifest(path: Path, prefix: str) -> dict[str, object]:
    splits = {
        "tuning": [f"{prefix}:tuning"],
        "eval": [f"{prefix}:eval"],
        "holdout": [f"{prefix}:holdout"],
    }
    documents = {
        doc_id: f"payload:{doc_id}".encode("utf-8")
        for ids in splits.values()
        for doc_id in ids
    }
    return create_manifest(splits, path, documents=documents)


def test_eval_extension_preserves_frozen_splits_and_appends_valid_hashes(
    workspace_tmp: Path,
) -> None:
    data_dir = workspace_tmp / "data"
    corpus_dir = data_dir / "corpus"
    cache_dir = data_dir / "cache"
    corpus_dir.mkdir(parents=True)
    cache_dir.mkdir()

    old_4096 = _create_synthetic_manifest(
        data_dir / "manifest_L4096.json", "l4096"
    )
    old_2048 = _create_synthetic_manifest(
        data_dir / "manifest_L2048.json", "l2048"
    )
    _create_synthetic_manifest(data_dir / "manifest_L8192.json", "l8192")
    _create_synthetic_manifest(data_dir / "manifest_prompts.json", "prompts")

    # This corpus document is already in another manifest and must never be a
    # candidate, even though its measured length would qualify.
    already_assigned = "fineweb_edu:sample-10BT:train:001"
    manifest_8192_path = data_dir / "manifest_L8192.json"
    manifest_8192 = json.loads(manifest_8192_path.read_text(encoding="utf-8"))
    manifest_8192["splits"]["eval"].append(already_assigned)
    create_manifest(
        manifest_8192["splits"],
        manifest_8192_path,
        documents={
            **{
                doc_id: f"payload:{doc_id}".encode("utf-8")
                for ids in manifest_8192["splits"].values()
                for doc_id in ids
                if doc_id != already_assigned
            },
            already_assigned: b"assigned elsewhere",
        },
    )

    payloads = {
        "001": b"assigned elsewhere",
        "002": b"first long candidate",
        "003": b"second long candidate",
        "004": b"medium candidate",
        "005": b"too short",
    }
    lengths = {"001": 9000, "002": 5000, "003": 4900, "004": 3000, "005": 1000}
    for suffix, payload in payloads.items():
        (corpus_dir / f"fineweb_edu_sample-10BT_train_{suffix}.txt").write_bytes(
            payload
        )

    unchanged_other_manifest_sha = file_sha256(manifest_8192_path)

    def fake_length_measure(path: Path) -> dict[str, int]:
        suffix = document_id_from_path(path).rsplit(":", 1)[-1]
        return {"llada": lengths[suffix] + 10, "qwen2_5_proxy": lengths[suffix]}

    log_path = data_dir / "eval_extension_log.json"
    log = extend_eval_pool(
        data_dir=data_dir,
        corpus_dir=corpus_dir,
        cache_dir=cache_dir,
        log_path=log_path,
        target_eval_size=2,
        length_measure=fake_length_measure,
    )

    new_4096 = verify_manifest(data_dir / "manifest_L4096.json")
    new_2048 = verify_manifest(data_dir / "manifest_L2048.json")
    added_4096 = "fineweb_edu:sample-10BT:train:002"
    # Long candidates not used by L4096 remain eligible for the following
    # L2048 step, so 003 precedes the medium 004 candidate lexicographically.
    added_2048 = "fineweb_edu:sample-10BT:train:003"
    assert new_4096["splits"]["eval"] == old_4096["splits"]["eval"] + [
        added_4096
    ]
    assert new_2048["splits"]["eval"] == old_2048["splits"]["eval"] + [
        added_2048
    ]

    for old, new in ((old_4096, new_4096), (old_2048, new_2048)):
        for split in ("tuning", "holdout"):
            assert canonical_json_bytes(old["splits"][split]) == canonical_json_bytes(
                new["splits"][split]
            )
            assert old["split_sha256"][split] == new["split_sha256"][split]
            for doc_id in old["splits"][split]:
                assert (
                    old["document_sha256"][doc_id]
                    == new["document_sha256"][doc_id]
                )
        for doc_id, digest in old["document_sha256"].items():
            assert new["document_sha256"][doc_id] == digest

    assert new_4096["document_sha256"][added_4096] == sha256(
        payloads["002"]
    ).hexdigest()
    assert new_2048["document_sha256"][added_2048] == sha256(
        payloads["003"]
    ).hexdigest()
    assert file_sha256(manifest_8192_path) == unchanged_other_manifest_sha

    written_log = json.loads(log_path.read_text(encoding="utf-8"))
    assert written_log == log
    assert written_log["unassigned_document_count"] == 4
    assert len(written_log["unassigned_documents"]) == 4
    assert [item["document_id"] for item in written_log["unassigned_documents"]] == [
        f"fineweb_edu:sample-10BT:train:{suffix}"
        for suffix in ("002", "003", "004", "005")
    ]
    for name in ("manifest_L4096.json", "manifest_L2048.json"):
        result = written_log["manifests"][name]
        assert result["added_count"] == 1
        assert result["shortfall"] == 0
        assert all(result["invariants"].values())
        assert result["new_manifest"]["file_sha256"] == file_sha256(
            data_dir / name
        )

    file_hashes = {
        name: file_sha256(data_dir / name)
        for name in (
            "manifest_L4096.json",
            "manifest_L2048.json",
            "eval_extension_log.json",
        )
    }
    repeated = extend_eval_pool(
        data_dir=data_dir,
        corpus_dir=corpus_dir,
        cache_dir=cache_dir,
        log_path=log_path,
        target_eval_size=2,
        length_measure=lambda _path: pytest.fail(
            "idempotent rerun must not remeasure token lengths"
        ),
    )
    assert repeated == written_log
    assert {
        name: file_sha256(data_dir / name) for name in file_hashes
    } == file_hashes
