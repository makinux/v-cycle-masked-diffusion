"""Regression tests for bounded-memory trajectory cache access."""

from __future__ import annotations

from pathlib import Path

import pytest

from phase0.src.trajectory_cache import LazyTrajectoryCache


def test_lazy_trajectory_cache_holds_at_most_one_payload() -> None:
    trajectory_count = 9
    cache_path = Path(__file__)
    rows: list[dict[str, object]] = []
    for index in range(trajectory_count):
        rows.append(
            {
                "trajectory_index": index,
                "document_id": f"doc-{index}",
                "cache_path": str(cache_path),
                "cache_sha256": "0" * 64,
            }
        )

    active = 0
    peak_active = 0
    loads: list[Path] = []
    releases = 0
    verifications: list[Path] = []

    def load_payload(path: Path) -> dict[str, object]:
        nonlocal active, peak_active
        loads.append(path)
        active += 1
        peak_active = max(peak_active, active)
        index = (len(loads) - 1) % trajectory_count
        return {
            "trajectory_index": index,
            "document_id": f"doc-{index}",
            "large_payload": bytearray(1024),
        }

    def release_payload(_payload: dict[str, object]) -> None:
        nonlocal active, releases
        active -= 1
        releases += 1

    def verify_digest(path: Path) -> str:
        verifications.append(path)
        return "0" * 64

    caches = LazyTrajectoryCache(
        {"trajectories": rows},
        cache_path.parent,
        default_path=lambda directory, index: directory
        / f"trajectory_{index:03d}.pt",
        load_payload=load_payload,
        release_payload=release_payload,
        verify_digest=verify_digest,
        digest_error_label="test digest mismatch",
    )

    # Construction validates only the lightweight index.
    assert loads == []
    for _pass in range(2):
        for index in range(trajectory_count):
            with caches.open(index) as payload:
                assert payload["document_id"] == f"doc-{index}"
                assert active == 1
                assert caches.resident_payloads == 1
            assert payload == {}
            assert active == 0
            assert caches.resident_payloads == 0

    # Payloads are read/released per use, but unchanged files are hashed only
    # once because verification is remembered on their in-memory index rows.
    assert len(loads) == 2 * trajectory_count
    assert releases == 2 * trajectory_count
    assert len(verifications) == trajectory_count
    assert peak_active == caches.peak_resident_payloads == 1

    with caches.open(0):
        with pytest.raises(RuntimeError, match="RSS bound"):
            with caches.open(1):
                pass
    assert active == 0
