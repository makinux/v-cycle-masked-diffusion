"""Bounded-memory access to on-disk trajectory cache payloads."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, MutableMapping, Sequence


Payload = dict[str, Any]


def file_sha256(path: Path, *, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Hash a file without materializing it in RAM."""

    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


class LazyTrajectoryCache:
    """Load and release exactly one indexed trajectory payload at a time.

    The JSON index is validated eagerly, but payload files are not read until
    :meth:`open` is entered.  A successful SHA-256 check is recorded on the
    corresponding in-memory index row.  Later opens skip re-hashing while the
    file size and modification timestamp remain unchanged.
    """

    def __init__(
        self,
        index: Mapping[str, Any],
        cache_dir: Path,
        *,
        default_path: Callable[[Path, int], Path],
        load_payload: Callable[[Path], Payload],
        digest_error_label: str,
        release_payload: Callable[[Payload], None] | None = None,
        verify_digest: Callable[[Path], str] = file_sha256,
    ) -> None:
        raw_rows = index.get("trajectories")
        if not isinstance(raw_rows, Sequence) or isinstance(raw_rows, (str, bytes)):
            raise RuntimeError("trajectory cache index has no trajectory rows")
        self._rows: list[MutableMapping[str, Any]] = []
        for position, raw_row in enumerate(raw_rows):
            if not isinstance(raw_row, Mapping):
                raise RuntimeError(f"trajectory cache index row {position} is invalid")
            row = raw_row if isinstance(raw_row, MutableMapping) else dict(raw_row)
            try:
                trajectory_index = int(row["trajectory_index"])
                expected_digest = str(row["cache_sha256"])
            except (KeyError, TypeError, ValueError) as error:
                raise RuntimeError(
                    f"trajectory cache index row {position} is incomplete"
                ) from error
            if trajectory_index != position:
                raise RuntimeError(
                    "trajectory cache index must be ordered contiguously by trajectory_index"
                )
            if len(expected_digest) != 64 or any(
                character not in "0123456789abcdefABCDEF"
                for character in expected_digest
            ):
                raise RuntimeError(
                    f"trajectory cache index row {position} has an invalid SHA-256"
                )
            self._rows.append(row)

        self._cache_dir = cache_dir
        self._default_path = default_path
        self._load_payload = load_payload
        self._release_payload = release_payload
        self._verify_digest = verify_digest
        self._digest_error_label = digest_error_label
        self._resident_payloads = 0
        self._peak_resident_payloads = 0

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def resident_payloads(self) -> int:
        return self._resident_payloads

    @property
    def peak_resident_payloads(self) -> int:
        return self._peak_resident_payloads

    def index_row(self, position: int) -> Mapping[str, Any]:
        return self._rows[position]

    def _path(self, row: Mapping[str, Any]) -> Path:
        trajectory_index = int(row["trajectory_index"])
        configured = row.get("cache_path")
        if configured:
            path = Path(str(configured))
            if path.is_file():
                return path
        path = self._default_path(self._cache_dir, trajectory_index)
        if not path.is_file():
            raise FileNotFoundError(f"missing trajectory cache payload: {path}")
        return path

    @staticmethod
    def _fingerprint(path: Path) -> tuple[str, int, int]:
        stat = path.stat()
        return (str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns))

    def _verify(self, row: MutableMapping[str, Any], path: Path) -> None:
        fingerprint = self._fingerprint(path)
        if row.get("_sha256_verified") == fingerprint:
            return
        actual = self._verify_digest(path)
        if self._fingerprint(path) != fingerprint:
            raise RuntimeError(f"trajectory cache changed while hashing: {path}")
        if actual.lower() != str(row["cache_sha256"]).lower():
            raise RuntimeError(f"{self._digest_error_label}: {path}")
        # This is deliberately in-memory only; index.json and its format remain
        # unchanged, while repeated measurement passes avoid repeated hashing.
        row["_sha256_verified"] = fingerprint

    @contextmanager
    def open(self, position: int) -> Iterator[Payload]:
        """Yield one verified payload and clear it before leaving the scope."""

        if self._resident_payloads:
            raise RuntimeError("nested trajectory payload access would exceed the RSS bound")
        row = self._rows[position]
        path = self._path(row)
        self._verify(row, path)
        payload = self._load_payload(path)
        if not isinstance(payload, dict):
            raise RuntimeError(f"trajectory cache payload is not a mapping: {path}")
        self._resident_payloads += 1
        self._peak_resident_payloads = max(
            self._peak_resident_payloads, self._resident_payloads
        )
        try:
            if int(payload.get("trajectory_index", -1)) != int(row["trajectory_index"]):
                raise RuntimeError(f"trajectory cache index mismatch: {path}")
            indexed_document = row.get("document_id")
            if indexed_document is not None and str(payload.get("document_id")) != str(
                indexed_document
            ):
                raise RuntimeError(f"trajectory cache document mismatch: {path}")
            yield payload
        finally:
            # Clearing the mapping drops all tensor/container references even if
            # the caller's local name remains alive just past the with block.
            payload.clear()
            try:
                if self._release_payload is not None:
                    self._release_payload(payload)
            finally:
                self._resident_payloads -= 1
