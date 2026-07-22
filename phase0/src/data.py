"""Deterministic splits, SHA-256 manifests, and gated holdout-H loading."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import hmac
import json
from pathlib import Path
import random
from typing import Any, Callable, Mapping, Sequence


class ManifestError(RuntimeError):
    pass


class HoldoutAccessError(PermissionError):
    pass


@dataclass(frozen=True)
class DataSplits:
    tuning: tuple[str, ...]
    eval: tuple[str, ...]
    holdout: tuple[str, ...]

    def as_dict(self) -> dict[str, list[str]]:
        return {"tuning": list(self.tuning), "eval": list(self.eval), "holdout": list(self.holdout)}


def split_document_ids(
    document_ids: Sequence[str],
    *,
    tuning_size: int,
    eval_size: int,
    holdout_size: int,
    seed: int,
) -> DataSplits:
    """Shuffle unique IDs once, then create disjoint tuning/eval/H splits."""

    ids = [str(x) for x in document_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("document IDs must be unique")
    sizes = (tuning_size, eval_size, holdout_size)
    if any(x < 0 for x in sizes) or sum(sizes) > len(ids):
        raise ValueError("invalid split sizes")
    random.Random(seed).shuffle(ids)
    a = tuning_size
    b = a + eval_size
    c = b + holdout_size
    return DataSplits(tuple(ids[:a]), tuple(ids[a:b]), tuple(ids[b:c]))


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _digest(value: Any) -> str:
    return sha256(_canonical(value)).hexdigest()


def _document_bytes(value: str | bytes | Path) -> bytes:
    if isinstance(value, bytes):
        return value
    path = Path(value)
    if path.exists() and path.is_file():
        return path.read_bytes()
    return str(value).encode("utf-8")


def create_manifest(
    splits: DataSplits | Mapping[str, Sequence[str]],
    path: str | Path,
    *,
    documents: Mapping[str, str | bytes | Path] | None = None,
) -> dict[str, Any]:
    """Write a canonical manifest with split and optional content SHA-256s."""

    split_dict = splits.as_dict() if isinstance(splits, DataSplits) else {
        str(name): [str(x) for x in ids] for name, ids in splits.items()
    }
    flat = [x for ids in split_dict.values() for x in ids]
    if len(flat) != len(set(flat)):
        raise ValueError("manifest splits must be disjoint")
    core: dict[str, Any] = {
        "version": 1,
        "algorithm": "sha256",
        "splits": split_dict,
        "split_sha256": {name: _digest(ids) for name, ids in split_dict.items()},
    }
    if documents is not None:
        missing = set(flat) - set(documents)
        if missing:
            raise ValueError(f"documents missing manifest IDs: {sorted(missing)}")
        core["document_sha256"] = {doc_id: sha256(_document_bytes(documents[doc_id])).hexdigest() for doc_id in flat}
    manifest = dict(core)
    manifest["manifest_sha256"] = _digest(core)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_manifest(
    path: str | Path,
    *,
    expected_splits: DataSplits | Mapping[str, Sequence[str]] | None = None,
    documents: Mapping[str, str | bytes | Path] | None = None,
) -> dict[str, Any]:
    """Raise ``ManifestError`` on manifest, split, or document tampering."""

    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read manifest: {exc}") from exc
    signature = manifest.get("manifest_sha256")
    core = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if not isinstance(signature, str) or not hmac.compare_digest(signature, _digest(core)):
        raise ManifestError("manifest SHA-256 mismatch")
    splits = manifest.get("splits", {})
    digests = manifest.get("split_sha256", {})
    if not isinstance(splits, dict) or set(splits) != set(digests):
        raise ManifestError("malformed split table")
    flat: list[str] = []
    for name, ids in splits.items():
        if digests[name] != _digest(ids):
            raise ManifestError(f"split SHA-256 mismatch: {name}")
        flat.extend(ids)
    if len(flat) != len(set(flat)):
        raise ManifestError("manifest splits overlap")
    if expected_splits is not None:
        expected = expected_splits.as_dict() if isinstance(expected_splits, DataSplits) else {
            str(name): [str(x) for x in ids] for name, ids in expected_splits.items()
        }
        if splits != expected:
            raise ManifestError("manifest does not match expected frozen splits")
    content_hashes = manifest.get("document_sha256")
    if documents is not None:
        if not isinstance(content_hashes, dict) or set(content_hashes) != set(flat):
            raise ManifestError("document digest table is missing or malformed")
        for doc_id in flat:
            if doc_id not in documents:
                raise ManifestError(f"document missing during verification: {doc_id}")
            actual = sha256(_document_bytes(documents[doc_id])).hexdigest()
            if not hmac.compare_digest(content_hashes[doc_id], actual):
                raise ManifestError(f"document SHA-256 mismatch: {doc_id}")
    return manifest


class HoldoutLoader:
    """Allowlist-only H loader requiring the registered G0b unlock token."""

    def __init__(
        self,
        documents: Mapping[str, Any],
        *,
        manifest_path: str | Path,
        allowlist: Sequence[str],
        unlock_token_sha256: str,
        decoder: Callable[[Any], Any] | None = None,
        access_log: str | Path | None = None,
    ) -> None:
        self._documents = dict(documents)
        self._manifest_path = Path(manifest_path)
        self._allowlist = frozenset(str(x) for x in allowlist)
        self._token_hash = unlock_token_sha256
        self._decoder = decoder or self._default_decoder
        self._access_log = None if access_log is None else Path(access_log)

    @staticmethod
    def token_digest(token: str) -> str:
        return sha256(token.encode("utf-8")).hexdigest()

    @staticmethod
    def _default_decoder(value: Any) -> Any:
        path = Path(value) if isinstance(value, (str, Path)) else None
        return path.read_text(encoding="utf-8") if path is not None and path.is_file() else value

    def _record_access(self, document_id: str, outcome: str) -> None:
        if self._access_log is None:
            return
        self._access_log.parent.mkdir(parents=True, exist_ok=True)
        with self._access_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "document_id": document_id,
                "purpose": "G0b",
                "outcome": outcome,
            }, sort_keys=True) + "\n")

    def load(self, document_id: str, *, unlock_token: str | None = None) -> Any:
        """Load one H document or fail closed before reading its payload."""

        doc_id = str(document_id)
        if unlock_token is None:
            self._record_access(doc_id, "denied_missing_token")
            raise HoldoutAccessError("holdout H is locked: a G0b unlock token is required")
        supplied = self.token_digest(unlock_token)
        if not hmac.compare_digest(supplied, self._token_hash):
            self._record_access(doc_id, "denied_invalid_token")
            raise HoldoutAccessError("invalid G0b unlock token")
        if doc_id not in self._allowlist:
            self._record_access(doc_id, "denied_not_allowlisted")
            raise HoldoutAccessError(f"document is not on the registered H allowlist: {doc_id}")
        manifest = verify_manifest(self._manifest_path)
        if doc_id not in manifest.get("splits", {}).get("holdout", []):
            self._record_access(doc_id, "denied_not_frozen_holdout")
            raise HoldoutAccessError(f"document is not in the frozen holdout manifest: {doc_id}")
        if doc_id not in self._documents:
            self._record_access(doc_id, "denied_payload_unavailable")
            raise HoldoutAccessError(f"holdout payload unavailable: {doc_id}")
        if "document_sha256" in manifest:
            expected = manifest["document_sha256"].get(doc_id)
            actual = sha256(_document_bytes(self._documents[doc_id])).hexdigest()
            if not isinstance(expected, str) or not hmac.compare_digest(expected, actual):
                self._record_access(doc_id, "denied_content_mismatch")
                raise ManifestError(f"document SHA-256 mismatch: {doc_id}")
        self._record_access(doc_id, "allowed")
        return self._decoder(self._documents[doc_id])
