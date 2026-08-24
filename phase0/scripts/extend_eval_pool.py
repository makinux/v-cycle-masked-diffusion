"""Extend the frozen primary eval manifests from 256 to 280 documents.

Only ``manifest_L4096.json`` (M-A primary) and ``manifest_L2048.json``
(M-B primary) are mutable.  Candidates must be corpus files absent from every
manifest, and are assigned deterministically after measuring both frozen
tokenizers.  Existing tuning/holdout IDs and content digests are treated as
immutable invariants.
"""

from __future__ import annotations

import argparse
import copy
import hmac
import json
import math
import re
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.src.data import ManifestError, verify_manifest


REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO / "phase0" / "data"
TARGET_EVAL_SIZE = 280
ELIGIBILITY_MARGIN = 1.02
TARGETS = (
    ("manifest_L4096.json", 4096),
    ("manifest_L2048.json", 2048),
)

_CORPUS_ID_PATTERNS = (
    (
        re.compile(r"^fineweb_edu_sample-10BT_train_(.+)$"),
        "fineweb_edu:sample-10BT:train:{}",
    ),
    (re.compile(r"^pg19_validation_(.+)$"), "pg19:validation:{}"),
)

LengthMeasure = Callable[[Path], Mapping[str, int]]


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def json_sha256(value: Any) -> str:
    return sha256(canonical_json_bytes(value)).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def document_id_from_path(path: Path) -> str:
    """Reverse the filename mapping used by ``build_manifest.py``."""

    stem = path.stem
    for pattern, template in _CORPUS_ID_PATTERNS:
        match = pattern.fullmatch(stem)
        if match:
            return template.format(match.group(1))
    raise ValueError(f"unrecognized corpus filename: {path.name}")


def _validate_manifest_payload(manifest: Mapping[str, Any], *, label: str) -> None:
    signature = manifest.get("manifest_sha256")
    core = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if not isinstance(signature, str) or not hmac.compare_digest(
        signature, json_sha256(core)
    ):
        raise ManifestError(f"manifest SHA-256 mismatch: {label}")

    splits = manifest.get("splits")
    split_hashes = manifest.get("split_sha256")
    if not isinstance(splits, dict) or not isinstance(split_hashes, dict):
        raise ManifestError(f"malformed split table: {label}")
    if set(splits) != set(split_hashes):
        raise ManifestError(f"malformed split digest table: {label}")
    flat: list[str] = []
    for split, ids in splits.items():
        if not isinstance(ids, list) or split_hashes[split] != json_sha256(ids):
            raise ManifestError(f"split SHA-256 mismatch: {label}:{split}")
        flat.extend(ids)
    if len(flat) != len(set(flat)):
        raise ManifestError(f"manifest splits overlap: {label}")

    content_hashes = manifest.get("document_sha256")
    if not isinstance(content_hashes, dict) or set(content_hashes) != set(flat):
        raise ManifestError(f"document digest table is missing or malformed: {label}")


def _load_manifest_payloads(data_dir: Path) -> dict[Path, dict[str, Any]]:
    payloads: dict[Path, dict[str, Any]] = {}
    for path in sorted(data_dir.glob("manifest*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "splits" not in payload:
            continue
        _validate_manifest_payload(payload, label=path.name)
        payloads[path] = payload
    missing = [name for name, _ in TARGETS if data_dir / name not in payloads]
    if missing:
        raise FileNotFoundError(f"target manifests not found: {missing}")
    return payloads


def find_unassigned_documents(
    corpus_dir: Path,
    manifests: Mapping[Path, Mapping[str, Any]],
) -> dict[str, Path]:
    assigned = {
        str(doc_id)
        for manifest in manifests.values()
        for ids in manifest["splits"].values()
        for doc_id in ids
    }
    corpus: dict[str, Path] = {}
    for path in sorted(item for item in corpus_dir.iterdir() if item.is_file()):
        doc_id = document_id_from_path(path)
        if doc_id in corpus:
            raise ValueError(
                f"multiple corpus files map to document ID {doc_id}: "
                f"{corpus[doc_id].name}, {path.name}"
            )
        corpus[doc_id] = path
    return {doc_id: corpus[doc_id] for doc_id in sorted(set(corpus) - assigned)}


def _default_length_measure(cache_dir: Path) -> tuple[LengthMeasure, dict[str, Any]]:
    # Importing this function guarantees that cache misses use exactly the
    # URLs and Dream/Qwen proxy policy frozen by build_manifest.py.
    from phase0.scripts.build_manifest import load_tokenizers

    tokenizers, metadata = load_tokenizers(cache_dir)

    def measure(path: Path) -> Mapping[str, int]:
        text = path.read_text(encoding="utf-8")
        return {
            "llada": len(
                tokenizers["llada"].encode(text, add_special_tokens=False).ids
            ),
            "qwen2_5_proxy": len(
                tokenizers["dream"].encode(text, add_special_tokens=False).ids
            ),
        }

    return measure, {
        "llada": metadata["llada"],
        "qwen2_5_proxy": metadata["dream"],
    }


def measure_eligible_lengths(
    documents: Mapping[str, Path],
    *,
    cache_dir: Path,
    length_measure: LengthMeasure | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    tokenizer_metadata: dict[str, Any] | None = None
    if length_measure is None:
        length_measure, tokenizer_metadata = _default_length_measure(cache_dir)

    measured: dict[str, dict[str, Any]] = {}
    for doc_id in sorted(documents):
        token_lengths = {
            str(name): int(length)
            for name, length in length_measure(documents[doc_id]).items()
        }
        if not token_lengths or any(length < 0 for length in token_lengths.values()):
            raise ValueError(f"invalid token lengths for {doc_id}: {token_lengths}")
        measured[doc_id] = {
            "document_id": doc_id,
            "path": documents[doc_id],
            "token_lengths": token_lengths,
            "eligible_length": min(token_lengths.values()),
        }
    return measured, tokenizer_metadata


def select_assignments(
    measured: Mapping[str, Mapping[str, Any]],
    requested: Mapping[str, int],
) -> dict[str, list[str]]:
    """Apply the frozen longest-cell-first, lexicographic assignment rule."""

    remaining = set(measured)
    assignments: dict[str, list[str]] = {}
    for manifest_name, sequence_length in TARGETS:
        threshold = math.ceil(ELIGIBILITY_MARGIN * sequence_length)
        candidates = [
            doc_id
            for doc_id in sorted(remaining)
            if int(measured[doc_id]["eligible_length"]) >= threshold
        ]
        selected = candidates[: max(0, int(requested[manifest_name]))]
        assignments[manifest_name] = selected
        remaining.difference_update(selected)
    return assignments


def _manifest_bytes(
    manifest: Mapping[str, Any],
    *,
    newline: str = "\n",
) -> bytes:
    text = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if newline != "\n":
        text = text.replace("\n", newline)
    return text.encode("utf-8")


def _extend_one_manifest(
    old: Mapping[str, Any],
    added_ids: Sequence[str],
    measured: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, bool]]:
    new = copy.deepcopy(old)
    old_splits = old["splits"]
    old_hashes = old["document_sha256"]

    new["splits"]["eval"] = list(old_splits["eval"]) + list(added_ids)
    new["split_sha256"]["eval"] = json_sha256(new["splits"]["eval"])
    for doc_id in added_ids:
        new["document_sha256"][doc_id] = sha256(
            Path(measured[doc_id]["path"]).read_bytes()
        ).hexdigest()
    core = {key: value for key, value in new.items() if key != "manifest_sha256"}
    new["manifest_sha256"] = json_sha256(core)
    _validate_manifest_payload(new, label="updated manifest")

    invariants = {
        "tuning_ids_byte_identical": canonical_json_bytes(
            old_splits["tuning"]
        )
        == canonical_json_bytes(new["splits"]["tuning"]),
        "holdout_ids_byte_identical": canonical_json_bytes(
            old_splits["holdout"]
        )
        == canonical_json_bytes(new["splits"]["holdout"]),
        "tuning_split_sha256_identical": old["split_sha256"]["tuning"]
        == new["split_sha256"]["tuning"],
        "holdout_split_sha256_identical": old["split_sha256"]["holdout"]
        == new["split_sha256"]["holdout"],
        "tuning_document_sha256_identical": all(
            old_hashes[doc_id] == new["document_sha256"][doc_id]
            for doc_id in old_splits["tuning"]
        ),
        "holdout_document_sha256_identical": all(
            old_hashes[doc_id] == new["document_sha256"][doc_id]
            for doc_id in old_splits["holdout"]
        ),
        "all_existing_document_sha256_identical": all(
            digest == new["document_sha256"].get(doc_id)
            for doc_id, digest in old_hashes.items()
        ),
        "only_added_document_sha256_appended": set(new["document_sha256"])
        == set(old_hashes) | set(added_ids),
        "added_document_sha256_match_content": all(
            hmac.compare_digest(
                new["document_sha256"][doc_id],
                sha256(Path(measured[doc_id]["path"]).read_bytes()).hexdigest(),
            )
            for doc_id in added_ids
        ),
        "updated_manifest_signature_valid": True,
    }
    failed = [name for name, passed in invariants.items() if not passed]
    if failed:
        raise ManifestError(f"eval extension invariants failed: {failed}")
    return new, invariants


def extend_eval_pool(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    corpus_dir: Path | None = None,
    cache_dir: Path | None = None,
    log_path: Path | None = None,
    target_eval_size: int = TARGET_EVAL_SIZE,
    length_measure: LengthMeasure | None = None,
) -> dict[str, Any]:
    """Extend both primary manifests and return the written change log."""

    data_dir = Path(data_dir)
    corpus_dir = Path(corpus_dir or data_dir / "corpus")
    cache_dir = Path(cache_dir or data_dir / "cache")
    log_path = Path(log_path or data_dir / "eval_extension_log.json")
    if target_eval_size < 0:
        raise ValueError("target_eval_size must be non-negative")

    manifests = _load_manifest_payloads(data_dir)
    requested = {
        name: max(
            0,
            target_eval_size - len(manifests[data_dir / name]["splits"]["eval"]),
        )
        for name, _ in TARGETS
    }
    if all(count == 0 for count in requested.values()) and log_path.exists():
        existing_log = json.loads(log_path.read_text(encoding="utf-8"))
        for manifest_name, _ in TARGETS:
            result = existing_log.get("manifests", {}).get(manifest_name, {})
            current = manifests[data_dir / manifest_name]
            if (
                len(current["splits"]["eval"]) != target_eval_size
                or result.get("target_eval_count") != target_eval_size
                or result.get("new_manifest", {}).get("file_sha256")
                != file_sha256(data_dir / manifest_name)
                or result.get("new_manifest", {}).get("signature_sha256")
                != current["manifest_sha256"]
            ):
                raise ManifestError(
                    f"existing extension log does not match {manifest_name}"
                )
        return existing_log

    unassigned = find_unassigned_documents(corpus_dir, manifests)
    measured, tokenizer_metadata = measure_eligible_lengths(
        unassigned,
        cache_dir=cache_dir,
        length_measure=length_measure,
    )
    assignments = select_assignments(measured, requested)

    new_payloads: dict[Path, dict[str, Any]] = {}
    new_bytes: dict[Path, bytes] = {}
    manifest_log: dict[str, Any] = {}
    for manifest_name, sequence_length in TARGETS:
        path = data_dir / manifest_name
        old = manifests[path]
        added_ids = assignments[manifest_name]
        new, invariants = _extend_one_manifest(old, added_ids, measured)
        old_file_bytes = path.read_bytes()
        newline = "\r\n" if b"\r\n" in old_file_bytes else "\n"
        serialized = _manifest_bytes(new, newline=newline)
        new_payloads[path] = new
        new_bytes[path] = serialized
        manifest_log[manifest_name] = {
            "sequence_length": sequence_length,
            "eligibility_threshold": math.ceil(
                ELIGIBILITY_MARGIN * sequence_length
            ),
            "old_eval_count": len(old["splits"]["eval"]),
            "target_eval_count": target_eval_size,
            "requested_additions": requested[manifest_name],
            "added_count": len(added_ids),
            "shortfall": requested[manifest_name] - len(added_ids),
            "new_eval_count": len(new["splits"]["eval"]),
            "added_documents": [
                {
                    "document_id": doc_id,
                    "eligible_length": measured[doc_id]["eligible_length"],
                    "token_lengths": measured[doc_id]["token_lengths"],
                    "content_sha256": new["document_sha256"][doc_id],
                }
                for doc_id in added_ids
            ],
            "old_manifest": {
                "file_sha256": sha256(old_file_bytes).hexdigest(),
                "signature_sha256": old["manifest_sha256"],
            },
            "new_manifest": {
                "file_sha256": sha256(serialized).hexdigest(),
                "signature_sha256": new["manifest_sha256"],
            },
            "invariants": invariants,
        }

    log: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "operation": "extend_primary_eval_pool_to_280",
        "unassigned_document_count": len(unassigned),
        "measured_document_count": len(measured),
        "unassigned_documents": [
            {
                "document_id": doc_id,
                "eligible_length": measured[doc_id]["eligible_length"],
                "token_lengths": measured[doc_id]["token_lengths"],
            }
            for doc_id in sorted(measured)
        ],
        "allocation_rule": {
            "scope": "corpus documents absent from every manifest",
            "order": "document ID lexicographic order",
            "eligible_length": "min(LLaDA tokenizer length, Qwen2.5 proxy tokenizer length)",
            "eligibility_margin": ELIGIBILITY_MARGIN,
            "steps": [
                {
                    "manifest": name,
                    "minimum_eligible_length": math.ceil(
                        ELIGIBILITY_MARGIN * sequence_length
                    ),
                    "take": "up to the additions required to reach the target eval size",
                }
                for name, sequence_length in TARGETS
            ],
            "remove_selected_before_next_step": True,
            "tuning_and_holdout_mutation": "forbidden",
        },
        "tokenizers": tokenizer_metadata
        if tokenizer_metadata is not None
        else {"measurement": "injected test length_measure"},
        "manifests": manifest_log,
    }

    temporary_paths: list[Path] = []
    try:
        for path, serialized in new_bytes.items():
            temporary = path.with_name(path.name + ".eval-extension.tmp")
            temporary.write_bytes(serialized)
            temporary_paths.append(temporary)
        log_temporary = log_path.with_name(log_path.name + ".tmp")
        log_temporary.parent.mkdir(parents=True, exist_ok=True)
        log_temporary.write_text(
            json.dumps(log, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_paths.append(log_temporary)

        for path in new_payloads:
            path.with_name(path.name + ".eval-extension.tmp").replace(path)
        log_temporary.replace(log_path)
    finally:
        for temporary in temporary_paths:
            if temporary.exists():
                temporary.unlink()

    for path in new_payloads:
        verify_manifest(path)
        if file_sha256(path) != manifest_log[path.name]["new_manifest"]["file_sha256"]:
            raise ManifestError(f"written manifest file SHA-256 mismatch: {path.name}")
    return log


def print_summary(log: Mapping[str, Any], *, log_path: Path) -> None:
    print(f"unassigned corpus documents: {log['unassigned_document_count']}")
    for manifest_name, _ in TARGETS:
        result = log["manifests"][manifest_name]
        print(
            f"{manifest_name}: eval {result['old_eval_count']} -> "
            f"{result['new_eval_count']} (added {result['added_count']}, "
            f"shortfall {result['shortfall']})"
        )
        invariants = result["invariants"]
        print(
            "  tuning/holdout bytes+SHA unchanged: "
            f"{all(value for name, value in invariants.items() if 'tuning' in name or 'holdout' in name)}; "
            "signature/additional content SHA valid: "
            f"{invariants['updated_manifest_signature_valid'] and invariants['added_document_sha256_match_content']}"
        )
    print(f"extension log: {log_path}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--corpus-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    log_path = args.log or args.data_dir / "eval_extension_log.json"
    log = extend_eval_pool(
        data_dir=args.data_dir,
        corpus_dir=args.corpus_dir,
        cache_dir=args.cache_dir,
        log_path=log_path,
    )
    print_summary(log, log_path=log_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
