"""Shared inference-cache helpers for benchmark runners.

The cache stores raw model responses. Parsing and scoring are deliberately not
part of cache compatibility: every run recomputes them with the current code.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

INFERENCE_CACHE_SCHEMA_VERSION = 3


def _stable_hash(payload: dict) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def sample_fingerprint(sample: dict) -> str:
    """Return a stable hash of the sample fields that affect inference."""
    payload = {
        "sample_id": sample["sample_id"],
        "task": sample["task"],
        "input": sample["input"],
    }
    return _stable_hash(payload)


def _config_for_task(inference_config: dict, task: str) -> dict:
    """Reduce per-task tables in the config to the entry this sample uses.

    Hashing the whole system-prompt table made rewording one task's prompt
    invalidate the cached responses of every task in the sub-benchmark, and
    re-running those is paid in API calls.
    """
    config = dict(inference_config)
    for table_key, entry_key in (
        ("system_prompts", "system_prompt"),
        ("correction_formats", "correction_format"),
    ):
        table = config.pop(table_key, None)
        if isinstance(table, dict):
            config[entry_key] = table.get(task)
        elif table is not None:
            config[table_key] = table
    return config


def inference_fingerprint(sample: dict, model: str, inference_config: dict) -> str:
    """Hash every parameter that can change *this sample's* raw response."""
    return _stable_hash(
        {
            "cache_schema_version": INFERENCE_CACHE_SCHEMA_VERSION,
            "sample_fingerprint": sample_fingerprint(sample),
            "model": model,
            "inference_config": _config_for_task(inference_config, sample["task"]),
        }
    )


def result_metadata(
    sample: dict,
    model: str,
    inference_config: dict,
    evaluator_version: str,
) -> dict:
    """Metadata stored with every raw response and its derived score."""
    return {
        "cache_schema_version": INFERENCE_CACHE_SCHEMA_VERSION,
        "model": model,
        "sample_fingerprint": sample_fingerprint(sample),
        "inference_fingerprint": inference_fingerprint(sample, model, inference_config),
        "evaluator_version": evaluator_version,
    }


def load_compatible_cache(
    cache_path: Path,
    samples: list[dict],
    model: str,
    inference_config: dict,
) -> tuple[list[dict], set[str], dict[str, int]]:
    """Load the last compatible successful raw response for every sample."""
    sample_by_id = {sample["sample_id"]: sample for sample in samples}
    cached_by_id: dict[str, dict] = {}
    stats = {
        "loaded": 0,
        "duplicates": 0,
        "legacy_or_stale": 0,
        "api_errors_to_retry": 0,
        "invalid_json": 0,
    }

    if not cache_path.exists():
        return [], set(), stats

    with cache_path.open(encoding="utf-8") as cache_file:
        for line in cache_file:
            line = line.strip()
            if not line:
                continue
            try:
                result = json.loads(line)
            except json.JSONDecodeError:
                stats["invalid_json"] += 1
                continue

            sample = sample_by_id.get(result.get("sample_id"))
            if sample is None:
                stats["legacy_or_stale"] += 1
                continue
            expected = inference_fingerprint(sample, model, inference_config)
            if (
                result.get("cache_schema_version") != INFERENCE_CACHE_SCHEMA_VERSION
                or result.get("inference_fingerprint") != expected
            ):
                stats["legacy_or_stale"] += 1
                continue

            sample_id = sample["sample_id"]
            if result.get("error"):
                # A later failed attempt invalidates any older successful row for
                # the same sample, so the next run retries it.
                cached_by_id.pop(sample_id, None)
                stats["api_errors_to_retry"] += 1
                continue
            if sample_id in cached_by_id:
                stats["duplicates"] += 1
            cached_by_id[sample_id] = result

    ordered = [
        cached_by_id[sample["sample_id"]]
        for sample in samples
        if sample["sample_id"] in cached_by_id
    ]
    stats["loaded"] = len(ordered)
    return ordered, set(cached_by_id), stats


def rescore_cached_results(
    cached_results: list[dict],
    samples: list[dict],
    parse_answer,
    score,
    evaluator_version: str,
) -> list[dict]:
    """Reparse and rescore cached raw responses with the current evaluator.

    ``parse_answer`` returns ``(value, source)`` so that a low-confidence
    recovery stays visible after a rescore instead of looking like a clean
    answer.
    """
    sample_by_id = {sample["sample_id"]: sample for sample in samples}
    rescored: list[dict] = []
    for cached in cached_results:
        sample = sample_by_id[cached["sample_id"]]
        raw_response = cached.get("raw_response")
        if raw_response is None:
            parsed, parse_source = None, None
        else:
            parsed, parse_source = parse_answer(raw_response, sample["task"], sample["input"])
        refreshed = dict(cached)
        refreshed.update(
            {
                "parsed": parsed,
                "ground_truth": sample["raw_output"],
                "score": score(sample, parsed),
                "parse_failure": parsed is None,
                "parse_source": parse_source,
                "evaluator_version": evaluator_version,
            }
        )
        rescored.append(refreshed)
    return rescored


def merge_current_results(
    cached_results: list[dict], new_results: list[dict], samples: list[dict]
) -> list[dict]:
    """Deduplicate results and return them in current benchmark order."""
    by_id = {result["sample_id"]: result for result in cached_results}
    by_id.update({result["sample_id"]: result for result in new_results})
    return [by_id[sample["sample_id"]] for sample in samples if sample["sample_id"] in by_id]
