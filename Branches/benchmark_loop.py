"""The per-sample inference loop, shared by the three benchmark runners.

Calling the model, retrying, asking once more when the answer could not be
parsed, scoring, and appending the row to the JSONL cache is the same sequence
everywhere. Only two things genuinely differ, and both are passed in:

``max_tokens_for``  tautomer enumeration needs room to list many structures,
                    the other tasks do not.
``report``          what a finished sample prints -- accuracy for the
                    multiple-choice tasks, Jaccard for enumeration, Kendall tau
                    for ranking.

Every row is written and flushed as soon as it is produced, so an interrupted
run keeps the responses it already paid for.

``concurrency`` (run config, default 1) sends that many requests at once. Only
the model calls run in worker threads; scoring, printing and the cache write
stay on the main thread, in the order answers arrive, so the cache is written
exactly as in a sequential run. A local vLLM server answers a batch of
requests in about the time it takes to answer one, which is what makes a full
local run take hours rather than days. ``delay`` is a rate limit for a remote
API and is not applied between concurrent requests.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from benchmark_cache import result_metadata
from benchmark_client import TokenizerUnavailable


def _error_row(sample, model, inference_config, evaluator_version) -> dict:
    return {
        "sample_id": sample["sample_id"],
        "task": sample["task"],
        "raw_response": None,
        "parsed": None,
        "ground_truth": sample["raw_output"],
        "score": {},
        "error": True,
        "correction": False,
        **result_metadata(sample, model, inference_config, evaluator_version),
    }


def _answer(cfg, client, model, sample, *, parse_answer, correction_max_tokens, max_tokens_for):
    """Call the model for one sample, with the correction round-trip.

    Returns ``(raw_response, parsed, parse_source, used_correction, notes,
    extra)``; ``raw_response`` is None when every attempt failed. Nothing is
    printed here: the notes are printed by the caller, so that answers arriving
    from worker threads do not interleave with one another in the log.

    ``extra`` holds row fields only some runs have. A client that cuts budgets
    to fit a context (``max_context``) reports the budget the kept answer was
    given, which then differs from question to question, and whether a
    correction prompt had to quote the unreadable answer only in part; every
    other run leaves it empty and writes exactly the rows it always wrote.
    """
    task = sample["task"]
    notes: list[str] = []
    extra: dict = {}
    capped = getattr(client, "max_context", None) is not None
    raw_response = client.call_with_retry(
        model,
        sample["input"],
        max_tokens=max_tokens_for(task, int(cfg.max_tokens)),
        temperature=cfg.temperature,
        json_mode=True,
        task=task,
    )
    if raw_response is None:
        return None, None, None, False, notes, extra
    if capped:
        extra["max_tokens"] = client.last_max_tokens()

    parsed, parse_source = parse_answer(raw_response, task, sample["input"])

    used_correction = False
    if parsed is None and not cfg.no_correction:
        notes.append(f"    [correction] bad response: {raw_response!r}")
        try:
            corrected = client.correction_request(
                model,
                original_prompt=sample["input"],
                bad_response=raw_response,
                task=task,
                max_tokens=correction_max_tokens,
                temperature=cfg.temperature,
            )
        except TokenizerUnavailable as error:
            # The correction could not be fitted to the context. Keeping the
            # first answer would score it unreadable for a server fault; an
            # error row sends the question back on the next run instead.
            print(f"\n    [context] {error}")
            return None, None, None, False, notes, {}
        if corrected is not None:
            parsed, parse_source = parse_answer(corrected, task, sample["input"])
            raw_response = corrected
            used_correction = True
            if capped:
                extra["max_tokens"] = client.last_max_tokens()
                truncated = getattr(client, "last_correction_truncated", None)
                extra["correction_prompt_truncated"] = bool(truncated and truncated())

    if parsed is None:
        notes.append(f"    [raw] {raw_response!r}")
    return raw_response, parsed, parse_source, used_correction, notes, extra


def run_samples(
    cfg,
    client,
    samples: list[dict],
    cache_path: Path,
    done_ids: set,
    *,
    parse_answer,
    score,
    evaluator_version: str,
    inference_config: dict,
    correction_max_tokens: int,
    report,
    max_tokens_for=None,
) -> list[dict]:
    """Answer every sample not already cached, returning the new result rows."""
    max_tokens_for = max_tokens_for or (lambda _task, configured: configured)
    model = cfg.model.name
    concurrency = max(1, int(cfg.get("concurrency", 1) or 1))
    new_results: list[dict] = []
    total = len(samples)
    position = {sample["sample_id"]: index for index, sample in enumerate(samples)}

    def answer(sample):
        return _answer(
            cfg,
            client,
            model,
            sample,
            parse_answer=parse_answer,
            correction_max_tokens=correction_max_tokens,
            max_tokens_for=max_tokens_for,
        )

    def record(cache_fh, sample, outcome) -> None:
        sid = sample["sample_id"]
        raw_response, parsed, parse_source, used_correction, notes, extra = outcome
        print(f"[{position[sid] + 1}/{total}] {sid}", end=" ... ", flush=True)
        if raw_response is None:
            print("SKIP")
            result = _error_row(sample, model, inference_config, evaluator_version)
        else:
            if notes:
                print("\n" + "\n".join(notes))
            metrics = score(sample, parsed)
            report(sample, parsed, metrics, used_correction)
            result = {
                "sample_id": sid,
                "task": sample["task"],
                "raw_response": raw_response,
                "parsed": parsed,
                "ground_truth": sample["raw_output"],
                "score": metrics,
                "error": False,
                "correction": used_correction,
                "parse_failure": parsed is None,
                "parse_source": parse_source,
                **extra,
                **result_metadata(sample, model, inference_config, evaluator_version),
            }
        cache_fh.write(json.dumps(result, ensure_ascii=False) + "\n")
        cache_fh.flush()
        new_results.append(result)

    todo = []
    for index, sample in enumerate(samples):
        if sample["sample_id"] in done_ids:
            print(f"[{index + 1}/{total}] {sample['sample_id']} ... CACHED")
        else:
            todo.append(sample)

    cache_fh = open(cache_path, "a", encoding="utf-8")
    try:
        if concurrency == 1:
            for sample in todo:
                record(cache_fh, sample, answer(sample))
                if cfg.delay:
                    time.sleep(cfg.delay)
        else:
            print(f"Concurrency: {concurrency} requests at once")
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = {pool.submit(answer, sample): sample for sample in todo}
                for future in as_completed(futures):
                    record(cache_fh, futures[future], future.result())
    finally:
        cache_fh.close()

    return new_results
