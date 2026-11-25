"""Shared run lifecycle for the benchmark runners.

Loading the artifact, validating it, applying ``--task``/``--limit``, restoring
the inference cache, printing the header, tallying coverage and writing the
output atomically are the same operations for tautomers, charges and
chirality. They were duplicated word for word in three ``main()`` bodies, which
is how the three drifted: the correction budget declared in one runner's cache
key stopped matching what it actually sent, and nothing could notice because
each file agreed with itself.

What stays in the runners is what a sub-benchmark actually is: its prompts, its
parser, its scorer, its evaluator label, and the per-task summary -- tautomer
enumeration reports Jaccard and F1, charge ranking reports Kendall tau, and
those are not a common shape.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from benchmark_cache import load_compatible_cache, rescore_cached_results
from benchmark_client import CONTEXT_MARGIN
from benchmark_parsing import SOURCE_FALLBACK
from benchmark_validation import validate_cached


def select_samples(samples: list[dict], task, limit_per_task, limit) -> list[dict]:
    """Apply the task filter and the two limits, in that order.

    ``limit_per_task`` is applied before ``limit`` so that a run capped at both
    keeps its per-task balance rather than filling up on whichever task the
    artifact happens to list first.
    """
    if task:
        samples = [s for s in samples if s["task"] == task]
    if limit_per_task:
        buckets: list[dict] = []
        counts: dict[str, int] = defaultdict(int)
        for s in samples:
            if counts[s["task"]] < limit_per_task:
                buckets.append(s)
                counts[s["task"]] += 1
        samples = buckets
    if limit:
        samples = samples[:limit]
    return samples


@dataclass
class PreparedRun:
    """Everything a runner needs before it starts calling the model."""

    samples: list[dict]
    out_path: Path
    cache_path: Path
    cached_results: list[dict]
    done_ids: set


def prepare_run(
    cfg,
    validator,
    parse_answer,
    score,
    evaluator_version: str,
    inference_config: dict,
) -> PreparedRun:
    """Load and validate the artifact, restore the cache, print the header."""
    with open(cfg.input, encoding="utf-8") as handle:
        samples = json.load(handle)

    # Full runs validate the whole artifact once and remember the digest;
    # filtered runs validate only the subset they will actually score.
    filtered = bool(cfg.task or cfg.limit_per_task or cfg.limit)
    if not filtered:
        validate_cached(Path(cfg.input), samples, validator)
    samples = select_samples(samples, cfg.task, cfg.limit_per_task, cfg.limit)
    if filtered:
        validator(samples)

    out_path = Path(cfg.output)
    cache_path = out_path.with_suffix(".jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cached_results, done_ids, cache_stats = load_compatible_cache(
        cache_path, samples, cfg.model.name, inference_config
    )
    cached_results = rescore_cached_results(
        cached_results, samples, parse_answer, score, evaluator_version
    )
    if cache_path.exists():
        print(
            f"Cache:       {cache_path}  ({cache_stats['loaded']} compatible loaded; "
            f"{cache_stats['legacy_or_stale']} stale/legacy ignored; "
            f"{cache_stats['duplicates']} duplicates collapsed; "
            f"{cache_stats['api_errors_to_retry']} API errors retried)"
        )

    print(f"Model:       {cfg.model.name}")
    print(f"Temperature: {cfg.temperature}")
    print(f"Samples:     {len(samples)}  (todo: {len(samples) - len(done_ids)})")
    if cfg.task:
        print(f"Task filter: {cfg.task}")
    print(f"Endpoint:    {cfg.api.base_url}")
    print(f"Correction:  {'off' if cfg.no_correction else 'on'}")

    return PreparedRun(samples, out_path, cache_path, cached_results, done_ids)


def coverage(all_results: list[dict], requested: int) -> dict:
    """How much of the requested run actually produced a scored answer.

    A response the parser could not read is counted incorrect rather than
    dropped, and a low-confidence recovery is reported separately, so that
    neither can quietly inflate an accuracy.
    """
    api_errors = sum(1 for result in all_results if result.get("error"))
    parse_failures = sum(
        1 for result in all_results if not result.get("error") and result.get("parse_failure")
    )
    low_confidence = sum(
        1
        for result in all_results
        if not result.get("error")
        and not result.get("parse_failure")
        and result.get("parse_source") == SOURCE_FALLBACK
    )
    return {
        "requested": requested,
        "scored": requested - api_errors,
        "api_errors": api_errors,
        "parse_failures_counted_incorrect": parse_failures,
        "low_confidence_parses": low_confidence,
    }


def save_output(out_path: Path, output: dict) -> None:
    """Write the result file atomically.

    Through a temporary file: a run interrupted mid-write would otherwise leave
    truncated JSON where the sweep expects a complete result, and the sweep
    reports an unreadable file as a row of dashes rather than as a failure.
    """
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, ensure_ascii=False)
    tmp_path.replace(out_path)
    print(f"\nSaved -> {out_path}")


def reasoning_enabled(cfg) -> bool | None:
    """Whether to ask the provider to switch reasoning on, off, or leave it alone.

    Three states, and the third is the point: ``None`` sends no parameter at all
    and so hashes -- and therefore caches -- exactly as a run made before this
    knob existed. ``False`` asks the provider to skip reasoning entirely, which is
    what the system prompts already demand in words; note that OpenRouter's
    ``exclude`` is a different thing that generates and bills the reasoning and
    merely hides it, leaving content empty.

    Lives here rather than in each runner because all three need it identically,
    and three copies of a helper is how the runners drifted the last time.
    """
    value = cfg.get("reasoning_enabled", None)
    return None if value is None else bool(value)


def _model_option(cfg, key: str):
    """A field of conf/model/<name_safe>.yaml, or None where it is not set."""
    model = cfg.get("model", None)
    return None if model is None else model.get(key, None)


def merge_system_into_user(cfg) -> bool:
    """Whether this model takes its system prompt inside the user message.

    Set in conf/model for a model whose chat template refuses a system role --
    Mixtral's raises on one -- rather than per run: it is a property of the
    model, and every run of that model must send the same request.
    """
    return bool(_model_option(cfg, "merge_system_into_user"))


def json_constrained(cfg) -> bool:
    """Whether the server is asked for a JSON object (response_format).

    false in conf/model only for a model whose tokenizer none of the server's
    structured-output backends can take (Intern-S1-mini's): its answers, and
    its correction answers, are then read by the parser alone.
    """
    return _model_option(cfg, "json_mode") is not False


def reasoning_effort(cfg) -> str | None:
    """The reasoning effort to ask for (low, medium, high, ...), from conf/model; None sends none."""
    value = _model_option(cfg, "reasoning_effort")
    return None if value is None else str(value)


def reasoning_headroom(cfg) -> int | None:
    """Tokens added to every request's max_tokens for reasoning, from conf/model; None adds none."""
    value = _model_option(cfg, "reasoning_headroom")
    return None if value is None else int(value)


def request_timeout(cfg) -> float:
    """Seconds before a request is abandoned: conf/model's ``timeout``, else the run's.

    A model that reasons for tens of thousands of tokens needs minutes per
    answer, and abandoning it at the run's 60 s would bill the call and retry
    it. Not part of the cache key: it never changes a response.
    """
    value = _model_option(cfg, "timeout")
    if value is None:
        value = cfg.get("timeout", 60.0)
    return float(value)


def max_context(cfg) -> int | None:
    """The served context length requests must fit, from conf/model; None for no cap."""
    value = _model_option(cfg, "max_context")
    return None if value is None else int(value)


def model_request_options(cfg) -> dict:
    """The per-model request options, as entries of the inference config.

    Absent unless set, for the reason ``reasoning_enabled`` is: a model whose
    conf/model names neither sends exactly the request it always did, and must
    hash exactly as it did, or every cached response is fetched again. The
    margin is recorded with the cap because together they decide the budget.
    """
    options: dict = {}
    if merge_system_into_user(cfg):
        options["merge_system_into_user"] = True
    if not json_constrained(cfg):
        options["json_mode"] = False
    context = max_context(cfg)
    if context is not None:
        options["max_context"] = context
        options["max_context_margin"] = CONTEXT_MARGIN
        # The correction prompt then quotes only the head of a long answer.
        options["correction_echo"] = "head that fits the correction budget"
    effort = reasoning_effort(cfg)
    if effort is not None:
        options["reasoning_effort"] = effort
    headroom = reasoning_headroom(cfg)
    if headroom is not None:
        options["reasoning_headroom"] = headroom
    # A digest of the server's chat template and reasoning plugin, by content
    # (cluster/trend_config.py single_call_fingerprint): set only for the models
    # served with one, so that editing the file keys new runs apart.
    serving = _model_option(cfg, "serving_fingerprint")
    if serving:
        options["serving_fingerprint"] = str(serving)
    return options


def client_options(cfg) -> dict:
    """Keyword arguments for the client, for the per-model options that are set.

    Only those: a drop-in client written before the options existed -- the
    Codex harness's -- is then built with exactly the arguments it always was,
    and a model that needs an option fails loudly on a client that lacks it.
    """
    options: dict = {}
    if merge_system_into_user(cfg):
        options["merge_system_into_user"] = True
    if not json_constrained(cfg):
        options["json_mode"] = False
    context = max_context(cfg)
    if context is not None:
        options["max_context"] = context
    effort = reasoning_effort(cfg)
    if effort is not None:
        options["reasoning_effort"] = effort
    headroom = reasoning_headroom(cfg)
    if headroom is not None:
        options["reasoning_headroom"] = headroom
    return options


def drop_ambient_proxy(env=None) -> list[str]:
    """Remove proxy variables the surrounding shell may have set.

    They are dropped by default because an ambient proxy is almost always an
    accident -- a stale ALL_PROXY in a login profile points every request at a
    dead port, and the run then fails with a connection error that reads like an
    OpenRouter outage. Set CHEMBENCH_KEEP_PROXY=1 to keep them: on a network that
    blocks OpenRouter outright the proxy is the only route to it, not a leftover.

    The lowercase spellings are dropped too. httpx honours those as well, so
    leaving them behind defeated the point of clearing the uppercase ones.
    """
    env = os.environ if env is None else env
    if env.get("CHEMBENCH_KEEP_PROXY"):
        return []
    dropped = []
    for name in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        if env.pop(name, None) is not None:
            dropped.append(name)
    return dropped
