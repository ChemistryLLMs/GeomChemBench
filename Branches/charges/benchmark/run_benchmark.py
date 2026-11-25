"""
Run partial charges benchmark against any model via OpenRouter API.

Usage:
  export OPENROUTER_API_KEY=sk-or-...

  python run_benchmark.py \\
    model=qwen3_235b \\
    limit_per_task=50 \\
    task=charge_sign          # optional: run only one task

Supported tasks:
  charge_sign        → {"answer": "A"} or {"answer": "B"}
  charge_comparison  → {"answer": "A"/"B"/"C"/"D"}
  charge_ranking     → {"ranking": ["1","2","3","4"]}
  charge_acidic      → {"answer": "A"/"B"/"C"/"D"}
"""

import json
import logging
import os
import sys
from pathlib import Path

import hydra
from dotenv import load_dotenv
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark_cache import (  # noqa: E402
    merge_current_results,
)
from benchmark_client import TaskClient  # noqa: E402
from benchmark_loop import run_samples  # noqa: E402
from benchmark_parsing import (  # noqa: E402
    SOURCE_JSON,
    extract_json_field,
    parse_choice,
    strip_echoed_prompt,
)
from benchmark_runner import (  # noqa: E402
    client_options,
    coverage,
    drop_ambient_proxy,
    model_request_options,
    prepare_run,
    reasoning_enabled,
    request_timeout,
    save_output,
)
from benchmark_validation import (  # noqa: E402
    CHARGE_ACIDIC_OPTIONS,
    validate_charge_benchmark,
)

load_dotenv()

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

try:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
except ImportError:
    pass

drop_ambient_proxy()

SYSTEM_PROMPTS = {
    "charge_sign": (
        "You are an expert computational chemist specialising in molecular electrostatics. "
        "Gasteiger-Marsili partial charges are empirical atomic charges derived from "
        "electronegativity equalisation. The labelled atom is deliberately one whose "
        "charge is small in magnitude, so its element alone does not settle the sign; "
        "the surrounding substituents do. "
        "You will receive a SMILES with one atom labelled [X:1] and must determine "
        "whether its Gasteiger partial charge is positive or negative. "
        'Respond ONLY with valid JSON: {"answer": "A"} (Positive) or {"answer": "B"} (Negative). '
        "No chain-of-thought, no explanation."
    ),
    "charge_comparison": (
        "You are an expert computational chemist specialising in molecular electrostatics. "
        "The four labelled atoms always share the same element, so the answer depends on "
        "their bonding environment — inductive and resonance effects from neighbouring "
        "groups — not on electronegativity differences between elements. "
        "You will receive a SMILES with four atoms labelled [X:1]–[X:4] and must identify "
        "which one has the most negative Gasteiger partial charge. "
        'Respond ONLY with valid JSON: {"answer": "A"}, {"answer": "B"}, '
        '{"answer": "C"} or {"answer": "D"}. '
        "No chain-of-thought, no explanation."
    ),
    "charge_ranking": (
        "You are an expert computational chemist specialising in molecular electrostatics. "
        "The four labelled atoms always share the same element, so the ranking depends on "
        "their bonding environment rather than on differences in elemental electronegativity. "
        "You will receive a SMILES with four atoms labelled [X:1]–[X:4] and must rank them "
        "from most negative to least negative Gasteiger partial charge. "
        'Respond ONLY with valid JSON: {"ranking": ["X","Y","Z","W"]} '
        "where X is the most negative. No chain-of-thought, no explanation."
    ),
    "charge_acidic": (
        "You are an expert computational chemist specialising in molecular electrostatics "
        "and acid-base chemistry. "
        "The answer key is defined operationally: the most acidic H is the one "
        "carrying the highest Gasteiger-Marsili partial charge, as computed by RDKit. "
        "That ordering does not always follow textbook pKa — in this benchmark an "
        "alcohol OH outranks a carboxylic acid OH about as often as not — so applying "
        "a memorised pKa series will cost accuracy. "
        "You will receive a SMILES and 2–4 H-donor options and must identify the H "
        "with the highest Gasteiger partial charge. "
        'Respond ONLY with valid JSON: {"answer": "A"}, {"answer": "B"}, etc. '
        "No chain-of-thought, no explanation."
    ),
}

CORRECTION_FORMAT = {
    "charge_sign": '{"answer": "A"} or {"answer": "B"}',
    "charge_comparison": '{"answer": "A"}, {"answer": "B"}, {"answer": "C"} or {"answer": "D"}',
    "charge_ranking": '{"ranking": ["1","2","3","4"]} with the atom map numbers in order most negative first',
    "charge_acidic": '{"answer": "A"}, {"answer": "B"}, etc.',
}

ALL_TASKS = ["charge_sign", "charge_comparison", "charge_ranking", "charge_acidic"]
# Declared in the cache key and passed to the correction call from the same
# place, so the two cannot drift: they used to be a literal in
# build_inference_config and a default argument of a locally defined
# correction_request.
CORRECTION_MAX_TOKENS = 512

DEFAULT_SYSTEM_PROMPT = "You are a chemistry assistant. Respond with valid JSON only."

EVALUATOR_VERSION = "charge-evaluator-v4"


def build_inference_config(cfg: DictConfig, base_url: str) -> dict:
    config = {
        "base_url": base_url,
        "temperature": float(cfg.temperature),
        "max_tokens": int(cfg.max_tokens),
        "json_mode": True,
        "no_correction": bool(cfg.no_correction),
        "correction_max_tokens": CORRECTION_MAX_TOKENS,
        "correction_template_version": 1,
        "system_prompts": SYSTEM_PROMPTS,
        "correction_formats": CORRECTION_FORMAT,
    }
    # Absent, not None: a run that sends no reasoning parameter must hash exactly
    # as it did before this knob existed, or every cached response for the
    # sub-benchmark is re-fetched at full price for an unchanged request.
    reasoning = reasoning_enabled(cfg)
    if reasoning is not None:
        config["reasoning_enabled"] = reasoning
    # Per-model options from conf/model (system prompt merged into the user
    # message, context cap), absent unless set for the same reason.
    config.update(model_request_options(cfg))
    return config


def _extract_json_ranking(text: str) -> list[str] | None:
    """Extract {"ranking": ["1","2","3","4"]} from anywhere in the response."""
    ranking = extract_json_field(text, "ranking")
    if isinstance(ranking, list):
        items = [str(item).strip() for item in ranking]
        if len(items) == 4 and set(items) == {"1", "2", "3", "4"}:
            return items
    return None


def parse_answer_with_source(raw_response: str, task: str, prompt: str | None = None):
    """Extract the answer and report how confidently it was recovered."""
    if raw_response is None:
        return None, None
    # Stripped once, here: the shared parsers below then receive text that is
    # already clean. Passing prompt on as well made both layers do it, which
    # was harmless only because the operation happens to be idempotent.
    raw_response = strip_echoed_prompt(raw_response, prompt)
    if task in ("charge_sign", "charge_comparison", "charge_acidic"):
        # Taken from the constant the validator enforces, not spelled out here.
        # A hard-coded "ABCD" was right for comparison and wrong for acidity
        # back when that task offered two or three choices: an answer naming a
        # letter the question never listed was recorded as a plain wrong answer
        # at full confidence, so it never reached parse_failures_counted_incorrect.
        if task == "charge_sign":
            valid = {"A", "B"}
        elif task == "charge_acidic":
            valid = set("ABCD"[:CHARGE_ACIDIC_OPTIONS])
        else:
            valid = set("ABCD")
        return parse_choice(raw_response, valid)
    if task == "charge_ranking":
        ranking = _extract_json_ranking(raw_response)
        return (ranking, SOURCE_JSON) if ranking else (None, None)
    return raw_response.strip(), SOURCE_JSON


def kendall_tau(pred: list[str], true: list[str]) -> float:
    """
    Normalized Kendall tau in [-1, 1] between two complete rankings.
    Returns 1.0 for perfect agreement, -1.0 for reversed order.
    """
    n = len(true)
    if n < 2:
        return 1.0

    true_pos = {v: i for i, v in enumerate(true)}
    ## Only consider elements present in both
    common = [v for v in pred if v in true_pos]
    m = len(common)
    if m < 2:
        # Unreachable through _extract_json_ranking, which admits only exact
        # permutations of 1-4. Kept as the minimum rather than 0.0 so that if it
        # ever does become reachable it agrees with score(): 0.0 is what a random
        # ranking is worth, so an unusable answer must not outscore a confidently
        # reversed one.
        return -1.0

    concordant = discordant = 0
    for i in range(m):
        for j in range(i + 1, m):
            ## In pred: common[i] before common[j]
            ## In true: check relative order
            if true_pos[common[i]] < true_pos[common[j]]:
                concordant += 1
            else:
                discordant += 1

    total = m * (m - 1) // 2
    return (concordant - discordant) / total


def score(sample: dict, parsed) -> dict:
    """
    charge_sign / charge_comparison / charge_acidic : {"correct": bool}
    charge_ranking : {"correct": bool, "kendall_tau": float}
    """
    task = sample["task"]
    gt = sample["raw_output"]

    if task in ("charge_sign", "charge_comparison", "charge_acidic"):
        correct = parsed is not None and str(parsed).upper() == gt.strip().upper()
        return {"correct": correct}

    if task == "charge_ranking":
        try:
            true_ranking = json.loads(gt)  ## list[str]
        except (json.JSONDecodeError, TypeError):
            true_ranking = gt.strip().strip("[]").replace('"', "").split(",")
            true_ranking = [x.strip() for x in true_ranking]

        if parsed is None or not isinstance(parsed, list):
            # Not 0.0: that is the value of a random ranking, so an unreadable
            # answer would have been worth more than a confidently reversed
            # one. An unanswered question scores the minimum, which is what
            # "counted incorrect" means for the other tasks.
            return {"correct": False, "kendall_tau": -1.0}

        correct = parsed == true_ranking
        tau = kendall_tau(parsed, true_ranking)
        return {"correct": correct, "kendall_tau": round(tau, 4)}

    return {}


@hydra.main(version_base=None, config_path="conf", config_name="run")
def main(cfg: DictConfig) -> None:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    base_url = cfg.api.base_url
    if not api_key:
        print("Error: set OPENROUTER_API_KEY in .env")
        sys.exit(1)

    inference_config = build_inference_config(cfg, base_url)
    run = prepare_run(
        cfg,
        validate_charge_benchmark,
        parse_answer_with_source,
        score,
        EVALUATOR_VERSION,
        inference_config,
    )
    samples, out_path, cache_path = run.samples, run.out_path, run.cache_path
    cached_results, done_ids = run.cached_results, run.done_ids

    client = TaskClient(
        api_key,
        base_url,
        SYSTEM_PROMPTS,
        DEFAULT_SYSTEM_PROMPT,
        CORRECTION_FORMAT,
        timeout=request_timeout(cfg),
        reasoning_enabled=reasoning_enabled(cfg),
        **client_options(cfg),
    )
    correct_counts: dict[str, list[int]] = {t: [0, 0] for t in ALL_TASKS}
    for r in cached_results:
        t = r["task"]
        if not r.get("error") and t in correct_counts:
            correct_counts[t][1] += 1
            if r.get("score", {}).get("correct"):
                correct_counts[t][0] += 1

    def report(sample, parsed, metrics, used_correction):
        cc = correct_counts[sample["task"]]
        cc[1] += 1
        if metrics.get("correct"):
            cc[0] += 1
        parsed_display = json.dumps(parsed) if isinstance(parsed, list) else repr(parsed)
        corr_tag = " [corr]" if used_correction else ""
        tau_tag = f"  tau={metrics['kendall_tau']:.2f}" if "kendall_tau" in metrics else ""
        print(
            f"{'OK' if metrics.get('correct') else 'WRONG'}{corr_tag}  "
            f"(pred={parsed_display} gt={sample['raw_output']!r})"
            f"{tau_tag}  acc={cc[0] / cc[1]:.2%}"
        )

    new_results = run_samples(
        cfg,
        client,
        samples,
        cache_path,
        done_ids,
        parse_answer=parse_answer_with_source,
        score=score,
        evaluator_version=EVALUATOR_VERSION,
        inference_config=inference_config,
        correction_max_tokens=CORRECTION_MAX_TOKENS,
        report=report,
    )

    all_results = merge_current_results(cached_results, new_results, samples)
    run_coverage = coverage(all_results, len(samples))

    final_counts: dict[str, list[int]] = {t: [0, 0] for t in ALL_TASKS}
    total_corrections = 0
    total_tau: dict[str, list[float]] = {"charge_ranking": []}

    for r in all_results:
        t = r["task"]
        if not r.get("error") and t in final_counts:
            final_counts[t][1] += 1
            if r.get("score", {}).get("correct"):
                final_counts[t][0] += 1
        if r.get("correction"):
            total_corrections += 1
        if t == "charge_ranking" and "kendall_tau" in r.get("score", {}):
            total_tau["charge_ranking"].append(r["score"]["kendall_tau"])

    print("\n=== Summary ===")
    print(f"Model:       {cfg.model.name}")
    print(f"Temperature: {cfg.temperature}")
    if total_corrections:
        print(f"Corrections: {total_corrections}")

    summary: dict = {}
    for task, (n_correct, n_total) in final_counts.items():
        if not n_total:
            continue
        acc = n_correct / n_total
        print(f"  {task:<30} accuracy = {n_correct}/{n_total} = {acc:.2%}", end="")
        entry: dict = {"correct": n_correct, "total": n_total, "accuracy": round(acc, 4)}
        if task == "charge_ranking" and total_tau["charge_ranking"]:
            taus = total_tau["charge_ranking"]
            avg_tau = sum(taus) / len(taus)
            print(f"  mean_kendall_tau = {avg_tau:.3f}", end="")
            entry["mean_kendall_tau"] = round(avg_tau, 4)
        print()
        summary[task] = entry

    if total_corrections:
        summary["corrections_used"] = total_corrections
    summary["coverage"] = run_coverage
    # The setting is otherwise visible only inside the opaque per-row
    # inference_fingerprint, so two sweeps run under different reasoning
    # conditions would merge into one table with nothing to tell them apart.
    summary["reasoning_enabled"] = reasoning_enabled(cfg)

    output = {
        "model": cfg.model.name,
        "temperature": cfg.temperature,
        "results": all_results,
        "summary": summary,
    }
    save_output(out_path, output)
    # Incomplete API coverage must not look like a finished run: run_sweep
    # deletes the output on a non-zero exit rather than reporting it.
    if run_coverage["api_errors"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
