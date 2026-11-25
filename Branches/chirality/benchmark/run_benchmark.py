"""
Run chirality benchmark against any model via OpenRouter API.

Usage:
  export OPENROUTER_API_KEY=sk-or-...

  python run_benchmark.py \\
    --input benchmark.json \\
    --output results/gpt4o.json \\
    --model openai/gpt-4o \\
    --limit 100            # optional: run only first N samples total
    --limit_per_task 50    # optional: first N per task type
    --task chirality_rs    # optional: filter to one task
    --delay 0.5            # seconds between requests
    --temperature 0.0      # 0.0 = deterministic (recommended)

Supported tasks:
  chirality_enantiomer → {"answer": "Yes"} / {"answer": "No"}
  chirality_rs         → {"answer": "A"} / {"answer": "B"} / {"answer": "C"}
  chirality_convert    → {"smiles": "..."} — enantiomer SMILES
  chirality_count      → {"count": N} — number of stereocenters
"""

import logging
import os
import re
import sys
from collections import defaultdict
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
    FALLBACK_TAIL_CHARS,
    SOURCE_FALLBACK,
    SOURCE_JSON,
    extract_json_field,
    extract_tag,
    parse_choice,
    strip_echoed_prompt,
    strip_option_lines,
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
    validate_chirality_benchmark,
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
    "chirality_enantiomer": (
        "You are an expert organic chemist specialising in stereochemistry. "
        "You will receive two molecules in separate <SMILES_1> and <SMILES_2> tags "
        "and must classify their relationship: "
        "A) Enantiomers — non-superimposable mirror images, ALL chiral centers inverted (R→S and S→R); "
        "B) Diastereomers — same connectivity, but only SOME centers differ; "
        "C) Structurally different compounds — different molecular graphs. "
        'Respond ONLY with valid JSON: {"answer": "A"}, {"answer": "B"} or {"answer": "C"}. '
        "No chain-of-thought, no explanation."
    ),
    "chirality_rs": (
        "You are an expert organic chemist specialising in stereochemistry. "
        "CIP priority rules assign R (rectus) or S (sinister) to each tetrahedral "
        "chiral center based on the decreasing atomic-number priority of substituents. "
        "You will receive a SMILES and three answer choices: "
        "A) R, B) S, C) No (no defined stereocenter). "
        "Exactly one choice is correct. "
        'Respond ONLY with valid JSON: {"answer": "A"}, {"answer": "B"} or {"answer": "C"}. '
        "No chain-of-thought, no explanation."
    ),
    "chirality_convert": (
        "You are an expert organic chemist specialising in stereochemistry. "
        "The enantiomer of a chiral molecule is its non-superimposable mirror image: "
        "all stereocenters are inverted (R→S and S→R), atomic connectivity is unchanged. "
        "You will receive a SMILES and must return the SMILES of its complete enantiomer. "
        'Respond ONLY with valid JSON: {"smiles": "SMILES_of_enantiomer"}. '
        "No chain-of-thought, no explanation."
    ),
    "chirality_count": (
        "You are an expert organic chemist specialising in stereochemistry. "
        "A tetrahedral stereocenter is an atom carrying four different substituents. "
        "The SMILES you receive is written WITHOUT stereochemistry, so no configuration "
        "is shown: you must find the stereogenic atoms in the molecular graph yourself "
        "and count them. "
        'Respond ONLY with valid JSON: {"count": N} where N is a non-negative integer. '
        "No chain-of-thought, no explanation."
    ),
}

CORRECTION_FORMAT = {
    "chirality_enantiomer": '{"answer": "A"}, {"answer": "B"} or {"answer": "C"}',
    "chirality_rs": '{"answer": "A"}, {"answer": "B"} or {"answer": "C"}',
    "chirality_convert": '{"smiles": "SMILES_of_enantiomer"}',
    "chirality_count": '{"count": N} where N is an integer',
}

ALL_TASKS = ["chirality_enantiomer", "chirality_rs", "chirality_convert", "chirality_count"]
# Declared in the cache key and passed to the correction call from the same
# place, so the two cannot drift: they used to be a literal in
# build_inference_config and a default argument of a locally defined
# correction_request.
CORRECTION_MAX_TOKENS = 512

DEFAULT_SYSTEM_PROMPT = (
    "You are a chemistry assistant. "
    "Always respond with valid JSON only. No reasoning, no explanation."
)

EVALUATOR_VERSION = "chirality-evaluator-v4"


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


def _extract_json_smiles_single(text: str) -> str | None:
    """Extract {"smiles": "..."} from anywhere in the response."""
    value = extract_json_field(text, "smiles")
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], str):
        return value[0].strip() or None
    return None


def _extract_json_count(text: str) -> str | None:
    """Extract {"count": N} from anywhere in the response."""
    value = extract_json_field(text, "count")
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and float(value).is_integer():
        return str(int(value))
    if isinstance(value, str):
        # str.isdigit() is true for "²" and lstrip("+-") passes "--5", both of
        # which int() rejects -- and an exception here lands mid-run, after the
        # API call is paid for and before the row is written.
        try:
            return str(int(value.strip()))
        except ValueError:
            pass
        try:
            # "12.0" is an integer written as a float; the loose fallback used
            # to read its last digits and answer 0.
            number = float(value.strip())
        except ValueError:
            return None
        if number.is_integer():
            return str(int(number))
    return None


def parse_answer_with_source(
    raw_response: str, task: str, prompt: str | None = None
) -> tuple[str | None, str | None]:
    """Extract the answer and report how confidently it was recovered."""
    if raw_response is None:
        return None, None
    # Stripped once, here: the shared parsers below then receive text that is
    # already clean. Passing prompt on as well made both layers do it, which
    # was harmless only because the operation happens to be idempotent.
    raw_response = strip_echoed_prompt(raw_response, prompt)
    if task in ("chirality_enantiomer", "chirality_rs"):
        return parse_choice(raw_response, set("ABC"))
    if task == "chirality_convert":
        value = _extract_json_smiles_single(raw_response)
        if value:
            return value, SOURCE_JSON
        # Every sibling task recovers a well-formed answer that missed the JSON
        # envelope; this one scored a correct SMILES zero for want of braces.
        tagged = extract_tag(raw_response, "SMILES")
        if tagged and _canonicalize(tagged):
            return tagged.strip(), SOURCE_FALLBACK
        # A single token only. SMILES treats everything after a space as a
        # title, so RDKit reads "I don't know" as iodine -- accepting that would
        # turn a refusal into a scored wrong answer and hide it from the
        # parse-failure count.
        bare = raw_response.strip()
        if bare and len(bare.split()) == 1 and _canonicalize(bare):
            return bare, SOURCE_FALLBACK
        return None, None
    if task == "chirality_count":
        value = _extract_json_count(raw_response)
        if value is not None:
            return value, SOURCE_JSON
        # A bare "3" is a real answer to a counting question, so it is recovered
        # rather than scored as a failure — but only from the tail of the
        # response, and flagged so it lands in low_confidence_parses instead of
        # passing as a clean JSON answer.
        loose = re.findall(r"-?\d+", strip_option_lines(raw_response)[-FALLBACK_TAIL_CHARS:])
        return (loose[-1], SOURCE_FALLBACK) if loose else (None, None)
    return raw_response.strip(), SOURCE_JSON


def _canonicalize(smi: str) -> str | None:
    """RDKit canonical SMILES preserving stereochemistry, or None if invalid."""
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smi.strip())
        return Chem.MolToSmiles(mol) if mol else None
    except Exception:
        return None


def score(sample: dict, parsed: str | None) -> dict:
    """
    chirality_enantiomer / chirality_rs: {"correct": bool}
    chirality_convert:                   {"correct": bool, "valid_smiles": bool}
                                          (canonical SMILES match; valid_smiles is
                                          whether the prediction parsed at all)
    chirality_count:                     {"correct": bool}  (exact integer match)
    """
    task = sample["task"]
    gt = sample["raw_output"]

    if task in ("chirality_enantiomer", "chirality_rs"):
        correct = parsed is not None and parsed.strip().upper() == gt.strip().upper()
        return {"correct": correct}

    if task == "chirality_convert":
        gt_can = _canonicalize(gt)
        pred_can = _canonicalize(parsed) if parsed else None
        correct = pred_can is not None and pred_can == gt_can
        return {"correct": correct, "valid_smiles": pred_can is not None}

    if task == "chirality_count":
        try:
            correct = parsed is not None and int(parsed) == int(gt)
        except (ValueError, TypeError):
            correct = False
        return {"correct": correct}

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
        validate_chirality_benchmark,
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
        corr_tag = " [corr]" if used_correction else ""
        valid_tag = ""
        if "valid_smiles" in metrics:
            valid_tag = "  valid_smiles=" + ("yes" if metrics["valid_smiles"] else "no")
        print(
            f"{'OK' if metrics.get('correct') else 'WRONG'}{corr_tag}  "
            f"(pred={parsed!r} gt={sample['raw_output']!r})  acc={cc[0] / cc[1]:.2%}{valid_tag}"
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
    final_valid_smiles_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    total_corrections = 0
    for r in all_results:
        t = r["task"]
        m = r.get("score", {})
        if not r.get("error") and t in final_counts:
            final_counts[t][1] += 1
            if m.get("correct"):
                final_counts[t][0] += 1
        if not r.get("error") and "valid_smiles" in m:
            final_valid_smiles_counts[t][1] += 1
            if m["valid_smiles"]:
                final_valid_smiles_counts[t][0] += 1
        if r.get("correction"):
            total_corrections += 1

    print("\n=== Summary ===")
    print(f"Model:       {cfg.model.name}")
    print(f"Temperature: {cfg.temperature}")
    if total_corrections:
        print(f"Corrections: {total_corrections}")
    for task, (n_correct, n_total) in final_counts.items():
        if n_total:
            print(f"  {task:<30} accuracy = {n_correct}/{n_total} = {n_correct / n_total:.2%}")
            if task in final_valid_smiles_counts:
                v_correct, v_total = final_valid_smiles_counts[task]
                print(
                    f"  {'':<30} valid SMILES = "
                    f"{v_correct}/{v_total} = {v_correct / v_total:.2%}"
                )

    output = {
        "model": cfg.model.name,
        "temperature": cfg.temperature,
        "results": all_results,
        "summary": {
            task: {
                "correct": c,
                "total": t,
                "accuracy": round(c / t, 4),
                **(
                    {
                        "valid_smiles": final_valid_smiles_counts[task][0],
                        "pct_valid_smiles": round(
                            final_valid_smiles_counts[task][0]
                            / final_valid_smiles_counts[task][1],
                            4,
                        ),
                    }
                    if task in final_valid_smiles_counts
                    else {}
                ),
            }
            for task, (c, t) in final_counts.items()
            if t
        },
    }
    if total_corrections:
        output["summary"]["corrections_used"] = total_corrections
    output["summary"]["coverage"] = run_coverage
    # The setting is otherwise visible only inside the opaque per-row
    # inference_fingerprint, so two sweeps run under different reasoning
    # conditions would merge into one table with nothing to tell them apart.
    output["summary"]["reasoning_enabled"] = reasoning_enabled(cfg)

    save_output(out_path, output)
    # Incomplete API coverage must not look like a finished run: run_sweep
    # deletes the output on a non-zero exit rather than reporting it.
    if run_coverage["api_errors"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
