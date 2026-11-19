#!/usr/bin/env python3
"""
Estimate token counts and API costs for the full ChemBench-Struct benchmark.

Usage:
    uv run python scripts/estimate_tokens.py

Requires: pip install tiktoken
"""

import json
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parents[1]

# ── System prompts, read from the runners themselves ─────────────────────────
# These were previously copied here by hand, which is how the estimator ended up
# keying tautomer prompts by names no task used. Importing keeps the estimate
# tied to the prompts that are actually sent.

import importlib.util  # noqa: E402


def _load_prompts(relative_path: str) -> dict:
    module_path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(
        f"runner_{module_path.parent.parent.name}", module_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.SYSTEM_PROMPTS)


SYSTEM_PROMPTS: dict[str, str] = {}
for _runner in (
    "Branches/charges/benchmark/run_benchmark.py",
    "Branches/chirality/benchmark/run_benchmark.py",
    "Branches/tautomers/benchmark/run_benchmark.py",
):
    SYSTEM_PROMPTS.update(_load_prompts(_runner))


DEFAULT_SYSTEM = (
    "You are a chemistry assistant. "
    "Always respond with valid JSON only. No reasoning, no explanation."
)

# ── Model prices ($ per 1M tokens, input / output) ───────────────────────────

MODELS = {
    "Qwen3-235B": (0.0235, 0.0787),
    "DeepSeek-V3": (0.0469, 0.165),
    "DeepSeek-R1": (0.342, 1.7),
    "GPT-4o": (0.556, 1.4),
    "Llama-3.1-70B": (0.013, 0.016),
}

# ── Benchmarks ────────────────────────────────────────────────────────────────

BENCHMARKS = {
    "charges": ROOT / "Branches/charges/benchmark/benchmark.json",
    "chirality": ROOT / "Branches/chirality/benchmark/benchmark.json",
    "tautomers": ROOT / "Branches/tautomers/benchmark/benchmark.json",
}


def main():
    enc = tiktoken.encoding_for_model("gpt-4o")

    print("=== Token counts per benchmark & task ===\n")
    print(f"{'Task':<35} {'N':>6}  {'sys':>5}  {'in':>6}  {'out':>6}  {'total/sample':>13}")
    print("-" * 80)

    grand_in = grand_out = grand_n = 0

    for bench_name, path in BENCHMARKS.items():
        data = json.load(open(path))

        # group by task
        from collections import defaultdict

        by_task = defaultdict(list)
        for item in data:
            by_task[item["task"]].append(item)

        bench_in = bench_out = 0
        for task in sorted(by_task):
            items = by_task[task]
            sys_prompt = SYSTEM_PROMPTS.get(task, DEFAULT_SYSTEM)
            sys_tok = len(enc.encode(sys_prompt))
            in_tok = sum(len(enc.encode(x["input"])) for x in items)
            out_tok = sum(len(enc.encode(x["output"])) for x in items)
            total_in_task = sys_tok * len(items) + in_tok
            n = len(items)
            print(
                f"  {task:<33} {n:>6}  {sys_tok:>5}  {in_tok // n:>6}  {out_tok // n:>6}  "
                f"{(total_in_task // n + out_tok // n):>13}"
            )
            bench_in += total_in_task
            bench_out += out_tok

        print(
            f"  {'[' + bench_name + ' subtotal]':<33}        in={bench_in:,}  out={bench_out:,}\n"
        )
        grand_in += bench_in
        grand_out += bench_out
        grand_n += len(data)

    print("=" * 80)
    print(f"TOTAL samples : {grand_n:,}")
    print(f"TOTAL input   : {grand_in:,} tokens")
    print(f"TOTAL output  : {grand_out:,} tokens")
    print(f"TOTAL combined: {grand_in + grand_out:,} tokens")

    print("\n=== Cost per model (full benchmark, $ USD) ===\n")
    print(f"{'Model':<18} {'Input $':>10} {'Output $':>10} {'Total $':>10}")
    print("-" * 52)
    for model, (p_in, p_out) in MODELS.items():
        ci = grand_in / 1_000_000 * p_in
        co = grand_out / 1_000_000 * p_out
        print(f"{model:<18} {ci:>10.2f} {co:>10.2f} {ci + co:>10.2f}")

    all_cost = sum(
        (grand_in / 1e6 * p_in + grand_out / 1e6 * p_out) for p_in, p_out in MODELS.values()
    )
    print(f"\nAll 5 models combined: ${all_cost:.2f}")
    print("\nNote: DeepSeek-R1 actual output tokens are 5-10x higher due to chain-of-thought.")


if __name__ == "__main__":
    main()
