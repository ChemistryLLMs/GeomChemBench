#!/usr/bin/env python3
"""Load each model's config and tokenizer and render its chat templates, on CPU.

Run on the login node before a GPU job does the same and fails there:

    ~/vllm_env/bin/python cluster/check_model_load.py chemllm_7b internlm2_chat_7b ...
    ~/vllm_env/bin/python cluster/check_model_load.py --pairs     # every fine-tune-pair model

For every model whose weights are on disk (the workspace, or ~/models for
external weights) it

  * loads the config the way vLLM will -- trust_remote_code where the registry
    serves the model with it, the registry's --hf-overrides applied -- and prints
    what decides the RoPE (rope_scaling, rope_theta) and the context;
  * loads the tokenizer the way vLLM does (vllm.tokenizers get_tokenizer, which
    for some model types bypasses the remote code), and checks that it gives
    the question back when decoding it and that the prompt's token ids lie
    within the vocabulary;
  * renders the single-call chat template (the registry's --chat-template if it
    names one), system prompt merged into the user turn where the model needs it;
  * for a model with tool runs: renders the tool job's template with the
    run_python tool offered, and one assistant tool call followed by its result,
    as the harness sends them.

Nothing is sent to a server and no weights are read. Exit status 1 if any
model failed a step.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster"))
sys.path.insert(0, str(ROOT / "scripts"))

import trend_config  # noqa: E402

SYSTEM = "Always respond with valid JSON only. No reasoning, no explanation."
QUESTION = 'Is <SMILES> CCO </SMILES> an alcohol? Respond with JSON only: {"answer": "Yes"} or {"answer": "No"}'


def flag_value(args: list[str], flag: str) -> str | None:
    for name, value in zip(args, args[1:]):
        if name == flag:
            return value
    return None


def messages_for(entry: dict) -> list[dict]:
    if entry["merge_system_into_user"]:
        return [{"role": "user", "content": f"{SYSTEM}\n\n{QUESTION}"}]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": QUESTION}]


def template_text(args: list[str]) -> str | None:
    path = flag_value(args, "--chat-template")
    return None if path is None else (ROOT / path).read_text(encoding="utf-8")


def check(entry: dict) -> list[str]:
    from transformers import AutoConfig, AutoTokenizer

    name = entry["name_safe"]
    problems: list[str] = []
    directory = Path(trend_config.model_dir(entry)).expanduser()
    if not trend_config.weights_ready(entry):
        return [f"weights not complete in {directory} -- download first"]
    remote = "--trust-remote-code" in entry["extra_vllm_args"]
    overrides = flag_value(entry["extra_vllm_args"], "--hf-overrides")
    vocabulary = None

    try:
        config = AutoConfig.from_pretrained(directory, trust_remote_code=remote)
        for key, value in (json.loads(overrides) if overrides else {}).items():
            setattr(config, key, value)
        text = getattr(config, "text_config", config)
        vocabulary = getattr(text, "vocab_size", None)
        print(f"  config: {getattr(config, 'architectures', None)}, "
              f"rope_scaling={getattr(text, 'rope_scaling', None)}, "
              f"rope_theta={getattr(text, 'rope_theta', None)}, "
              f"rope_parameters={getattr(text, 'rope_parameters', None)}, "
              f"max_position_embeddings={getattr(text, 'max_position_embeddings', None)}")
        scaling = getattr(text, "rope_scaling", None) or {}
        if isinstance(scaling, dict) and scaling.get("type", scaling.get("rope_type")) == "dynamic" \
                and not ({"factor", "alpha"} & set(scaling)):
            problems.append(f"rope_scaling {scaling} is dynamic without factor/alpha: vLLM 0.29 refuses it")
    except Exception:  # noqa: BLE001 -- report every failure, go on with the next step
        problems.append("config: " + traceback.format_exc(limit=2).strip().splitlines()[-1])

    single = trend_config.single_vllm_args(entry)
    modes = [value for flag, value in zip(single, single[1:]) if flag == "--tokenizer-mode"]
    mode = modes[-1] if modes else "auto"
    try:
        if mode == "mistral":  # vLLM's own Mistral tokenizer renders no Hugging Face template
            tokenizer = AutoTokenizer.from_pretrained(directory, trust_remote_code=remote)
        else:
            from vllm.tokenizers.registry import get_tokenizer

            tokenizer = get_tokenizer(str(directory), trust_remote_code=remote, tokenizer_mode=mode)
    except Exception:  # noqa: BLE001
        return problems + ["tokenizer: " + traceback.format_exc(limit=2).strip().splitlines()[-1]]
    print(f"  tokenizer: {type(tokenizer).__name__}, {len(tokenizer)} tokens")
    # A tokenizer that loads can still be wrong: InternLM2's own fast one under
    # transformers 5.17 drops the spaces between words.
    decoded = tokenizer.decode(tokenizer(QUESTION, add_special_tokens=False)["input_ids"])
    if decoded != QUESTION:
        problems.append(f"tokenizer: the question decodes back as {decoded!r}")

    kwargs = dict(entry["chat_template_kwargs"])
    try:
        rendered = tokenizer.apply_chat_template(
            messages_for(entry), tokenize=False, add_generation_prompt=True,
            chat_template=template_text(trend_config.single_vllm_args(entry)), **kwargs)
        print(f"  single-call prompt ({len(rendered)} chars): {rendered[-160:]!r}")
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        if vocabulary and max(ids) >= vocabulary:
            problems.append(f"tokenizer: prompt token id {max(ids)} past the model's {vocabulary}")
    except Exception:  # noqa: BLE001
        problems.append("single-call template: " + traceback.format_exc(limit=2).strip().splitlines()[-1])

    if entry["tool_port"] is not None and entry["tool_parser"]:
        import tool_harness

        template = template_text(trend_config.tool_vllm_args(entry))
        tools = [tool_harness.tool_spec()]
        call = {"id": "call_0", "type": "function",
                "function": {"name": "run_python", "arguments": json.dumps({"code": "print(1)"})}}
        turn = messages_for(entry) + [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_0", "content": "1\n"},
        ]
        for label, msgs in (("tools offered", messages_for(entry)), ("after a tool call", turn)):
            try:
                rendered = tokenizer.apply_chat_template(
                    msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                    chat_template=template, **kwargs)
                if "run_python" not in rendered:
                    problems.append(f"tool template ({label}): the tool is not in the prompt")
                print(f"  tool prompt, {label} ({len(rendered)} chars): {rendered[-160:]!r}")
            except Exception:  # noqa: BLE001
                problems.append(f"tool template ({label}): "
                                + traceback.format_exc(limit=2).strip().splitlines()[-1])
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*")
    ap.add_argument("--pairs", action="store_true", help="every fine-tune-pair model")
    args = ap.parse_args()
    registry = trend_config.load_registry()
    names = list(args.names) + ([n for n, e in registry.items() if e["pair"]] if args.pairs else [])
    unknown = [n for n in names if n not in registry]
    if unknown or not names:
        print(f"unknown or no models: {unknown}", file=sys.stderr)
        return 2
    failed = {}
    for name in dict.fromkeys(names):
        print(f"=== {name}")
        missing = trend_config.missing_files(registry[name], tools=True)
        problems = [f"not on disk: {', '.join(missing)}"] if missing else check(registry[name])
        for problem in problems:
            print(f"  FAIL {problem}")
        if problems:
            failed[name] = problems
    print("\n" + ("all checks passed" if not failed else f"failed: {', '.join(failed)}"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
