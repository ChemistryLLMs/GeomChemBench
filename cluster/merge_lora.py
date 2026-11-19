#!/usr/bin/env python3
"""Merge a LoRA adapter into its base model and save one servable model.

    ~/vllm_env/bin/python cluster/merge_lora.py --base DIR --adapter DIR --out DIR \
        [--chat-template FILE]

For LlaSMol-Mistral-7B (cluster/trend_models.yaml, lora): the adapter
(osunlp/LlaSMol-Mistral-7B, adapter_config.json + adapter_model.bin) on its
pretrained base (mistralai/Mistral-7B-v0.1, safetensors). vLLM then serves the
merged model like any other, with no LoRA machinery at request time.

Every adapted weight becomes W + (alpha / r) * B @ A, computed in float32 and
stored in the base's dtype (bf16). That is what peft's merge_and_unload does for
a plain LoRA (no DoRA, no fan_in_fan_out, no modules_to_save); anything else in
adapter_config.json stops the script rather than being merged wrongly. Done
by hand with torch and safetensors -- both in ~/vllm_env, as vLLM needs them --
so peft need not be installed.

One shard at a time: peak memory is about one base shard (5 GB) in float32
plus the adapter, ~16 GB of RAM for Mistral-7B; the login node's CPU is enough
(a few minutes). The output gets the base's config and tokenizer files, the
chat template given, merge_info.json (what was merged), and -- only once every
LoRA pair has been applied -- .download_complete, the marker the job scripts
require.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

SUPPORTED = {"peft_type": "LORA", "bias": "none", "fan_in_fan_out": False}


def fail(message: str) -> None:
    print(f"merge_lora: {message}", file=sys.stderr)
    raise SystemExit(1)


def load_adapter(adapter_dir: Path):
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    for key, value in SUPPORTED.items():
        if config.get(key, value) != value:
            fail(f"adapter_config {key}={config.get(key)!r}: only a plain LoRA is merged here")
    if config.get("use_dora") or config.get("modules_to_save") or config.get("rank_pattern") \
            or config.get("alpha_pattern"):
        fail("DoRA, modules_to_save or per-module ranks are not handled")
    # rsLoRA scales by alpha/sqrt(r), not alpha/r; layer selection and replication
    # change which weights the deltas belong to. None of them is handled here.
    if config.get("use_rslora") or config.get("layers_to_transform") is not None \
            or config.get("layers_pattern") or config.get("layer_replication"):
        fail("rsLoRA, layers_to_transform/layers_pattern or layer_replication are not handled")
    scaling = config["lora_alpha"] / config["r"]
    if (adapter_dir / "adapter_model.safetensors").exists():
        from safetensors.torch import load_file

        state = load_file(adapter_dir / "adapter_model.safetensors")
    elif (adapter_dir / "adapter_model.bin").exists():
        import torch

        state = torch.load(adapter_dir / "adapter_model.bin", map_location="cpu", weights_only=True)
    else:
        fail(f"no adapter_model.safetensors or adapter_model.bin in {adapter_dir}")
    # base_model.model.<module>.lora_A.weight -> <module>.weight of the base model
    pairs: dict[str, dict] = {}
    for key, tensor in state.items():
        if not key.startswith("base_model.model."):
            fail(f"unexpected adapter key {key}")
        module, _, kind = key[len("base_model.model."):].rpartition(".lora_")
        if kind not in ("A.weight", "B.weight"):
            fail(f"unexpected adapter key {key}")
        pairs.setdefault(module + ".weight", {})[kind[0]] = tensor
    incomplete = [name for name, ab in pairs.items() if set(ab) != {"A", "B"}]
    if incomplete:
        fail(f"LoRA pairs without both A and B: {incomplete[:3]}")
    return config, scaling, pairs


def merge(base: Path, adapter: Path, out: Path, chat_template: Path | None) -> dict:
    try:
        import torch
        from safetensors.torch import load_file, save_file
    except ImportError as error:
        fail(f"{error}: run this with ~/vllm_env/bin/python (torch and safetensors are vLLM's)")
    config, scaling, pairs = load_adapter(adapter)
    shards = sorted(base.glob("*.safetensors"))
    if not shards:
        fail(f"no safetensors in {base}")
    out.mkdir(parents=True, exist_ok=True)
    merged = set()
    for shard in shards:
        tensors = load_file(shard)
        for name in tensors:
            if name in pairs:
                weight = tensors[name]
                delta = pairs[name]["B"].float() @ pairs[name]["A"].float()
                if delta.shape != weight.shape:
                    fail(f"{name}: LoRA delta {tuple(delta.shape)} vs weight {tuple(weight.shape)}")
                tensors[name] = (weight.float() + scaling * delta).to(weight.dtype).contiguous()
                merged.add(name)
        save_file(tensors, out / shard.name, metadata={"format": "pt"})
        print(f"  {shard.name}: {sum(1 for n in tensors if n in pairs)} weights merged", flush=True)
        del tensors
    missing = sorted(set(pairs) - merged)
    if missing:
        fail(f"{len(missing)} adapted weights not found in the base, e.g. {missing[:3]}")
    for item in base.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and not item.name.startswith("."):
            shutil.copy2(item, out / item.name)
    if chat_template is not None:
        shutil.copy2(chat_template, out / "chat_template.jinja")
    info = {
        "adapter": str(adapter), "base": str(base), "r": config["r"],
        "lora_alpha": config["lora_alpha"], "scaling": scaling, "weights_merged": len(merged),
        "adapter_sha256": hashlib.sha256(
            b"".join(sorted(p.read_bytes()[:1 << 20] for p in adapter.glob("adapter_model.*")))
        ).hexdigest(),
        "torch": torch.__version__,
    }
    (out / "merge_info.json").write_text(json.dumps(info, indent=1))
    (out / ".download_complete").touch()
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chat-template", type=Path)
    args = ap.parse_args()
    info = merge(args.base, args.adapter, args.out, args.chat_template)
    print(f"merged {info['weights_merged']} weights (scaling {info['scaling']:g}) into {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
