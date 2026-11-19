#!/usr/bin/env python3
"""Store a float32 checkpoint in bfloat16, the dtype vLLM serves it in.

    ~/vllm_env/bin/python cluster/convert_bf16.py --src DIR --out DIR

For ether0 (cluster/trend_models.yaml): futurehouse/ether0 is published in
float32, 88 GB in 21 shards, and vLLM (--dtype bfloat16) casts every tensor as
it loads it. Read from ~/models on /home, that took two jobs past their
20-minute wait (4452230, 4452002 on 2026-10-26). Cast once here instead, into
the workspace, and every job reads half the bytes from the faster /scratch.

The cast is the one vLLM makes: its weight loaders copy_ each float32 tensor
into a bfloat16 parameter, which rounds to nearest even exactly as .to() does,
so the weights on the GPU are bit for bit the same. Only float32 tensors are
cast; any other is written as it is. Every shard is read back and compared
with the cast of its source before the next one is written.

The shard names and the index's weight_map stay; the index's total_size is
recomputed, and config.json says bfloat16. The other top-level files
(tokenizer, chat template, generation config, licence) are copied unchanged,
convert_info.json records the source, and .download_complete -- the marker the
job scripts require -- is written only after the last shard checked out. One
shard at a time: ~12 GB of RAM for ether0's 4.2 GB shards; the login node's
CPU is enough (I/O bound, some minutes).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

INDEX = "model.safetensors.index.json"


def fail(message: str) -> None:
    print(f"convert_bf16: {message}", file=sys.stderr)
    raise SystemExit(1)


def convert(src: Path, out: Path) -> dict:
    try:
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file, save_file
    except ImportError as error:
        fail(f"{error}: run this with ~/vllm_env/bin/python (torch and safetensors are vLLM's)")
    if (out / ".download_complete").exists():
        fail(f"{out} is already complete; remove it first to convert again")
    if not (src / INDEX).is_file():
        fail(f"no {INDEX} in {src}")
    index = json.loads((src / INDEX).read_text(encoding="utf-8"))
    shards = sorted(set(index["weight_map"].values()))
    missing = [s for s in shards if not (src / s).is_file()]
    if missing:
        fail(f"shards named in the index are missing from {src}: {missing[:3]}")
    out.mkdir(parents=True, exist_ok=True)
    total = cast = 0
    for shard in shards:
        tensors = load_file(src / shard)
        with safe_open(src / shard, framework="pt") as handle:
            metadata = handle.metadata()
        converted = {name: t.to(torch.bfloat16) if t.dtype == torch.float32 else t
                     for name, t in tensors.items()}
        save_file(converted, out / shard, metadata=metadata)
        back = load_file(out / shard)
        if back.keys() != tensors.keys():
            fail(f"{shard}: tensor names differ after writing")
        for name, tensor in converted.items():
            if back[name].dtype != tensor.dtype or not torch.equal(back[name], tensor):
                fail(f"{shard}: {name} reads back differently")
        cast += sum(1 for t in tensors.values() if t.dtype == torch.float32)
        total += sum(t.numel() * t.element_size() for t in converted.values())
        print(f"  {shard}: {len(tensors)} tensors", flush=True)
        del tensors, converted, back
    index.setdefault("metadata", {})["total_size"] = total
    (out / INDEX).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    for key in ("torch_dtype", "dtype"):
        if key in config:
            config[key] = "bfloat16"
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for item in src.iterdir():
        if item.is_file() and not item.name.startswith(".") and item.suffix != ".safetensors" \
                and item.name not in (INDEX, "config.json"):
            shutil.copy2(item, out / item.name)
    info = {"source": str(src), "shards": len(shards), "tensors_cast": cast,
            "total_size": total, "torch": torch.__version__}
    (out / "convert_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    (out / ".download_complete").touch()
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    info = convert(args.src.expanduser(), args.out.expanduser())
    print(f"cast {info['tensors_cast']} tensors to bfloat16 ({info['total_size'] / 1e9:.1f} GB) into {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
