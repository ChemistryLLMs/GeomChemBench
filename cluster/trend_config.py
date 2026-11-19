#!/usr/bin/env python3
"""Read cluster/trend_models.yaml for the trend-series scripts.

The registry says what each model is (size, release date, series) and how to
serve it (GPUs, node type, vLLM arguments). #SBATCH lines and shell scripts
cannot parse YAML, so this prints what they need:

  trend_config.py env qwen35_9b        # shell variables, for eval "$(...)"
  trend_config.py list [--run] [NAME...]  # registry names; --run keeps run: true
  trend_config.py queue                # run: true names, in the order to run them
  trend_config.py files qwen35_9b      # files to download from the Hub
  trend_config.py size qwen35_9b       # bytes those files take
  trend_config.py done qwen35_9b 5000  # exit 0 if that run is complete and valid
  trend_config.py ready ether0         # exit 0 if the weights are complete on disk
  trend_config.py tools-env qwen25_14b # the tool job's shell variables (fine-tune pairs)
  trend_config.py reasoning-smoke ether0 18883   # the reasoning parser works (exit 0)
  trend_config.py lora llasmol_mistral_7b        # base / adapter ids of a LoRA model

Weights of the models still to run live in an hpc-workspace on /scratch, not in
~/models: the shared home quota cannot hold them. The workspace root is
$MODEL_ROOT, or else what `ws_find chembench_models` reports; the three models
already run keep their ~/models paths.

Everything that decides a request -- above all the port, which is part of the
runner's cache key -- is computed here from the registry alone, so a job and
its resubmissions always agree.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = Path(__file__).with_name("trend_models.yaml")
WORKSPACE = "chembench_models"

# Hashed ports land here. The dedicated scripts use 18765-18767; a trend model
# on one of those would share a cache key's endpoint with a finished run.
PORT_RANGE = (18800, 19000)
RESERVED_PORTS = {18765, 18766, 18767}

SERIES = {"size", "date", "ft_pair"}
TREND_SERIES = {"size", "date"}  # the fitted series; ft_pair is scripts/ft_analysis.py's
ROLES = {"ft", "base"}
# Tool-harness ports of the fine-tune pairs. The Qwen3.5 tool runs keep the
# ports scripts/tool_harness.py fixes for them (19000-19006).
TOOL_PORT_RANGE = (19010, 19030)
# What vLLM 0.29 on the cluster registers (checked there, 2026-10).
# internlm2_lenient is cluster/vllm_plugins/internlm2_tools.py, loaded by the
# model's own --tool-parser-plugin; the others ship with vLLM.
TOOL_PARSERS = {"mistral", "hermes", "internlm", "internlm2_lenient", "intern_s1_lenient", "qwen3_coder", "qwen3_xml"}
TOOL_MAX_MODEL_LEN = 32768
DTYPES = {"bfloat16", "float16", "auto"}
REQUIRED = (
    "name_safe", "label", "hf_id", "vendor", "series", "params_b", "release_date",
    "context_len", "max_model_len", "tensor_parallel", "gpus", "constraint", "time",
    "dtype", "chat_template_kwargs", "extra_vllm_args", "merge_system_into_user",
    "gated", "run",
)
OPTIONAL = {
    "active_params_b": None,  # MoE only
    "text_params_b": None,    # multimodal only: the language model without the vision tower
    "served_name": None,      # default: name_safe, which conf/model `name` repeats
    "model_dir": None,        # default: name_safe in the workspace; ~/... kept as written
    "port": None,             # default: hashed from name_safe
    "concurrency": None,      # default: from the size, see concurrency()
    "request_timeout": None,  # default: from the size, see request_timeout()
    "mem_gb": None,           # default: 64 GB per GPU, see mem_gb()
    "reasoning": False,       # a reasoning model: plotted, never fitted
    "chain": 0,               # resubmissions submit_trend.sh queues by default
    "script": None,           # run: false -- the dedicated script that ran it
    "partition": "rocky",
    "cpus_per_task": 8,
    # Single-call job only: vLLM replicas (--data-parallel-size), each on
    # tensor_parallel GPUs, and as many requests in flight per replica. Neither
    # enters the cache key (the endpoint and the request) nor the tool job.
    "data_parallel": 1,
    # Fine-tune pairs (trend_models.yaml documents each); absent on every
    # trend-series model, whose requests they therefore leave as they were.
    "pair": None,
    "role": None,
    "single_call": True,
    "max_tokens": None,
    "reasoning_parser": None,
    "reasoning_plugin": None,
    "reasoning_in_content": False,  # thinking, if any, stays in the content (no parser)
    "external_weights": False,
    "lora": None,
    "native_format": None,
    "tool_port": None,
    "tool_parser": None,
    "tools_unsupported": None,
    "tool_vllm_args": [],
    "tool_max_model_len": TOOL_MAX_MODEL_LEN,
    # The single-call job's own server arguments, after the registry's (a later
    # flag wins), as tool_vllm_args are the tool job's. Empty for every model
    # but Mistral-Small-24B, whose tool job is keyed by its argument list.
    "single_vllm_args": [],
    # vLLM's older GPU model runner (VLLM_USE_V2_MODEL_RUNNER=0) for both jobs;
    # false keeps the default V2 runner. For InternLM2, whose vLLM class the V2
    # runner calls without the intermediate_tensors it requires.
    "v1_model_runner": False,
    # A repository directory whose files replace the downloaded ones of the same
    # name in the model directory (ChemLLM's config and tokenizer):
    # download_trend_models.sh copies them in, and weights_ready requires them.
    "config_files": None,
}
TIME_FORMAT = re.compile(r"^(\d+-)?\d{1,2}:\d{2}:\d{2}$")


def hashed_port(name_safe: str) -> int:
    """A port that depends on the name alone, so every resubmission reuses it."""
    digest = hashlib.sha256(name_safe.encode("utf-8")).digest()
    low, high = PORT_RANGE
    return low + int.from_bytes(digest[:4], "big") % (high - low)


def _release_date(value) -> str:
    # PyYAML reads an unquoted 2026-02-24 as a date; either spelling is accepted.
    if isinstance(value, dt.date):
        return value.isoformat()
    return dt.date.fromisoformat(str(value)).isoformat()


def _check(entry: dict) -> None:
    name = entry["name_safe"]

    def fail(message):
        raise ValueError(f"{REGISTRY.name}: {name}: {message}")

    if not re.fullmatch(r"[a-z0-9_]+", name):
        fail("name_safe must be lowercase letters, digits and underscores")
    if not set(entry["series"]) <= SERIES:
        fail(f"series {entry['series']} outside {sorted(SERIES)}")
    if not entry["params_b"] > 0:
        fail("params_b must be positive")
    active = entry["active_params_b"]
    if active is not None and not 0 < active < entry["params_b"]:
        fail("active_params_b must lie between 0 and params_b")
    text = entry["text_params_b"]
    if text is not None and not 0 < text <= entry["params_b"]:
        fail("text_params_b must lie between 0 and params_b")
    # An unquoted 12:00:00 is a YAML 1.1 base-60 integer (43200), not a time.
    if not isinstance(entry["time"], str) or not TIME_FORMAT.match(entry["time"]):
        fail(f"time {entry['time']!r} must be a quoted HH:MM:SS or D-HH:MM:SS string")
    if entry["dtype"] not in DTYPES:
        fail(f"dtype {entry['dtype']!r} outside {sorted(DTYPES)}")
    if entry["gpus"] != entry["tensor_parallel"] or entry["tensor_parallel"] < 1:
        fail("gpus must equal tensor_parallel: the GPUs of one replica")
    if not isinstance(entry["data_parallel"], int) or entry["data_parallel"] < 1:
        fail("data_parallel must be a positive integer")
    if entry["max_model_len"] > entry["context_len"]:
        fail("max_model_len exceeds the native context")
    if not isinstance(entry["chat_template_kwargs"], dict):
        fail("chat_template_kwargs must be a mapping")
    if not all(isinstance(arg, str) for arg in entry["extra_vllm_args"]):
        fail("extra_vllm_args must be a list of strings")
    for flag in ("merge_system_into_user", "gated", "run", "reasoning", "single_call",
                 "external_weights", "reasoning_in_content", "v1_model_runner"):
        if not isinstance(entry[flag], bool):
            fail(f"{flag} must be true or false")
    paired = "ft_pair" in entry["series"]
    if paired != (entry["pair"] is not None) or paired != (entry["role"] is not None):
        fail("a model of series ft_pair needs pair and role, and only it")
    if entry["role"] is not None and entry["role"] not in ROLES:
        fail(f"role {entry['role']!r} outside {sorted(ROLES)}")
    if not entry["single_call"] and entry["tool_port"] is None:
        fail("single_call: false leaves only tool runs, so it needs a tool_port")
    if entry["max_tokens"] is not None and not 512 <= entry["max_tokens"] <= entry["max_model_len"]:
        fail("max_tokens must lie between 512 and max_model_len")
    if entry["reasoning_parser"] and not (entry["reasoning"] and entry["max_tokens"]):
        fail("a reasoning parser is for a reasoning model with its own max_tokens")
    # Dropping a parser must not leave a run keyed as if it were still there:
    # a reasoning model with its own budget either has a parser or says that its
    # thinking stays in the content (ChemDFM-R), and the two key apart.
    if entry["reasoning"] and entry["max_tokens"] and not entry["reasoning_parser"] \
            and not entry["reasoning_in_content"]:
        fail("a reasoning model with its own max_tokens needs a reasoning_parser "
             "or reasoning_in_content: true")
    if entry["reasoning_in_content"] and entry["reasoning_parser"]:
        fail("reasoning_in_content and reasoning_parser exclude each other")
    # Whether the plugin and template files exist is checked per model when its
    # job is set up (missing_files), never here: one file not yet synced to the
    # cluster must not make the registry unreadable for every queued job.
    if entry["external_weights"] and not entry["model_dir"].startswith(("~", "/")):
        fail("external weights need a ~/ or absolute model_dir")
    if entry["lora"] is not None and set(entry["lora"]) != {"base", "adapter", "chat_template"}:
        fail("lora needs exactly base, adapter and chat_template")
    if entry["tool_port"] is not None:
        if not paired:
            fail("tool runs are only for models of series ft_pair")
        if not TOOL_PORT_RANGE[0] <= entry["tool_port"] < TOOL_PORT_RANGE[1]:
            fail(f"tool_port outside {TOOL_PORT_RANGE}")
        if entry["tool_parser"] is None and not entry["tools_unsupported"]:
            fail("a tool job without a tool_parser needs tools_unsupported: the reason")
    if entry["tool_parser"] is not None:
        if entry["tool_port"] is None or entry["tool_parser"] not in TOOL_PARSERS:
            fail(f"tool_parser needs a tool_port and one of {sorted(TOOL_PARSERS)}")
        if entry["tools_unsupported"]:
            fail("tool_parser and tools_unsupported exclude each other")
    for field in ("tool_vllm_args", "single_vllm_args"):
        if not all(isinstance(arg, str) for arg in entry[field]):
            fail(f"{field} must be a list of strings")


def load_registry(path: Path = REGISTRY) -> dict[str, dict]:
    """name_safe -> entry, with defaults filled in and every field checked."""
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    defaults = document.get("defaults", {})
    registry: dict[str, dict] = {}
    for raw in document["models"]:
        missing = [key for key in REQUIRED if key not in raw]
        if missing:
            raise ValueError(f"{raw.get('name_safe', raw)}: missing {', '.join(missing)}")
        entry = {**OPTIONAL, **defaults, **raw}
        entry["release_date"] = _release_date(entry["release_date"])
        entry["served_name"] = entry["served_name"] or entry["name_safe"]
        entry["model_dir"] = entry["model_dir"] or entry["name_safe"]
        entry["port"] = entry["port"] or hashed_port(entry["name_safe"])
        _check(entry)
        if entry["name_safe"] in registry:
            raise ValueError(f"{entry['name_safe']} is listed twice")
        registry[entry["name_safe"]] = entry

    ports: dict[int, str] = {}
    for name, entry in registry.items():
        port = entry["port"]
        if port in ports:
            raise ValueError(f"{name} and {ports[port]} share port {port}: give one a port:")
        ports[port] = name
        if entry["run"] and (port in RESERVED_PORTS or not PORT_RANGE[0] <= port < PORT_RANGE[1]):
            raise ValueError(f"{name}: port {port} outside {PORT_RANGE} or reserved")
        if entry["tool_port"] is not None:
            if entry["tool_port"] in ports:
                raise ValueError(f"{name}: tool_port {entry['tool_port']} is "
                                 f"{ports[entry['tool_port']]}'s port already")
            ports[entry["tool_port"]] = f"{name} (tools)"
    pairs: dict[str, set] = {}
    for entry in registry.values():
        if entry["pair"]:
            pairs.setdefault(entry["pair"], set()).add(entry["role"])
    for pair, roles in pairs.items():
        if roles != ROLES:
            raise ValueError(f"pair {pair} needs an ft and a base model, has {sorted(roles)}")
    return registry


class NoModelRoot(RuntimeError):
    """Neither $MODEL_ROOT nor an existing workspace says where the weights are."""


def model_root() -> Path:
    """The workspace that holds the weights: $MODEL_ROOT, else `ws_find chembench_models`."""
    if os.environ.get("MODEL_ROOT"):
        return Path(os.environ["MODEL_ROOT"]).expanduser()
    try:
        found = subprocess.run(["ws_find", WORKSPACE], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise NoModelRoot(f"MODEL_ROOT is not set and ws_find failed: {error}") from error
    path = found.stdout.strip()
    if found.returncode != 0 or not path:
        raise NoModelRoot(
            f"MODEL_ROOT is not set and there is no workspace {WORKSPACE} "
            f"(create it with: ws_allocate {WORKSPACE} 30)"
        )
    return Path(path)


def model_dir(entry: dict) -> str:
    """Where this model's weights are: in the workspace, unless the registry
    gives a ~/ or absolute path (the models already run, in ~/models)."""
    raw = entry["model_dir"]
    if raw.startswith(("~", "/")):
        return str(Path(raw).expanduser())
    return str(model_root() / raw)


def size_params(entry: dict) -> float:
    """Parameters for the size axis: the language model's, where a vision tower comes with it."""
    return entry["text_params_b"] or entry["params_b"]


def in_trend(entry: dict) -> bool:
    """A member of the size or date series, or a context point ([]): what
    scripts/trend_analysis.py reads. A model of the fine-tune pairs only is not."""
    return not entry["series"] or bool(set(entry["series"]) & TREND_SERIES)


def queue(registry: dict[str, dict]) -> list[str]:
    """run: true models in the order to run them: the size series smallest
    first, so its fit fills in early, then the date series oldest first, then
    the models of the fine-tune pairs only, smallest first -- after every
    trend model, so that they never delay one."""
    pending = [entry for entry in registry.values() if entry["run"]]
    size = sorted((e for e in pending if "size" in e["series"]), key=size_params)
    rest = sorted((e for e in pending if "size" not in e["series"] and in_trend(e)),
                  key=lambda e: e["release_date"])
    pairs = sorted((e for e in pending if not in_trend(e)), key=lambda e: (e["params_b"], e["name_safe"]))
    return [entry["name_safe"] for entry in size + rest + pairs]


def weights_gb(entry: dict) -> float:
    """bf16 weight size, the figure GPU memory and load time scale with."""
    return 2.0 * entry["params_b"]


def concurrency(entry: dict) -> int:
    """Requests in flight. Small models batch far more than Qwen3.8-27B's 32."""
    if entry["concurrency"]:
        return int(entry["concurrency"])
    return 128 if entry["params_b"] <= 10 else 64


def request_timeout(entry: dict) -> int:
    """Seconds per request. A 4096-token answer from a dense 70B model sharing four
    GPUs with 63 other requests decodes several times slower than from a 27B one."""
    if entry["request_timeout"]:
        return int(entry["request_timeout"])
    dense_large = entry["active_params_b"] is None and entry["params_b"] >= 60
    return 1200 if dense_large else 900


def mem_gb(entry: dict) -> int:
    """Host memory for the job. Safetensors are memory-mapped, but pytorch .bin
    shards (DeepSeek-67B's) are read whole by torch.load on every tensor-parallel
    rank at once; 64 GB per GPU covers that with room for vLLM's own processes."""
    return int(entry["mem_gb"] or 64 * entry["gpus"])


def disk_gb(entry: dict) -> float:
    """Size of the weight files on disk, 0 before they are there. A float32
    checkpoint is twice its bf16 size (ether0 as published: 88 GB)."""
    directory = Path(model_dir(entry))
    if not directory.is_dir():
        return 0.0
    files = [p for p in directory.iterdir() if p.suffix in (".safetensors", ".bin")]
    return sum(p.stat().st_size for p in files) / 1e9


def load_wait_steps(entry: dict) -> int:
    """10-second checks before giving up on the server coming up.

    Reading the weights dominates, and what is read is the files on disk,
    whatever dtype they are in. From Lustre, Qwen3-235B's 221 GB took 37
    minutes on a cold node and a 20-minute wait failed two jobs in a row. On
    a busy /home, vLLM itself took up to 13 minutes to start before reading
    any weight (2026-10-26), so no model gets less than 45 minutes; a server
    that died is noticed at once anyway.
    """
    size = max(weights_gb(entry), disk_gb(entry))
    if size < 160:
        return 270   # 45 min
    return 450       # 75 min


def vllm_args(entry: dict) -> list[str]:
    """Server arguments besides --model, --served-model-name and --port.

    --generation-config vllm: without it vLLM applies the sampling defaults of
    each model's generation_config.json to every request that does not set
    them. At temperature 0 only repetition_penalty survives that, and only
    Qwen1.5/2/2.5-72B set it (1.05); every other model, the already-run
    Qwen3.8-27B and Qwen3-235B included, sets nothing that acts under greedy
    decoding. Ignoring the files makes every new run plain greedy decoding,
    identical in effect to the runs already made.
    """
    args = ["--max-model-len", str(entry["max_model_len"]), "--gpu-memory-utilization", "0.90"]
    if entry["dtype"] != "auto":
        args += ["--dtype", entry["dtype"]]
    args += ["--generation-config", "vllm"]
    if entry["tensor_parallel"] > 1:
        args += ["--tensor-parallel-size", str(entry["tensor_parallel"])]
    if entry["chat_template_kwargs"]:
        args += ["--default-chat-template-kwargs", json.dumps(entry["chat_template_kwargs"])]
    args += list(entry["extra_vllm_args"])
    # Fine-tune pairs only (absent on every trend model): the parser that keeps
    # a reasoning model's thinking out of the JSON-constrained content.
    if entry["reasoning_plugin"]:
        args += ["--reasoning-parser-plugin", str(ROOT / entry["reasoning_plugin"])]
    if entry["reasoning_parser"]:
        args += ["--reasoning-parser", entry["reasoning_parser"]]
    return args


FILE_FLAGS = ("--chat-template", "--reasoning-parser-plugin", "--tool-parser-plugin")


def _named_files(args: list[str]) -> list[str]:
    """Repository files a server argument list names: chat templates, plugins.
    Relative to the repository, whether written that way or as ROOT/..."""
    names = []
    for flag, value in zip(args, args[1:]):
        if flag in FILE_FLAGS:
            path = Path(value)
            names.append(str(path.relative_to(ROOT)) if path.is_absolute() and path.is_relative_to(ROOT)
                         else value)
    return names


def missing_files(entry: dict, tools: bool = False) -> list[str]:
    """The plugin and template files this model's job needs that are not on disk.

    Checked when the model's own job is set up, not when the registry is read,
    so that a file not yet synced stops only that model."""
    names = _named_files(vllm_args(entry) + list(entry["tool_vllm_args" if tools else "single_vllm_args"]))
    if entry["lora"]:
        names.append(entry["lora"]["chat_template"])
    missing = [name for name in dict.fromkeys(names) if not (ROOT / name).is_file()]
    if entry["config_files"] and not any(path.is_file() for path in (ROOT / entry["config_files"]).glob("*")):
        missing.append(entry["config_files"])
    return missing


def serving_fingerprint(args: list[str]) -> str:
    """A digest of server arguments and of the files they name, by content.

    Cache keys hold this, not the file paths: an edited chat template or plugin
    then keys new runs apart from the answers cached under the old one."""
    digest = hashlib.sha256()
    for arg in args:
        path = Path(arg)
        if path.is_absolute() and path.is_relative_to(ROOT):
            arg = str(path.relative_to(ROOT))
        digest.update(arg.encode() + b"\0")
    for name in _named_files(args):
        digest.update(name.encode() + b"\0" + (ROOT / name).read_bytes() + b"\0")
    return digest.hexdigest()[:16]


def single_call_fingerprint(entry: dict) -> str | None:
    """conf/model serving_fingerprint for a fine-tune-pair model whose server
    arguments name a template or plugin; None (no key change) for every other."""
    if entry["pair"] is None or not _named_files(single_vllm_args(entry)):
        return None
    return serving_fingerprint(single_vllm_args(entry))


def tool_settings(entry: dict) -> dict:
    """How the tool harness serves and keys this model (scripts/tool_harness.py).

    The Qwen3.5 models have no tool fields here: their tool jobs keep the
    harness's own defaults (qwen3_coder, 32768) -- unchanged.
    """
    return {
        "port": entry["tool_port"],
        "parser": entry["tool_parser"],
        "unsupported": entry["tools_unsupported"],
        "max_model_len": entry["tool_max_model_len"],
        "max_tokens": entry["max_tokens"],
        "chat_template_kwargs": entry["chat_template_kwargs"],
        "reasoning_parser": entry["reasoning_parser"],
        "role": entry["role"],
        # The Qwen3.5 models have no tool_port here and keep None, as before. A
        # fine-tune-pair model's tool job is keyed by its whole server argument
        # list and the content of every template and plugin it names.
        "serving": (" ".join(entry["tool_vllm_args"]) or None) if entry["tool_port"] is None
                   else f"sha256:{serving_fingerprint(tool_vllm_args(entry))}",
    }


def tool_vllm_args(entry: dict) -> list[str]:
    """The tool job's server arguments: the registry's own, the context raised
    to tool_max_model_len, tool calling where the model has a tool format, and
    tool_vllm_args last (a later flag wins, e.g. a tokenizer mode)."""
    args = vllm_args(entry)
    args[args.index("--max-model-len") + 1] = str(entry["tool_max_model_len"])
    if entry["tool_parser"]:
        args += ["--enable-auto-tool-choice", "--tool-call-parser", entry["tool_parser"]]
    return args + list(entry["tool_vllm_args"])


def single_vllm_args(entry: dict) -> list[str]:
    """The single-call job's server arguments: the registry's own, then
    single_vllm_args last (a later flag wins, e.g. a tokenizer mode)."""
    replicas = ["--data-parallel-size", str(entry["data_parallel"])] if entry["data_parallel"] > 1 else []
    return vllm_args(entry) + replicas + list(entry["single_vllm_args"])


def weights_ready(entry: dict) -> bool:
    """Whether the weights are complete on disk.

    In the workspace: the .download_complete marker, which the download writes
    only after hf download (or the LoRA merge) succeeded. Weights that were
    there before (external_weights) carry no marker: every shard the index
    names, and the config, must be present. A model with config_files needs
    them copied in as well.
    """
    directory = Path(model_dir(entry))
    if not entry["external_weights"]:
        return (directory / ".download_complete").is_file() and config_files_in_place(entry)
    if not (directory / "config.json").is_file():
        return False
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        return all((directory / shard).is_file() for shard in shards)
    return any(directory.glob("*.safetensors"))


def config_files_in_place(entry: dict) -> bool:
    """Whether the model directory holds the registry's config_files, byte for byte."""
    if not entry["config_files"]:
        return True
    source = ROOT / entry["config_files"]
    files = [path for path in sorted(source.glob("*")) if path.is_file()]
    target = Path(model_dir(entry))
    return bool(files) and all((target / path.name).is_file()
                               and (target / path.name).read_bytes() == path.read_bytes()
                               for path in files)


def max_context(name: str) -> int | None:
    """The runner's context cap for this model (conf/model max_context), if any."""
    path = ROOT / f"Branches/tautomers/benchmark/conf/model/{name}.yaml"
    if not path.exists():
        return None
    value = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("max_context")
    return None if value is None else int(value)


def job_name(entry: dict) -> str:
    """One name per model: --dependency=singleton then lets only one job of it
    run at a time, and the chain is cancelled by exactly this name."""
    return f"trend_{entry['name_safe']}"


def shell_env(entry: dict) -> str:
    """Bash assignments for one model; VLLM_ARGS is an array."""
    values = {
        "MODEL_NAME": entry["name_safe"],
        "LABEL": entry["label"],
        "HF_ID": entry["hf_id"],
        "SERVED_NAME": entry["served_name"],
        "MODEL_DIR": model_dir(entry),
        "PORT": entry["port"],
        "TP": entry["tensor_parallel"],
        "GPUS": entry["gpus"],
        "SINGLE_GPUS": entry["gpus"] * entry["data_parallel"],
        "CONSTRAINT": entry["constraint"],
        "TIME": entry["time"],
        "PARTITION": entry["partition"],
        "CPUS": entry["cpus_per_task"],
        "MEM": f"{mem_gb(entry)}G",
        "CHAIN": entry["chain"],
        "JOB_NAME": job_name(entry),
        "CONCURRENCY": concurrency(entry) * entry["data_parallel"],
        "TIMEOUT": request_timeout(entry),
        "LOAD_WAIT_STEPS": load_wait_steps(entry),
        "MAX_CONTEXT": max_context(entry["name_safe"]) or "",
        "GATED": str(entry["gated"]).lower(),
        "RUN": str(entry["run"]).lower(),
        "SCRIPT": entry["script"] or "",
        # Empty for every trend model, so its job runs exactly as before.
        "MAX_TOKENS": entry["max_tokens"] or "",
        "REASONING_PARSER": entry["reasoning_parser"] or "",
        "SINGLE_CALL": str(entry["single_call"]).lower(),
        "EXTERNAL": str(entry["external_weights"]).lower(),
        "PAIR": entry["pair"] or "",
        "ROLE": entry["role"] or "",
        "CONFIG_FILES": entry["config_files"] or "",
    }
    lines = [f"{key}={shlex.quote(str(value))}" for key, value in values.items()]
    lines.append("VLLM_ARGS=(" + " ".join(shlex.quote(arg) for arg in single_vllm_args(entry)) + ")")
    # Set or cleared for every model: the pipeline evaluates one model's
    # variables after another's in the same shell, and sbatch passes its
    # environment on, so an export left over would reach another model's job.
    lines.append("export VLLM_USE_V2_MODEL_RUNNER=0" if entry["v1_model_runner"]
                 else "unset VLLM_USE_V2_MODEL_RUNNER")
    return "\n".join(lines)


# What vLLM reads besides the weights: config, generation defaults, tokenizer
# (tokenizer.json, tokenizer.model, vocab/merges), chat template, and the
# processor configs a multimodal architecture loads even with images disabled.
AUX_SUFFIXES = (".json", ".model", ".txt", ".tiktoken", ".jinja", ".model.v3")


def select_weight_files(files: list[str]) -> list[str]:
    """The files of a Hub repo that serving needs, and no second copy of the weights.

    Hugging Face-format safetensors when the repo has them; otherwise the
    pytorch .bin shards. Subdirectories (Meta's and Mistral's original/
    checkpoints) and consolidated.* files hold the same weights in another
    format and are never fetched.
    """
    top = [name for name in files if "/" not in name]
    safetensors = [
        name for name in top
        if name.endswith(".safetensors") and not name.startswith("consolidated")
    ]
    if safetensors:
        weights = safetensors + [name for name in top if name.endswith(".safetensors.index.json")]
    else:
        bins = [name for name in top if name.startswith("pytorch_model") and name.endswith(".bin")]
        if not bins:
            raise ValueError("no Hugging Face-format weights (safetensors or pytorch_model*.bin)")
        weights = bins + [name for name in top if name.endswith(".bin.index.json")]
    aux = [
        name for name in top
        if name.endswith(AUX_SUFFIXES) and not name.endswith(".index.json")
    ]
    return sorted(set(weights) | set(aux))


def hub_selection(entry: dict) -> tuple[list[str], int]:
    """The files to download and their total size in bytes, from the Hub.

    For a LoRA model: the base model's files (the adapter is a few hundred MB
    on top, fetched by its own call), whose size the merged model also has.
    """
    from huggingface_hub import HfApi

    repo = entry["lora"]["base"] if entry["lora"] else entry["hf_id"]
    info = HfApi().model_info(repo, files_metadata=True)
    sizes = {sibling.rfilename: sibling.size or 0 for sibling in info.siblings}
    chosen = select_weight_files(sorted(sizes)) + remote_code_files(entry, sorted(sizes))
    return chosen, sum(sizes[name] for name in chosen)


def remote_code_files(entry: dict, files: list[str]) -> list[str]:
    """The repo's own Python files, for a model served with --trust-remote-code
    (InternLM2's and Intern-S1's tokenizer and config classes): the compute
    nodes cannot fetch them. None for every other model."""
    if "--trust-remote-code" not in entry["extra_vllm_args"]:
        return []
    return [name for name in files if "/" not in name and name.endswith(".py")]


def reasoning_smoke(entry: dict, port: int) -> tuple[bool, str]:
    """One JSON-mode request to a reasoning model: the thinking must come back
    in its own field and the content must parse as JSON. A parser that does not
    fit leaves the thinking in the content, or the JSON grammar cuts it off."""
    try:
        import httpx
    except ImportError:  # openai >= 3 ships the same API as httpx2 (the cluster's runner env)
        import httpx2 as httpx

    body = {
        "model": entry["served_name"], "max_tokens": entry["max_tokens"] or 2048,
        "temperature": 0.0, "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": (
            "Is the molecule CCO (ethanol) an alcohol? Think it over, then reply with "
            'JSON only: {"answer": "Yes"} or {"answer": "No"}.')}],
    }
    try:
        response = httpx.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body,
                              timeout=600, trust_env=False)
        message = response.json()["choices"][0]["message"]
    except Exception as error:  # noqa: BLE001 -- any failure fails the check
        return False, f"request failed: {error}"
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    content = message.get("content") or ""
    try:
        json.loads(content)
    except ValueError:
        return False, f"content is not JSON: {content[:300]!r} (reasoning {len(reasoning)} chars)"
    if not reasoning.strip():
        return False, f"no reasoning came back apart from the content {content[:200]!r}"
    return True, f"reasoning {len(reasoning)} chars, content {content[:120]!r}"


def run_complete(name: str, limit: int) -> bool:
    """Whether all three result files of this run pass the summary table's checks.

    The same validation run_sweep applies -- complete per-task coverage, no API
    errors, fingerprints of the current benchmark -- so a resubmission that finds
    the run complete can stop before loading the weights.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_sweep

    return all(run_sweep.load_summary(bench, name, limit) for bench in run_sweep.BENCHMARKS)


def tools_shell_env(entry: dict) -> str:
    """Bash assignments for the tool job of a fine-tune-pair model."""
    settings = tool_settings(entry)
    values = {
        "TOOL_PORT": settings["port"] or "",
        "TOOL_PARSER": settings["parser"] or "",
        "TOOLS_UNSUPPORTED": settings["unsupported"] or "",
        "TOOL_MAX_LEN": settings["max_model_len"],
        "CHAT_KWARGS": json.dumps(settings["chat_template_kwargs"]),
    }
    lines = [f"{key}={shlex.quote(str(value))}" for key, value in values.items()]
    lines.append("TOOL_VLLM_ARGS=(" + " ".join(shlex.quote(a) for a in tool_vllm_args(entry)) + ")")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    commands = {"env", "list", "queue", "files", "size", "done", "ready", "tools-env",
                "reasoning-smoke", "lora"}
    if not argv or argv[0] not in commands:
        print(__doc__, file=sys.stderr)
        return 2
    command, args = argv[0], argv[1:]
    registry = load_registry()

    if command == "queue":
        print("\n".join(queue(registry)))
        return 0
    if command == "list":
        only_run = "--run" in args
        names = [arg for arg in args if arg != "--run"]
        unknown = [name for name in names if name not in registry]
        if unknown:
            print(f"not in {REGISTRY.name}: {', '.join(unknown)}", file=sys.stderr)
            return 1
        for name in names or list(registry):
            if only_run and not registry[name]["run"]:
                if names:
                    print(f"{name}: run: false, skipped", file=sys.stderr)
                continue
            print(name)
        return 0

    if not args or args[0] not in registry:
        print(f"not in {REGISTRY.name}: {args[0] if args else '(no name)'}", file=sys.stderr)
        return 1
    entry = registry[args[0]]

    if command in ("env", "tools-env", "lora"):
        missing = missing_files(entry, tools=command == "tools-env")
        if missing:
            print(f"{entry['name_safe']}: not on disk: {', '.join(missing)} (sync cluster/ first)",
                  file=sys.stderr)
            return 1
    if command == "env":
        try:
            print(shell_env(entry))
        except NoModelRoot as error:
            print(f"{entry['name_safe']}: {error}", file=sys.stderr)
            return 1
        return 0
    if command == "files":
        chosen, total = hub_selection(entry)
        print(f"{entry['name_safe']}: {len(chosen)} files, {total / 1e9:.1f} GB", file=sys.stderr)
        print("\n".join(chosen))
        return 0
    if command == "size":
        size = hub_selection(entry)[1]
        # A LoRA model holds its base, the adapter and the merged copy at once.
        print(2 * size + 500_000_000 if entry["lora"] else size)
        return 0
    if command == "ready":
        try:
            return 0 if weights_ready(entry) else 1
        except NoModelRoot as error:
            print(f"{entry['name_safe']}: {error}", file=sys.stderr)
            return 1
    if command == "tools-env":
        if entry["tool_port"] is None:
            print(f"{entry['name_safe']}: no tool runs (no tool_port)", file=sys.stderr)
            return 1
        print(tools_shell_env(entry))
        return 0
    if command == "lora":
        if not entry["lora"]:
            print(f"{entry['name_safe']}: not a LoRA model", file=sys.stderr)
            return 1
        print(f"LORA_BASE={shlex.quote(entry['lora']['base'])}")
        print(f"LORA_ADAPTER={shlex.quote(entry['lora']['adapter'])}")
        print(f"LORA_TEMPLATE={shlex.quote(str(ROOT / entry['lora']['chat_template']))}")
        return 0
    if command == "reasoning-smoke":
        if not entry["reasoning_parser"]:
            print(f"{entry['name_safe']}: no reasoning parser to check")
            return 0
        port = int(args[1]) if len(args) > 1 else entry["port"]
        ok, detail = reasoning_smoke(entry, port)
        print(("reasoning parser works: " if ok else "reasoning parser check failed: ") + detail)
        return 0 if ok else 1
    # done
    limit = int(args[1]) if len(args) > 1 else 5000
    if not entry["single_call"]:
        return 0  # nothing to run: a model kept for its tool runs only
    return 0 if run_complete(entry["name_safe"], limit) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
