"""The trend experiments: model registry, cluster scripts, the runner options
older models need, and the analysis.

Three things here guard money already spent. The registry's ports are part of
every cache key, so a port that moves re-runs a model from scratch. The two new
request options must leave every existing model's request -- and so every
cached and published response -- exactly as it was. And the analysis must
measure what the summary table measures, not a re-implementation of it.
"""

import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from omegaconf import OmegaConf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "Branches", ROOT / "cluster", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import benchmark_cache  # noqa: E402
import benchmark_client  # noqa: E402
import benchmark_loop  # noqa: E402
import benchmark_runner  # noqa: E402
import trend_config  # noqa: E402

BRANCHES = ("tautomers", "chirality", "charges")


def _load(name, relative):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _runner(branch):
    return _load(f"runner_{branch}", f"Branches/{branch}/benchmark/run_benchmark.py")


trend = _load("trend_analysis", "scripts/trend_analysis.py")
REGISTRY = trend_config.load_registry()


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

# Pinned because a port is part of the cache key: if a rename, a new hash or a
# reordering moved one, the next resubmission would start that model over.
PINNED_PORTS = {
    "qwen35_0_8b": 18978, "qwen35_2b": 18926, "qwen35_4b": 18800, "qwen35_9b": 18997,
    "qwen35_27b": 18837, "qwen35_35b_a3b": 18904, "qwen35_122b_a10b": 18889,
    "yi_34b": 18999, "deepseek_67b": 18936, "mixtral_8x7b": 18812, "qwen15_72b": 18951,
    "qwen2_72b": 18809, "qwen25_72b": 18929, "mistral_small_24b": 18964, "glm4_32b": 18890,
    "qwen3_32b": 18976, "olmo31_32b": 18842, "qwen36_27b": 18885, "granite42_30b": 18801,
}


def test_every_model_keeps_its_port():
    for name, port in PINNED_PORTS.items():
        assert REGISTRY[name]["port"] == port, f"{name} moved to port {REGISTRY[name]['port']}"
    ports = [entry["port"] for entry in REGISTRY.values()]
    assert len(ports) == len(set(ports))
    for entry in REGISTRY.values():
        if entry["run"]:
            assert 18800 <= entry["port"] < 19000
            assert entry["port"] not in trend_config.RESERVED_PORTS


def test_finished_models_keep_the_port_and_weights_their_own_script_used():
    """A run: false entry documents a finished run: its port and its ~/models
    directory must be that run's, not the new workspace's."""
    finished = [entry for entry in REGISTRY.values() if not entry["run"]]
    assert {entry["name_safe"] for entry in finished} == {"qwen38_27b", "qwen3_235b", "gpt_oss_120b"}
    for entry in finished:
        script = (ROOT / entry["script"]).read_text()
        assert int(re.search(r"^PORT=(\d+)", script, re.M).group(1)) == entry["port"]
        assert re.search(r"^MODEL_DIR=(\S+)", script, re.M).group(1) == entry["model_dir"]
        assert trend_config.model_dir(entry) == str(Path(entry["model_dir"]).expanduser())


def test_new_weights_live_in_the_workspace(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path))
    assert trend_config.model_dir(REGISTRY["qwen35_9b"]) == str(tmp_path / "qwen35_9b")
    monkeypatch.delenv("MODEL_ROOT")
    monkeypatch.setenv("PATH", str(tmp_path))  # no ws_find to ask
    with pytest.raises(trend_config.NoModelRoot):
        trend_config.model_dir(REGISTRY["qwen35_9b"])


def test_the_size_series_is_the_agreed_qwen35_family():
    # Another harness keys on exactly these ids.
    assert {name for name, e in REGISTRY.items() if "size" in e["series"]} == {
        "qwen35_0_8b", "qwen35_2b", "qwen35_4b", "qwen35_9b", "qwen35_27b",
        "qwen35_35b_a3b", "qwen35_122b_a10b",
    }
    assert REGISTRY["gpt_oss_120b"]["reasoning"] and not REGISTRY["gpt_oss_120b"]["series"]
    # Smallest first, so the size fit fills in early; then the date series by date.
    order = trend_config.queue(REGISTRY)
    assert order[:7] == ["qwen35_0_8b", "qwen35_2b", "qwen35_4b", "qwen35_9b", "qwen35_27b",
                         "qwen35_35b_a3b", "qwen35_122b_a10b"]
    dates = [REGISTRY[name]["release_date"] for name in order[7:19]]
    assert dates == sorted(dates)
    # The fine-tune pairs' own models come after every trend model, so that
    # adding them moved no trend model's place in the queue.
    trend = [name for name in order if trend_config.in_trend(REGISTRY[name])]
    assert order[:19] == trend and len(trend) == 19
    assert all(REGISTRY[name]["series"] == ["ft_pair"] for name in order[19:])


def test_multimodal_models_carry_their_language_model_size():
    for name, entry in REGISTRY.items():
        multimodal = "--limit-mm-per-prompt" in entry["extra_vllm_args"]
        assert (entry["text_params_b"] is not None) == multimodal, name
        if multimodal:
            assert 0.8 * entry["params_b"] < entry["text_params_b"] < entry["params_b"]


def test_registry_refuses_what_yaml_would_silently_misread(tmp_path):
    base = (ROOT / "cluster/trend_models.yaml").read_text()

    unquoted = base.replace('time: "03:00:00"', "time: 12:00:00", 1)
    path = tmp_path / "unquoted.yaml"
    path.write_text(unquoted)
    with pytest.raises(ValueError, match="quoted"):
        trend_config.load_registry(path)

    clash = base.replace("    port: 18800   #", "    port: 18978   #", 1)
    path = tmp_path / "clash.yaml"
    path.write_text(clash)
    with pytest.raises(ValueError, match="share port"):
        trend_config.load_registry(path)


def test_vllm_arguments_match_what_the_qwen38_run_used():
    """The thinking switch and the disabled vision input, spelled as in the script
    that produced the Qwen3.8 results the trend is compared with."""
    args = trend_config.vllm_args(REGISTRY["qwen35_9b"])
    script = (ROOT / "cluster/vllm_eval_qwen38.slurm").read_text()
    for flag in ("--default-chat-template-kwargs", "--limit-mm-per-prompt"):
        value = args[args.index(flag) + 1]
        assert f"{flag} '{value}'" in script
    assert "--tensor-parallel-size" not in args
    big = trend_config.vllm_args(REGISTRY["qwen35_122b_a10b"])
    assert big[big.index("--tensor-parallel-size") + 1] == "4"
    assert trend_config.vllm_args(REGISTRY["yi_34b"])[:2] == ["--max-model-len", "4096"]


def test_every_new_run_decodes_greedily_with_the_hf_chat_template():
    for name, entry in REGISTRY.items():
        if not entry["run"]:
            continue
        args = trend_config.vllm_args(entry)
        # No generation_config.json sampling defaults (Qwen2.5-72B's repetition penalty).
        assert args[args.index("--generation-config") + 1] == "vllm", name
        assert not entry["gated"], name
    # The mode the single-call job ends up in: the last --tokenizer-mode wins.
    for name, mode in (("mixtral_8x7b", "hf"), ("mistral_small_24b", "mistral")):
        args = trend_config.single_vllm_args(REGISTRY[name])
        modes = [value for flag, value in zip(args, args[1:]) if flag == "--tokenizer-mode"]
        assert modes[-1] == mode, name


def test_shell_variables_survive_bash_quoting(tmp_path):
    script = (
        f'eval "$({sys.executable} {ROOT}/cluster/trend_config.py env qwen35_35b_a3b)"; '
        'printf "%s\\n" "$CONSTRAINT" "$PORT" "$TP" "$MEM" "$JOB_NAME" "$MODEL_DIR" '
        '"${#VLLM_ARGS[@]}" "${VLLM_ARGS[@]}"'
    )
    env = {**os.environ, "MODEL_ROOT": str(tmp_path)}
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True, env=env)
    lines = out.stdout.splitlines()
    args = trend_config.vllm_args(REGISTRY["qwen35_35b_a3b"])
    assert lines[:7] == ["type_e|type_f|type_h", "18904", "2", "128G", "trend_qwen35_35b_a3b",
                         str(tmp_path / "qwen35_35b_a3b"), str(len(args))]
    assert lines[7:] == args


def test_every_new_model_has_matching_configs_in_all_three_branches(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path))
    for name, entry in REGISTRY.items():
        if not entry["run"]:
            continue
        for branch in BRANCHES:
            conf = OmegaConf.load(ROOT / f"Branches/{branch}/benchmark/conf/model/{name}.yaml")
            assert conf.name == entry["served_name"] and conf.name_safe == name
            assert bool(conf.get("merge_system_into_user", False)) == entry["merge_system_into_user"]
            # A cap exactly where the served context is shorter than the earlier
            # runs' 8192: a 4096-token answer budget cannot fit there.
            expected = entry["max_model_len"] if entry["max_model_len"] < 8192 else None
            assert conf.get("max_context", None) == expected, name
        # The job checks /tokenize exactly for these.
        assert trend_config.max_context(name) == expected


def test_downloads_take_one_copy_of_the_weights():
    repo = [
        "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "tokenizer.model", "chat_template.jinja", "README.md", "LICENSE",
        "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
        "model.safetensors.index.json", "consolidated.safetensors", "params.json",
        "pytorch_model-00001-of-00002.bin", "pytorch_model.bin.index.json",
        "original/consolidated.00.pth", "original/params.json",
    ]
    chosen = trend_config.select_weight_files(repo)
    assert "model-00001-of-00002.safetensors" in chosen and "model.safetensors.index.json" in chosen
    assert not [f for f in chosen if f.endswith((".bin", ".pth", ".md")) or "/" in f]
    assert "consolidated.safetensors" not in chosen and "pytorch_model.bin.index.json" not in chosen
    assert {"tokenizer.model", "chat_template.jinja", "generation_config.json"} <= set(chosen)

    bin_only = trend_config.select_weight_files(
        ["config.json", "pytorch_model-00001-of-00002.bin", "pytorch_model.bin.index.json"]
    )
    assert bin_only == ["config.json", "pytorch_model-00001-of-00002.bin", "pytorch_model.bin.index.json"]
    with pytest.raises(ValueError):
        trend_config.select_weight_files(["config.json", "original/consolidated.00.pth"])


# --------------------------------------------------------------------------
# Cluster scripts, run against fake Slurm, workspace and Hub commands
# --------------------------------------------------------------------------

_FAKE_SQUEUE = """#!/bin/sh
NAME=; STATE=; FMT=%i
for a in "$@"; do case $a in --name=*) NAME=${a#--name=};; --states=*) STATE=${a#--states=};; %j) FMT=%j;; esac; done
[ -f "$JOBS" ] || exit 0
while read id name state; do
  [ -n "$NAME" ] && [ "$name" != "$NAME" ] && continue
  [ -n "$STATE" ] && [ "$state" != "$STATE" ] && continue
  if [ "$FMT" = %j ]; then echo "$name"; else echo "$id"; fi
done < "$JOBS"
"""
_FAKE_SBATCH = """#!/bin/sh
N=$(( $(cat "$JOBS" 2>/dev/null | wc -l) + 100 ))
for a in "$@"; do case $a in --job-name=*) NAME=${a#--job-name=};; esac; done
echo "$N $NAME PENDING" >> "$JOBS"; echo "$*" >> "$SBATCH_LOG"; echo "$N"
"""
# Pretends the runs named in FAKE_DONE (and their tool runs in FAKE_TOOLS_DONE) finished.
_FAKE_PYTHON = """#!/bin/sh
if [ "$1 $2" = "cluster/trend_config.py done" ]; then
  case " $FAKE_DONE " in *" $3 "*) exit 0;; *) exit 1;; esac
fi
case " $FAKE_DONE " in *" $2 "*) [ "$1" = scripts/verify_run.py ] && exit 0;; esac
if [ "$1 $2" = "scripts/tool_harness.py done" ]; then
  case " $FAKE_TOOLS_DONE " in *" $3 "*) exit 0;; *) exit 1;; esac
fi
if [ "$1 $2" = "cluster/trend_config.py size" ]; then echo 400000000; exit 0; fi
if [ "$1 $2" = "cluster/trend_config.py files" ]; then printf 'config.json\\nmodel.safetensors\\n'; exit 0; fi
exec {python} "$@"
"""
# Sparse weights: du -sb sees 0.4 GB without the disk holding it.
_FAKE_HF = """#!/bin/sh
[ -n "$FAKE_HF_FAIL" ] && exit 1
while [ $# -gt 0 ]; do [ "$1" = --local-dir ] && DIR=$2; shift; done
mkdir -p "$DIR" && echo '{{}}' > "$DIR/config.json" && truncate -s 400000000 "$DIR/model.safetensors"
"""


def _sandbox(tmp_path):
    """A copy of cluster/ beside links to the rest of the tree (so logs/ and
    the workspace stay in tmp_path), and a home with fake environments."""
    root, home, bin_dir, ws = (tmp_path / d for d in ("root", "home", "bin", "ws"))
    for directory in (root / "logs", home / "bench312/bin", home / "vllm_env/bin", bin_dir, ws):
        directory.mkdir(parents=True)
    shutil.copytree(ROOT / "cluster", root / "cluster", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("Branches", "scripts"):
        (root / name).symlink_to(ROOT / name)
    (home / "chembench").symlink_to(root)
    python = _FAKE_PYTHON.replace("{python}", sys.executable)
    files = {
        home / "bench312/bin/python": python, home / "vllm_env/bin/python": python,
        home / "vllm_env/bin/hf": _FAKE_HF.replace("{{}}", "{}"),
        bin_dir / "squeue": _FAKE_SQUEUE, bin_dir / "sbatch": _FAKE_SBATCH,
        bin_dir / "scancel": '#!/bin/sh\necho "$*" >> "$SCANCEL_LOG"\n',
        bin_dir / "ws_find": f"#!/bin/sh\necho {ws}\n", bin_dir / "ws_allocate": "#!/bin/sh\n",
    }
    for path, text in files.items():
        path.write_text(text)
        path.chmod(0o755)
    env = {
        **{k: v for k, v in os.environ.items() if k not in ("MODEL_ROOT", "SLURM_JOB_NAME", "CUDA_VISIBLE_DEVICES")},
        "HOME": str(home), "PATH": f"{bin_dir}:{os.environ['PATH']}", "USER": "me",
        "JOBS": str(tmp_path / "jobs"), "SBATCH_LOG": str(tmp_path / "sbatch.log"),
        "SCANCEL_LOG": str(tmp_path / "scancel.log"),
    }
    return SimpleNamespace(root=root, ws=ws, env=env, jobs=tmp_path / "jobs",
                           sbatch=tmp_path / "sbatch.log", scancel=tmp_path / "scancel.log")


def _bash(box, *args, **env):
    return subprocess.run(["bash", *args], cwd=box.root, env={**box.env, **env},
                          capture_output=True, text=True, timeout=600)


def test_a_failed_setup_cancels_only_this_models_queued_jobs(tmp_path):
    box = _sandbox(tmp_path)
    box.jobs.write_text("200 trend_qwen35_9b PENDING\n201 trend_qwen35_9b RUNNING\n"
                        "202 trend_qwen35_2b PENDING\n203 tools_qwen35_9b_5000 PENDING\n")
    # No GPUs allocated: a setup failure.
    out = _bash(box, "cluster/vllm_eval_trend.slurm", "qwen35_9b",
                SLURM_JOB_NAME="trend_qwen35_9b", SLURM_JOB_ID="201", MODEL_ROOT=str(box.ws))
    assert out.returncode == 1
    assert "GPU" in out.stdout and box.scancel.read_text().split() == ["200"]
    assert "GPU" in (box.root / "logs/trend_qwen35_9b.failed").read_text()

    # Started under any other name, it touches nobody's queue.
    box.scancel.unlink()
    out = _bash(box, "cluster/vllm_eval_trend.slurm", "qwen35_9b",
                SLURM_JOB_NAME="interactive", SLURM_JOB_ID="7", MODEL_ROOT=str(box.ws))
    assert out.returncode == 1 and not box.scancel.exists()


def test_submissions_are_one_per_model_at_a_time_and_paste_safe(tmp_path):
    box = _sandbox(tmp_path)
    out = _bash(box, "cluster/submit_trend.sh", "qwen35_122b_a10b", "--chain", "2")
    lines = box.sbatch.read_text().splitlines()
    assert len(lines) == 3 and out.returncode == 0
    # cHARISMa rejects any --mem, so none is sent unless TREND_MEM asks for it.
    assert all("--job-name=trend_qwen35_122b_a10b" in line and "--mem" not in line for line in lines)
    assert "--dependency=singleton" in lines[0]
    assert "--dependency=afterany:100,singleton" in lines[1]
    # 3-hour pieces on either partition, as the gpt-oss-120b run went
    assert "--time=03:00:00" in lines[0] and "--gres=gpu:4" in lines[0]
    assert "--partition=rocky,gpu-ef-quick" in lines[0]

    dry = _bash(box, "cluster/submit_trend.sh", "qwen35_9b", "--dry").stdout
    assert "type_e\\|type_f\\|type_h" in dry  # quoted for pasting
    bad = _bash(box, "cluster/submit_trend.sh", "qwen35_9b", "--chain")
    assert bad.returncode != 0 and "--chain" in bad.stdout


def test_a_download_reports_what_it_could_not_fetch(tmp_path):
    box = _sandbox(tmp_path)
    failed = _bash(box, "cluster/download_trend_models.sh", "qwen35_0_8b", FAKE_HF_FAIL="1")
    assert failed.returncode == 1 and "qwen35_0_8b" in failed.stdout.splitlines()[-1]
    assert "all done" not in failed.stdout
    assert not (box.ws / "qwen35_0_8b/.download_complete").exists()
    done = _bash(box, "cluster/download_trend_models.sh", "qwen35_0_8b")
    assert done.returncode == 0 and (box.ws / "qwen35_0_8b/.download_complete").exists()


def test_the_pipeline_downloads_within_budget_submits_and_frees_space(tmp_path):
    box = _sandbox(tmp_path)

    def step(**env):
        out = _bash(box, "cluster/trend_pipeline.sh", "step", "--budget-gb", "1", **env)
        assert out.returncode == 0, out.stdout + out.stderr
        return out.stdout

    first = step()  # 0.4 GB each: two fit in 1 GB, the third waits
    assert sorted(p.name for p in box.ws.iterdir()) == ["qwen35_0_8b", "qwen35_2b"]
    assert "qwen35_4b: needs 0.4 GB more" in first
    names = [line.split()[1] for line in box.jobs.read_text().splitlines()]
    # The size/date trend series is single-call only: tools are reserved for
    # the fine-tune comparison pairs.
    assert sorted(names) == sorted(["trend_qwen35_0_8b"] * 4 + ["trend_qwen35_2b"] * 4)

    step()  # nothing changed: nothing new submitted or fetched
    assert len(box.jobs.read_text().splitlines()) == 8

    # 0.8B finished and verified and its jobs are gone: no tool run retains a
    # trend-only model, so its weights are freed immediately.
    box.jobs.write_text("102 trend_qwen35_2b PENDING\n103 trend_qwen35_2b PENDING\n")
    freed = step(FAKE_DONE="qwen35_0_8b")
    assert "deleting weights" in freed and not (box.ws / "qwen35_0_8b").exists()
    assert "tools_qwen35_0_8b" not in box.jobs.read_text()
    assert (box.ws / "qwen35_4b/.download_complete").exists()
    assert "trend_qwen35_4b" in box.jobs.read_text()

    # A recorded setup failure stops resubmission until the file is removed.
    box.jobs.write_text("")
    (box.root / "logs/trend_qwen35_2b.failed").write_text("job 1: vLLM died\n")
    stopped = step(FAKE_DONE="qwen35_0_8b", FAKE_TOOLS_DONE="qwen35_0_8b")
    assert "qwen35_2b: stopped by a failure" in stopped and "trend_qwen35_2b" not in box.jobs.read_text()


# --------------------------------------------------------------------------
# Runner options: unchanged for every existing model
# --------------------------------------------------------------------------

# (branch-independent) result file -> how its run was configured. The stored
# per-row inference_fingerprint must come out of the current code unchanged,
# or the next run would treat every cached response as stale.
STORED_RUNS = {
    "qwen38_27b_5000ppt": ("http://127.0.0.1:18765/v1", None, None),
    "qwen3_235b_5000ppt": ("http://127.0.0.1:18767/v1", None, None),
    "gpt_oss_120b_5000ppt": ("http://127.0.0.1:18766/v1", 6144, None),
    "gpt4o_100ppt": ("https://openrouter.ai/api/v1", None, None),
    "llama_31_70b_100ppt": ("https://openrouter.ai/api/v1", None, None),
    "deepseek_v32_100ppt": ("https://openrouter.ai/api/v1", None, False),
    "kimi_k2_100ppt": ("https://openrouter.ai/api/v1", None, False),
}


def test_stored_results_still_hash_to_their_own_fingerprints():
    checked = 0
    for branch in BRANCHES:
        runner = _runner(branch)
        artifact = None
        for stem, (url, max_tokens, reasoning) in STORED_RUNS.items():
            path = ROOT / f"Branches/{branch}/benchmark/results/{stem}.json"
            if not path.exists():
                continue
            if artifact is None:
                artifact = {
                    s["sample_id"]: s
                    for s in json.loads((ROOT / f"Branches/{branch}/benchmark/benchmark.json").read_text())
                }
            name_safe = stem.rsplit("_", 1)[0]
            cfg = OmegaConf.create({
                "temperature": 0.0,
                "max_tokens": max_tokens or (4096 if branch == "tautomers" else 512),
                "no_correction": False,
                "reasoning_enabled": reasoning,
                # The real conf/model entry, read the way Hydra hands it over.
                "model": OmegaConf.load(ROOT / f"Branches/{branch}/benchmark/conf/model/{name_safe}.yaml"),
            })
            config = runner.build_inference_config(cfg, url)
            rows = [r for r in json.loads(path.read_text())["results"] if not r.get("error")]
            for row in rows[:5] + rows[-5:]:
                found = benchmark_cache.inference_fingerprint(artifact[row["sample_id"]], row["model"], config)
                assert found == row["inference_fingerprint"], f"{branch}/{stem}: {row['sample_id']}"
                checked += 1
    assert checked >= 30


def test_new_options_move_the_cache_key_only_when_set():
    probe_tasks = {"tautomers": "tautomer_detection", "chirality": "chirality_rs", "charges": "charge_sign"}
    for branch in BRANCHES:
        runner = _runner(branch)
        probe = {"sample_id": "probe.test.1", "task": probe_tasks[branch], "input": "q"}
        base = {"temperature": 0.0, "max_tokens": 512, "no_correction": False}

        def key(**model):
            cfg = dict(base)
            if model:
                cfg["model"] = {"name": "m", "name_safe": "m", **model}
            config = runner.build_inference_config(OmegaConf.create(cfg), "http://x/v1")
            return config, benchmark_cache.inference_fingerprint(probe, "m", config)

        plain_config, plain = key()
        assert key(name="m")[1] == plain
        assert key(merge_system_into_user=False)[1] == plain
        assert key(max_context=None)[1] == plain
        merged_config, merged = key(merge_system_into_user=True)
        capped_config, capped = key(max_context=4096)
        assert len({plain, merged, capped, key(merge_system_into_user=True, max_context=4096)[1]}) == 4
        assert merged_config == {**plain_config, "merge_system_into_user": True}
        assert capped_config == {**plain_config, "max_context": 4096,
                                 "max_context_margin": benchmark_client.CONTEXT_MARGIN,
                                 "correction_echo": "head that fits the correction budget"}
        assert key(json_mode=True)[1] == plain
        free_config, free = key(json_mode=False)
        assert free != plain and free_config == {**plain_config, "json_mode": False}


def test_reasoning_headroom_moves_the_cache_key_and_widens_every_request():
    runner = _runner("chirality")
    probe = {"sample_id": "probe.test.1", "task": "chirality_rs", "input": "q"}
    base = {"temperature": 0.0, "max_tokens": 512, "no_correction": False}

    def key(**model):
        cfg = OmegaConf.create({**base, "model": {"name": "m", "name_safe": "m", **model}})
        config = runner.build_inference_config(cfg, "http://x/v1")
        return config, benchmark_cache.inference_fingerprint(probe, "m", config)

    plain_config, plain = key()
    roomy_config, roomy = key(reasoning_headroom=64000)
    assert roomy != plain and roomy_config == {**plain_config, "reasoning_headroom": 64000}
    # A timeout never changes a response, so it never moves the key.
    assert key(timeout=1200)[1] == plain

    client, fake = _client(reasoning_headroom=64000)
    client.call_model("m", "QUESTION", max_tokens=512, json_mode=True, task="demo")
    client.correction_request("m", original_prompt="QUESTION", bad_response="nonsense",
                              task="demo", max_tokens=2048)
    assert [call["max_tokens"] for call in fake.calls] == [64512, 66048]


def test_the_opus_config_reasons_at_high_effort_with_room_in_every_branch():
    for branch in BRANCHES:
        path = ROOT / f"Branches/{branch}/benchmark/conf/model/claude_opus_55_high.yaml"
        cfg = OmegaConf.create({"timeout": 60, "model": OmegaConf.load(path)})
        assert benchmark_runner.client_options(cfg) == {
            "reasoning_effort": "high", "reasoning_headroom": 64000}
        assert benchmark_runner.request_timeout(cfg) == 1200.0
    # Every other model keeps the run's timeout.
    assert benchmark_runner.request_timeout(OmegaConf.create({"timeout": 60, "model": {}})) == 60.0


def test_a_model_without_json_mode_never_asks_for_it():
    client, fake = _client(json_mode=False)
    client.call_model("m", "QUESTION", max_tokens=512, json_mode=True, task="demo")
    client.correction_request("m", original_prompt="QUESTION", bad_response="nonsense", task="demo")
    assert len(fake.calls) == 2 and not any("response_format" in call for call in fake.calls)
    # Only Intern-S1-mini's conf/model sets it, in every branch, and the client gets it.
    for branch in BRANCHES:
        names = [path.stem for path in (ROOT / f"Branches/{branch}/benchmark/conf/model").glob("*.yaml")
                 if OmegaConf.load(path).get("json_mode") is False]
        assert names == ["intern_s1_mini"], branch
    cfg = OmegaConf.create({"model": OmegaConf.load(
        ROOT / "Branches/tautomers/benchmark/conf/model/intern_s1_mini.yaml")})
    assert benchmark_runner.client_options(cfg) == {"json_mode": False}


class _Answering:
    """Answers every request with an A, through whatever constructor it is given."""

    def call_with_retry(self, *args, **kwargs):
        return '{"answer": "A"}'

    def correction_request(self, *args, **kwargs):
        return '{"answer": "A"}'


def _run_runner(branch, task, model, tmp_path, client_class, monkeypatch):
    from hydra import compose, initialize_config_dir

    runner = _runner(branch)
    monkeypatch.setattr(runner, "TaskClient", client_class)
    bench = ROOT / f"Branches/{branch}/benchmark"
    output = tmp_path / f"{branch}_{model}.json"
    with initialize_config_dir(config_dir=str(bench / "conf"), version_base=None):
        cfg = compose("run", overrides=[
            f"model={model}", "limit_per_task=1", f"task={task}",
            f"input={bench}/benchmark.json", f"output={output}",
        ])
    runner.main(cfg)
    return json.loads(output.read_text())


def test_the_codex_harness_client_still_plugs_into_every_runner(tmp_path, monkeypatch):
    """The S9 harness swaps its own client in for TaskClient. Its constructor
    predates the per-model options, so a runner must not pass options that are
    not set -- passing them crashed every harness run with a TypeError."""
    codex = _load("codex_harness", "scripts/codex_harness.py")

    class Codex(_Answering, codex.CodexClient):  # the real constructor, no codex binary
        pass

    for name, value in (("CODEX_HARNESS_MODEL", "m"), ("CODEX_HARNESS_EFFORT", "low"),
                        ("CODEX_HARNESS_USAGE_LOG", str(tmp_path / "usage.jsonl")),
                        ("OPENROUTER_API_KEY", "k")):
        monkeypatch.setenv(name, value)
    for branch, task in (("tautomers", "tautomer_multi_detection"), ("chirality", "chirality_rs"),
                         ("charges", "charge_sign")):
        output = _run_runner(branch, task, "codex_gpt_56_luna_low", tmp_path, Codex, monkeypatch)
        assert output["summary"]["coverage"]["api_errors"] == 0


def test_runners_hand_the_client_exactly_the_options_that_are_set(tmp_path, monkeypatch):
    seen = []

    class Recorder(_Answering):
        def __init__(self, *args, **kwargs):
            seen.append(kwargs)
            self.max_context = kwargs.get("max_context")

        def last_max_tokens(self):
            return 100

    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    for model in ("gpt4o", "mixtral_8x7b", "yi_34b"):
        _run_runner("charges", "charge_sign", model, tmp_path, Recorder, monkeypatch)
    options = [{k: v for k, v in kwargs.items() if k in ("merge_system_into_user", "max_context")}
               for kwargs in seen]
    assert options == [{}, {"merge_system_into_user": True}, {"max_context": 4096}]

    # The tool-use harness's client takes both.
    import tool_harness

    inspect.signature(tool_harness.ToolClient).bind(
        "k", "u", {}, "", {}, timeout=1.0, reasoning_enabled=None,
        merge_system_into_user=True, max_context=4096,
    )


class _FakeCompletions:
    def __init__(self, reply='{"answer": "A"}'):
        self.calls = []
        self.reply = reply

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _client(**options):
    client = benchmark_client.TaskClient(
        "key", "http://127.0.0.1:18999/v1", {"demo": "SYSTEM"}, "DEFAULT",
        {"demo": '{"answer": "A"}'}, **options,
    )
    fake = _FakeCompletions()
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    client.tokenize_backoff = 0
    return client, fake


def test_an_existing_model_sends_exactly_the_request_it_always_did():
    client, fake = _client()
    client.call_model("m", "QUESTION", max_tokens=512, json_mode=True, task="demo")
    client.correction_request("m", original_prompt="QUESTION", bad_response="x" * 9000, task="demo")
    assert fake.calls[0] == {
        "model": "m",
        "max_tokens": 512,
        "temperature": 0.0,
        "messages": [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "QUESTION"}],
        "response_format": {"type": "json_object"},
    }
    # The correction quotes the whole answer, in the template every run used.
    assert fake.calls[1]["messages"][1]["content"] == (
        "QUESTION\n\n"
        f"[Note: your previous response could not be parsed: {'x' * 9000!r}]\n"
        'Respond ONLY with valid JSON in exactly this format: {"answer": "A"}'
    )
    assert client._http is None  # no tokenizer round-trip either


def test_a_merged_system_prompt_reaches_the_correction_request_too():
    client, fake = _client(merge_system_into_user=True)
    client.call_model("m", "QUESTION", task="demo")
    client.correction_request("m", original_prompt="QUESTION", bad_response="nonsense", task="demo")
    for call in fake.calls:
        assert [m["role"] for m in call["messages"]] == ["user"]
        assert call["messages"][0]["content"].startswith("SYSTEM\n\nQUESTION")
    assert "could not be parsed" in fake.calls[1]["messages"][0]["content"]


def _tokenizer(count=None, fail_first=0):
    """A fake /tokenize. ``count`` is a number or a function of the messages."""
    seen = []

    def handler(request):
        payload = json.loads(request.content)
        seen.append((str(request.url), payload))
        if len(seen) <= fail_first:
            return httpx.Response(503)
        value = count(payload["messages"]) if callable(count) else count
        return httpx.Response(200, json={"count": value, "max_model_len": 4096, "tokens": []})

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_the_context_cap_uses_the_servers_own_token_count():
    client, fake = _client(max_context=4096)
    client._http, seen = _tokenizer(count=1000)
    client.call_model("m", "QUESTION", max_tokens=4096, task="demo")
    client.call_model("m", "QUESTION", max_tokens=512, task="demo")
    room = 4096 - 1000 - benchmark_client.CONTEXT_MARGIN
    assert [call["max_tokens"] for call in fake.calls] == [room, 512]
    assert client.last_max_tokens() == 512
    assert len(seen) == 1  # the same prompt is counted once
    url, payload = seen[0]
    assert url == "http://127.0.0.1:18999/tokenize"
    assert payload == {"model": "m", "messages": fake.calls[0]["messages"]}


def test_without_a_working_tokenizer_nothing_is_guessed():
    client, fake = _client(max_context=4096)
    client._http, seen = _tokenizer(count=10, fail_first=10**6)
    assert client.call_with_retry("m", "QUESTION", task="demo", retries=2, backoff=0) is None
    assert fake.calls == []  # the request is not sent on an estimate
    assert len(seen) == 2 * benchmark_client.TOKENIZE_ATTEMPTS

    client, fake = _client(max_context=4096)
    client._http, _ = _tokenizer(count=1000, fail_first=2)  # a blip, then an answer
    client.call_model("m", "QUESTION", max_tokens=4096, task="demo")
    assert fake.calls[0]["max_tokens"] == 4096 - 1000 - benchmark_client.CONTEXT_MARGIN


def test_a_prompt_that_fills_the_context_is_not_sent():
    client, fake = _client(max_context=4096)
    client._http, _ = _tokenizer(count=4090)
    assert client.call_with_retry("m", "QUESTION", max_tokens=512, task="demo", backoff=0) is None
    assert fake.calls == []
    assert not benchmark_client.is_retryable(benchmark_client.ContextOverflowError("full"))


def _two_chars_per_token(messages):
    return sum(len(message["content"]) for message in messages) // 2


def test_a_long_unreadable_answer_is_cut_so_the_correction_has_its_budget():
    client, fake = _client(max_context=4096)
    client._http, _ = _tokenizer(count=_two_chars_per_token)
    bad = "C1=CC=CC=C1." * 2000  # an enumeration that ran to its limit
    client.correction_request("m", original_prompt="QUESTION", bad_response=bad, task="demo",
                              max_tokens=2048)
    sent = fake.calls[0]
    shown = sent["messages"][1]["content"]
    keep = int(re.search(r"Its first (\d+) of (\d+) characters", shown).group(1))
    assert 0 < keep < len(bad) and f"of {len(bad)} characters" in shown
    assert sent["max_tokens"] == 2048  # the full correction budget
    limit = 4096 - 2048 - benchmark_client.CONTEXT_MARGIN
    assert _two_chars_per_token(sent["messages"]) <= limit
    # As much of the answer as fits: one character more would not have.
    one_more = shown.replace(f"Its first {keep} of", f"Its first {keep + 1} of").replace(
        repr(bad[:keep]), repr(bad[: keep + 1]))
    assert _two_chars_per_token(client.messages(one_more, "demo")) > limit
    assert client.last_correction_truncated()

    client.correction_request("m", original_prompt="QUESTION", bad_response="short", task="demo")
    assert "previous response could not be parsed: 'short'" in fake.calls[1]["messages"][1]["content"]
    assert not client.last_correction_truncated()


class _CappedStub:
    """Answers from a script and reports a budget per request, like a capped client."""

    max_context = 4096

    def __init__(self, replies, budgets, truncated=False):
        self.replies, self.budgets = list(replies), list(budgets)
        self.truncated = truncated
        self._last = None

    def call_with_retry(self, model, prompt, **kwargs):
        self._last = self.budgets.pop(0)
        return self.replies.pop(0)

    def correction_request(self, model, **kwargs):
        return self.call_with_retry(model, None)

    def last_max_tokens(self):
        return self._last

    def last_correction_truncated(self):
        return self.truncated


def _loop(tmp_path, client, samples):
    def parse(raw, task, prompt):
        try:
            return json.loads(raw)["answer"], "json"
        except ValueError:
            return None, None

    return benchmark_loop.run_samples(
        OmegaConf.create({"model": {"name": "m"}, "max_tokens": 4096, "temperature": 0.0,
                          "no_correction": False, "delay": 0}),
        client, samples, tmp_path / "out.jsonl", set(),
        parse_answer=parse, score=lambda s, parsed: {"correct": parsed == "A"},
        evaluator_version="v", inference_config={"base_url": "u"},
        correction_max_tokens=512, report=lambda *args: None,
    )


def test_a_capped_run_records_the_budget_each_kept_answer_had(tmp_path):
    samples = [{"sample_id": f"s{i}", "task": "demo", "input": "q", "raw_output": "A"} for i in range(2)]
    client = _CappedStub(['{"answer": "A"}', "unreadable", '{"answer": "A"}'], [3000, 2900, 480],
                         truncated=True)
    rows = _loop(tmp_path, client, samples)
    assert [row["max_tokens"] for row in rows] == [3000, 480]  # the second kept its correction's
    assert rows[1]["correction"] is True and rows[1]["correction_prompt_truncated"] is True
    assert "correction_prompt_truncated" not in rows[0]

    class Uncapped(_CappedStub):
        max_context = None

    rows = _loop(tmp_path, Uncapped(['{"answer": "A"}'], [512]), samples[:1])
    assert "max_tokens" not in rows[0]


def test_a_correction_that_cannot_be_measured_becomes_an_error_row(tmp_path):
    class Unmeasurable(_CappedStub):
        def correction_request(self, model, **kwargs):
            # The class the loop imported: test_critical_fixes re-executes
            # benchmark_client into a second module object.
            raise benchmark_loop.TokenizerUnavailable("/tokenize failed")

    sample = {"sample_id": "s0", "task": "demo", "input": "q", "raw_output": "A"}
    rows = _loop(tmp_path, Unmeasurable(["unreadable"], [3000]), [sample])
    assert rows[0]["error"] is True  # asked again on the next run, not scored unreadable


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


def test_the_main_metrics_are_the_summary_tables_own_columns():
    import run_sweep

    columns = {(task, field) for task, field, *_ in run_sweep.COLUMNS}
    for task, (_, field) in trend.TASKS.items():
        assert (task, field) in columns
        assert trend.score_key(task) == run_sweep._SUMMARY_MEANS[field]
    assert set(trend.TASKS) == set(trend.CHANCE) | trend.EXCLUDED


def test_level0_is_measured_on_the_questions_the_runs_answered(monkeypatch):
    import tier0_baselines

    seen = {}

    def recorder(task):
        def rule(samples):
            seen[task] = [sample["sample_id"] for sample in samples]
            return 0.5, ""
        return rule

    monkeypatch.setattr(tier0_baselines, "RULES", {task: recorder(task) for task in tier0_baselines.RULES})
    floors = trend.level0_floors(20)
    assert set(floors) == set(trend.TASKS) and set(floors.values()) == {0.5}
    for branch in BRANCHES:
        artifact = json.loads((ROOT / f"Branches/{branch}/benchmark/benchmark.json").read_text())
        expected = benchmark_runner.select_samples(artifact, None, 20, None)
        for task in {sample["task"] for sample in expected}:
            assert seen[task] == [s["sample_id"] for s in expected if s["task"] == task]


def test_level0_of_the_full_runs_is_the_published_one():
    import tier0_baselines

    published = {entry["task"]: entry["shortcut_score"] for entry in tier0_baselines.evaluate()}
    floors = trend.level0_floors(5000)
    assert {task: round(value, 4) for task, value in floors.items()} == published


def test_skill_and_dates():
    assert trend.skill(0.75, 0.5) == 0.5
    assert trend.skill(0.5, 0.5) == 0.0
    assert trend.skill(-0.006, -0.006) == 0.0
    assert trend.decimal_year("2024-01-01") == 2024.0
    assert trend.decimal_year("2024-07-02") == pytest.approx(2024 + 183 / 366)
    assert trend.decimal_year("2025-07-02") == pytest.approx(2025 + 182 / 365)


def test_the_aggregate_leaves_out_the_string_solvable_stereo_tasks():
    floors = {task: 0.2 for task in trend.TASKS}
    values = {task: 0.6 for task in trend.TASKS}
    first = trend.aggregate(values, floors)
    assert first == pytest.approx(0.5)
    values["chirality_convert"] = -5.0
    values["chirality_enantiomer"] = -5.0
    assert trend.aggregate(values, floors) == first
    assert trend.aggregate({t: 1.0 for t in trend.TASKS}, floors) == pytest.approx(1.0)
    assert trend.EXCLUDED == {"chirality_convert", "chirality_enantiomer"}
    assert len(trend.AGGREGATE_TASKS) == 9


def test_regression_agrees_with_scipy_and_needs_a_residual():
    rng = np.random.default_rng(3)
    x = np.linspace(0, 2, 9)
    y = 0.2 + 0.1 * x + rng.normal(0, 0.02, x.size)
    fit = trend.regress(y, {"slope": x})
    reference = stats.linregress(x, y)
    assert fit["coef"]["slope"]["estimate"] == pytest.approx(reference.slope)
    assert fit["coef"]["slope"]["se"] == pytest.approx(reference.stderr)
    assert fit["coef"]["slope"]["p"] == pytest.approx(reference.pvalue)
    assert fit["r2"] == pytest.approx(reference.rvalue**2)
    lo, hi = fit["coef"]["slope"]["ci95"]
    t = stats.t.ppf(0.975, x.size - 2)
    assert (hi - lo) / 2 == pytest.approx(t * reference.stderr)
    assert trend.regress(y[:2], {"slope": x[:2]}) is None
    assert trend.regress(y, {"slope": np.ones_like(x)}) is None


def test_the_joint_fit_separates_size_from_date():
    rng = np.random.default_rng(5)
    log_params = rng.uniform(0, 2.3, 12)
    years = rng.uniform(2023.9, 2026.6, 12)
    y = 0.1 + 0.05 * log_params + 0.03 * (years - 2024)
    fit = trend.regress(y, {"log10_params": log_params, "year": years})
    assert fit["coef"]["log10_params"]["estimate"] == pytest.approx(0.05)
    assert fit["coef"]["year"]["estimate"] == pytest.approx(0.03)
    boot = trend.model_bootstrap(y, {"log10_params": log_params, "year": years}, 200, 0)
    assert boot["log10_params"] == pytest.approx([0.05, 0.05]) and boot["n_valid"] > 150


def test_the_question_bootstrap_is_paired_and_honest():
    rng = np.random.default_rng(7)
    values = (rng.random(4000) < 0.6).astype(float)
    a = trend.question_bootstrap(values, "charge_sign", 500, 0)
    b = trend.question_bootstrap(values.copy(), "charge_sign", 500, 0)
    assert np.array_equal(a, b)  # same questions drawn for every model
    lo, hi = trend.percentile_ci(a)
    assert lo < values.mean() < hi
    expected = 2 * 1.96 * math.sqrt(values.mean() * (1 - values.mean()) / values.size)
    assert hi - lo == pytest.approx(expected, rel=0.2)


def _language_params(entry):
    return entry["text_params_b"] or entry["params_b"]


def _synthetic(names, quality, n=1500, seed=11):
    """Per-question 0/1 scores whose skill above Level-0 is ``quality(entry)``."""
    rng = np.random.default_rng(seed)
    level0 = {task: 0.3 for task in trend.TASKS}
    data = {}
    for name in names:
        q = quality(REGISTRY[name])
        tasks = {}
        for task in trend.TASKS:
            values = (rng.random(n) < level0[task] + q * (1 - level0[task])).astype(float)
            tasks[task] = {"value": float(values.mean()), "values": values}
        data[name] = tasks
    return data, level0


def test_the_analysis_recovers_planted_trends():
    def quality(e):
        year = trend.decimal_year(e["release_date"])
        return 0.1 + 0.08 * math.log10(_language_params(e)) + 0.05 * (year - 2024)

    data, level0 = _synthetic(list(REGISTRY), quality)
    result = trend.analyse(REGISTRY, data, level0, n_boot=100, seed=0)
    fits = result["fits"]

    size = fits["size"]["level0"]
    assert size["n"] == 5 and set(size["models"]) == {"qwen35_0_8b", "qwen35_2b", "qwen35_4b", "qwen35_9b", "qwen35_27b"}
    assert size["slope"]["ci95"][0] < 0.08 < size["slope"]["ci95"][1]
    nine = next(m for m in result["models"] if m["name_safe"] == "qwen35_9b")
    assert nine["size_params_b"] == 8.954 and nine["params_b"] == 9.7  # the axis is the language model
    date = fits["date"]["level0"]
    assert date["n"] == 14 and "gpt_oss_120b" not in date["models"]
    joint = fits["joint"]["level0"]
    # Series members only: not the reasoning model, not the FP8 context point,
    # and none of the fine-tune pairs' own models (scripts/ft_analysis.py's).
    trend_models = [n for n, e in REGISTRY.items() if trend_config.in_trend(e)]
    assert joint["n"] == len(trend_models) - 2 == 20
    assert not set(joint["models"]) - set(trend_models)
    assert "qwen3_235b" not in joint["models"] and "gpt_oss_120b" not in joint["models"]
    assert joint["coef"]["year"]["ci95"][0] < 0.05 < joint["coef"]["year"]["ci95"][1]
    assert {row["name_safe"] for row in fits["moe_vs_dense"]["level0"]} == {"qwen35_35b_a3b", "qwen35_122b_a10b"}
    # The chance normalisation of the same data: floors at chance, not Level-0.
    points = {t: nine["tasks"][t]["value"] for t in trend.AGGREGATE_TASKS}
    assert nine["aggregate"]["chance"]["value"] == pytest.approx(trend.aggregate(points, trend.CHANCE))


def test_the_date_trend_is_split_by_developer():
    """Seven of the fourteen date models are Qwen: the fit is also given for each
    half and with developers resampled. A trend planted for every developer
    alike must survive all three."""

    def quality(e):
        return 0.1 + 0.05 * (trend.decimal_year(e["release_date"]) - 2024)

    data, level0 = _synthetic(list(REGISTRY), quality)
    fits = trend.analyse(REGISTRY, data, level0, n_boot=200, seed=0)["fits"]
    date = fits["date"]["level0"]
    by_vendor = fits["date_by_vendor"]["level0"]
    assert by_vendor["qwen"]["n"] == 7 and by_vendor["other"]["n"] == 7
    assert sorted(by_vendor["qwen"]["models"] + by_vendor["other"]["models"]) == sorted(date["models"])
    for part in ("qwen", "other"):
        assert by_vendor[part]["slope"]["ci95"][0] < 0.05 < by_vendor[part]["slope"]["ci95"][1]
    low, high = date["slope_ci95_vendor_bootstrap"]
    assert low < 0.05 < high


def test_partial_results_still_produce_every_output(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    data, level0 = _synthetic(["qwen38_27b", "gpt_oss_120b"], lambda e: 0.3, n=300)
    del data["gpt_oss_120b"]["charge_sign"]  # one sub-benchmark incomplete
    result = trend.analyse(REGISTRY, data, level0, n_boot=50, seed=0)
    assert "skipped" in result["fits"]["date"]["level0"]
    assert "skipped" in result["fits"]["joint"]["level0"]
    partial = next(m for m in result["models"] if m["name_safe"] == "gpt_oss_120b")
    assert not partial["complete"] and partial["aggregate"] == {}

    trend.write_table(result, tmp_path)
    models_tex, fits_tex = trend.latex_tables(result)
    trend.plot_aggregate(result, tmp_path)
    trend.plot_per_task(result, "size", tmp_path)
    trend.plot_per_task(result, "date", tmp_path)
    saved = json.loads((tmp_path / "trend_results.json").read_text())
    assert [m["name_safe"] for m in saved["models"]] == ["qwen38_27b", "gpt_oss_120b"]
    assert "Qwen3.8-27B" in models_tex and "too few models" in fits_tex
    for stem in ("trend_aggregate", "trend_per_task_size", "trend_per_task_date"):
        assert (tmp_path / f"{stem}.pdf").exists() and (tmp_path / f"{stem}.png").exists()
