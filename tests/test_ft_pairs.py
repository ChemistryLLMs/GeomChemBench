"""The fine-tune pairs: registry entries, serving flags, chat templates, the
LoRA merge, the pipeline's handling of their tool runs, and the analysis maths.

What must not move while the trend and Qwen3.5 tool jobs run from the same
files: every existing model's registry fields, server arguments and shell
variables (pinned here and in test_trend.py), and the Qwen3.5 tool keys
(test_tool_harness.py).
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "Branches", ROOT / "cluster", ROOT / "scripts", ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import trend_config  # noqa: E402

REGISTRY = trend_config.load_registry()
PAIR_MODELS = {name for name, e in REGISTRY.items() if e["pair"]}
NEW_MODELS = PAIR_MODELS - {"mistral_small_24b"}

# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------


def test_the_agreed_pairs():
    pairs = {}
    for name in PAIR_MODELS:
        entry = REGISTRY[name]
        pairs.setdefault(entry["pair"], {}).setdefault(entry["role"], set()).add(name)
    assert pairs == {
        "ether0": {"ft": {"ether0"}, "base": {"mistral_small_24b"}},
        "chemdfm": {"ft": {"chemdfm_v2_14b", "chemdfm_r_14b"}, "base": {"qwen25_14b"}},
        "intern_s1": {"ft": {"intern_s1_mini"}, "base": {"qwen3_8b"}},
        "chemllm": {"ft": {"chemllm_7b"}, "base": {"internlm2_chat_7b"}},
        "llasmol": {"ft": {"llasmol_mistral_7b"}, "base": {"mistral_7b_v01", "mistral_7b_v03"}},
        "chemcraft": {"ft": {"chemcraft_7b"}, "base": {"qwen25_7b"}},
    }
    assert {REGISTRY[n]["hf_id"] for n in NEW_MODELS} == {
        "futurehouse/ether0", "OpenDFM/ChemDFM-v2.0-14B", "OpenDFM/ChemDFM-R-14B",
        "Qwen/Qwen2.5-14B-Instruct", "internlm/Intern-S1-mini", "Qwen/Qwen3-8B",
        "AI4Chem/ChemLLM-7B-Chat-1_5-DPO", "internlm/internlm2-chat-7b",
        "osunlp/LlaSMol-Mistral-7B", "mistralai/Mistral-7B-Instruct-v0.1",
        "mistralai/Mistral-7B-Instruct-v0.3", "OzymandisLi/ChemCraft-7B", "Qwen/Qwen2.5-7B-Instruct",
    }
    assert not any("NatureLM" in e["hf_id"] for e in REGISTRY.values())
    assert REGISTRY["mixtral_8x7b"]["pair"] is None  # dropped from the pairs, left as it was


def test_existing_models_keep_their_entries():
    """The pair tag is the only addition to an existing entry."""
    small = REGISTRY["mistral_small_24b"]
    assert small["series"] == ["date", "ft_pair"] and small["port"] == 18964
    assert (small["time"], small["partition"], small["chain"]) == ("03:00:00", "rocky,gpu-ef-quick", 5)
    assert trend_config.vllm_args(small) == [
        "--max-model-len", "8192", "--gpu-memory-utilization", "0.90", "--dtype", "bfloat16",
        "--generation-config", "vllm", "--tokenizer-mode", "hf"]
    for name, entry in REGISTRY.items():
        if name in PAIR_MODELS:
            continue
        for field in ("pair", "role", "max_tokens", "reasoning_parser", "reasoning_plugin", "lora",
                      "tool_port", "tool_parser", "tools_unsupported", "native_format"):
            assert entry[field] is None, (name, field)
        assert entry["tool_vllm_args"] == [] and entry["single_call"] and not entry["external_weights"]


def test_every_existing_shell_variable_is_as_before(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path))
    for name, entry in REGISTRY.items():
        if name in NEW_MODELS or not entry["run"]:
            continue
        env = dict(line.split("=", 1) for line in trend_config.shell_env(entry).splitlines()
                   if not line.startswith(("VLLM_ARGS=", "export ", "unset ")))
        # New variables are empty for them, so the job's commands are unchanged.
        assert env["MAX_TOKENS"] == "''" and env["REASONING_PARSER"] == "''", name
        assert env["SINGLE_CALL"] == "true" and env["EXTERNAL"] == "false"


def test_new_entries_are_consistent():
    tool_ports = [REGISTRY[n]["tool_port"] for n in PAIR_MODELS if REGISTRY[n]["tool_port"]]
    assert len(tool_ports) == len(set(tool_ports)) and all(19010 <= p < 19030 for p in tool_ports)
    for name in PAIR_MODELS:
        entry = REGISTRY[name]
        assert entry["run"] and not entry["gated"]
        if entry["role"] == "base" and entry["tool_port"]:
            assert entry["tool_parser"], name  # base models must have tools
        if entry["tool_port"] and not entry["tool_parser"]:
            assert entry["tools_unsupported"], name
    # Every base model has tool runs except Mistral-7B-v0.1 (no function calling),
    # whose pair takes v0.3 for them; v0.3 has no single-call run.
    assert REGISTRY["mistral_7b_v01"]["tool_port"] is None
    assert not REGISTRY["mistral_7b_v03"]["single_call"]
    assert {n for n in PAIR_MODELS if REGISTRY[n]["tools_unsupported"]} == {
        "ether0", "chemllm_7b", "llasmol_mistral_7b"}
    assert {REGISTRY[n]["tool_parser"] for n in PAIR_MODELS} - {None} <= trend_config.TOOL_PARSERS


def test_tool_runs_belong_only_to_fine_tune_comparison_pairs():
    assert all("ft_pair" in entry["series"]
               for entry in REGISTRY.values() if entry["tool_port"] is not None)
    assert not any(entry["tool_port"] is not None
                   for entry in REGISTRY.values()
                   if set(entry["series"]) & trend_config.TREND_SERIES
                   and "ft_pair" not in entry["series"])


def test_reasoning_models_get_their_budget_and_parser():
    ether0 = REGISTRY["ether0"]
    assert ether0["reasoning"] and ether0["max_tokens"] == 6144
    args = trend_config.vllm_args(ether0)
    assert args[-4:] == ["--reasoning-parser-plugin",
                         str(ROOT / "cluster/vllm_plugins/ether0_reasoning.py"),
                         "--reasoning-parser", "ether0"]
    # Its bf16 copy lives in the workspace, like every downloaded model
    # (cluster/convert_bf16.py); the float32 original stays in ~/models.
    assert not ether0["external_weights"] and ether0["model_dir"] == "ether0"
    # ChemDFM-R: no parser fits (<think> is not one token of its vocabulary);
    # the budget is still 6144 and keys its runs apart.
    r1 = REGISTRY["chemdfm_r_14b"]
    assert r1["reasoning"] and r1["max_tokens"] == 6144 and r1["reasoning_parser"] is None
    assert "--reasoning-parser" not in trend_config.vllm_args(r1)
    # Intern-S1-mini and Qwen3-8B: thinking off, as every hybrid model.
    for name in ("intern_s1_mini", "qwen3_8b"):
        assert REGISTRY[name]["chat_template_kwargs"] == {"enable_thinking": False}
        assert not REGISTRY[name]["reasoning"]


def test_the_ether0_plugin_names_its_think_tokens():
    text = (ROOT / "cluster/vllm_plugins/ether0_reasoning.py").read_text()
    assert '@ReasoningParserManager.register_module("ether0")' in text
    assert '"<|think_start|>"' in text and '"<|think_end|>"' in text


def test_tool_jobs_serve_with_their_own_flags():
    small = trend_config.tool_vllm_args(REGISTRY["mistral_small_24b"])
    assert small[small.index("--max-model-len") + 1] == "32768"
    assert small[-2:] == ["--tokenizer-mode", "mistral"]  # after the registry's hf: it wins
    assert ["--enable-auto-tool-choice", "--tool-call-parser", "mistral"] == small[-5:-2]
    internlm = trend_config.tool_vllm_args(REGISTRY["internlm2_chat_7b"])
    assert internlm[-4:] == ["--chat-template", "cluster/chat_templates/internlm2_tool.jinja",
                             "--tool-parser-plugin", "cluster/vllm_plugins/internlm2_tools.py"]
    assert ["--tool-call-parser", "internlm2_lenient"] == internlm[-6:-4]
    # The plugin is a file the job needs and keys the tool runs by its content.
    assert "cluster/vllm_plugins/internlm2_tools.py" in trend_config._named_files(internlm)
    assert "--trust-remote-code" in internlm
    intern_s1 = trend_config.tool_vllm_args(REGISTRY["intern_s1_mini"])
    assert intern_s1[-4:] == ["--tool-call-parser", "intern_s1_lenient",
                              "--tool-parser-plugin", "cluster/vllm_plugins/intern_s1_tools.py"]
    assert "cluster/vllm_plugins/intern_s1_tools.py" in trend_config._named_files(intern_s1)
    # No tool flags where the model has no tool format; its none condition runs.
    ether0 = trend_config.tool_vllm_args(REGISTRY["ether0"])
    assert "--enable-auto-tool-choice" not in ether0 and "--reasoning-parser" in ether0
    # The registry's own arguments, which key the tool job already run, keep hf;
    # the single-call job adds Mistral's mode after them.
    assert trend_config.vllm_args(REGISTRY["mistral_small_24b"])[-1] == "hf"
    single = trend_config.single_vllm_args(REGISTRY["mistral_small_24b"])
    assert single[-2:] == ["--tokenizer-mode", "mistral"]
    assert single[:-2] == trend_config.vllm_args(REGISTRY["mistral_small_24b"])
    # No other model has single-call arguments of its own.
    assert [name for name, entry in REGISTRY.items() if entry["single_vllm_args"]] == ["mistral_small_24b"]


def test_ether0_single_calls_run_on_two_replicas(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path))
    assert [name for name, entry in REGISTRY.items() if entry["data_parallel"] > 1] == ["ether0"]
    ether0 = REGISTRY["ether0"]
    # The single-call server: two replicas of one GPU each, 64 requests apiece.
    assert trend_config.single_vllm_args(ether0)[-2:] == ["--data-parallel-size", "2"]
    env = dict(line.split("=", 1) for line in trend_config.shell_env(ether0).splitlines()
               if "=" in line and not line.startswith(("VLLM_ARGS", "export", "unset")))
    assert (env["GPUS"], env["SINGLE_GPUS"], env["CONCURRENCY"]) == ("1", "2", "128")
    # The tool job, already run, keeps one GPU and its arguments (and so its key).
    assert "--data-parallel-size" not in trend_config.tool_vllm_args(ether0)
    assert ether0["gpus"] == ether0["tensor_parallel"] == 1
    # Every other model: one replica, as before.
    qwen = trend_config.shell_env(REGISTRY["qwen3_8b"])
    assert "SINGLE_GPUS=1" in qwen.splitlines() and "--data-parallel-size" not in qwen
    for bad in (0, 1.5):
        with pytest.raises(ValueError, match="data_parallel"):
            trend_config._check({**ether0, "data_parallel": bad})


LENIENT_PARSERS = {"internlm2_lenient": "internlm2_tools.py", "intern_s1_lenient": "intern_s1_tools.py"}


def _lenient_internlm2_parser(monkeypatch, name="internlm2_lenient"):
    """A cluster/vllm_plugins parser over stand-ins for the vLLM classes it imports."""
    import importlib.util
    import types

    registered = {}

    class Manager:
        @staticmethod
        def register_module(name):
            return lambda cls: registered.setdefault(name, cls)

    def record(**fields):
        return types.SimpleNamespace(**fields)

    class Internlm2ToolParser:
        def adjust_request(self, request):  # as vLLM's: special tokens kept where a tool is offered
            if request.tools and request.tool_choice != "none":
                request.skip_special_tokens = False
            return request

    names = {
        "vllm.entrypoints.generate.base.protocol": {
            "ExtractedToolCallInformation": record, "FunctionCall": record, "ToolCall": record},
        "vllm.tool_parsers.abstract_tool_parser": {"ToolParserManager": Manager},
        "vllm.tool_parsers.internlm2_tool_parser": {"Internlm2ToolParser": Internlm2ToolParser},
    }
    for dotted, members in names.items():
        parts = dotted.split(".")
        for depth in range(1, len(parts) + 1):
            monkeypatch.setitem(sys.modules, ".".join(parts[:depth]),
                                sys.modules.get(".".join(parts[:depth]), types.ModuleType(".".join(parts[:depth]))))
        for key, value in members.items():
            monkeypatch.setattr(sys.modules[dotted], key, value, raising=False)
    spec = importlib.util.spec_from_file_location(
        f"{name}_under_test", ROOT / "cluster/vllm_plugins" / LENIENT_PARSERS[name])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return registered[name]()


@pytest.mark.parametrize("name", sorted(LENIENT_PARSERS))
def test_the_lenient_internlm2_parser_reads_what_vllms_raised_on(monkeypatch, name):
    parser = _lenient_internlm2_parser(monkeypatch, name)
    call = '<|action_start|><|plugin|>{"name": "run_python", "parameters": {"code": "print(1)"}}<|action_end|>'
    # A well-formed call comes out as from vLLM's parser.
    one = parser.extract_tool_calls("Let me check." + call, None)
    assert one.tools_called and one.content == "Let me check."
    assert [(c.function.name, json.loads(c.function.arguments)) for c in one.tool_calls] == [
        ("run_python", {"code": "print(1)"})]
    assert parser.extract_tool_calls(call, None).content is None
    # Two calls in one turn, which made vLLM's unpacking raise: both are read.
    assert len(parser.extract_tool_calls(call + call, None).tool_calls) == 2
    # A call that does not parse, which made it raise: the whole turn is text.
    for broken in ('<|action_start|><|plugin|>{"name": "run_python", "parameters": {"code": "print("a")"}}',
                   "<|action_start|><|plugin|>run_python(code)<|action_end|>",
                   '<|action_start|><|plugin|>{"parameters": {}}<|action_end|>',
                   call + '<|action_start|><|plugin|>{"name": "run_python", "parameters": {"code": "x</s>'):
        turn = parser.extract_tool_calls("I will compute." + broken, None)
        assert not turn.tools_called and turn.tool_calls == [] and turn.content == "I will compute." + broken
    # No call at all: the text, as before.
    plain = parser.extract_tool_calls('{"answer": "Yes"}', None)
    assert not plain.tools_called and plain.content == '{"answer": "Yes"}'


def test_the_intern_s1_parser_keeps_its_tags_together(monkeypatch):
    import types

    parser = _lenient_internlm2_parser(monkeypatch, "intern_s1_lenient")

    def request(tools, tool_choice):
        return types.SimpleNamespace(tools=tools, tool_choice=tool_choice,
                                     skip_special_tokens=True, spaces_between_special_tokens=True)

    # Where the tool is offered, the special tokens come back, and with no space
    # between them: the slow detokenizer's " <|action_start|> <|plugin|> " had
    # hidden every call of the smoke tests (jobs 4468678 and 4472035).
    offered = parser.adjust_request(request([{"type": "function"}], "auto"))
    assert not offered.skip_special_tokens and not offered.spaces_between_special_tokens
    for unchanged in (request([{"type": "function"}], "none"), request(None, "auto")):
        unchanged = parser.adjust_request(unchanged)
        assert unchanged.skip_special_tokens and unchanged.spaces_between_special_tokens
    # Its own copy of the reading, so that the file the cache key hashes is all of it.
    text = (ROOT / "cluster/vllm_plugins/intern_s1_tools.py").read_text()
    assert "internlm2_tools" not in text.split('"""', 2)[2]


def test_internlm2_models_run_on_the_older_model_runner(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path))
    runner = {name for name, entry in REGISTRY.items() if entry["v1_model_runner"]}
    assert runner == {"internlm2_chat_7b", "chemllm_7b"}
    for name, entry in REGISTRY.items():
        if entry["run"]:
            assert trend_config.shell_env(entry).splitlines()[-1] == (
                "export VLLM_USE_V2_MODEL_RUNNER=0" if name in runner
                else "unset VLLM_USE_V2_MODEL_RUNNER"), name
    # The pipeline evaluates one model's variables after another's in one shell:
    # the next model clears what ChemLLM set.
    config = f"{sys.executable} {ROOT}/cluster/trend_config.py env"
    script = (f'eval "$({config} chemllm_7b)"; echo "${{VLLM_USE_V2_MODEL_RUNNER-unset}}"; '
              f'eval "$({config} qwen25_14b)"; echo "${{VLLM_USE_V2_MODEL_RUNNER-unset}}"')
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True,
                         env={**os.environ, "MODEL_ROOT": str(tmp_path)})
    assert out.stdout.splitlines() == ["0", "unset"]


def test_chemllm_config_comes_from_the_repository(monkeypatch, tmp_path):
    entry = REGISTRY["chemllm_7b"]
    assert "--hf-overrides" not in trend_config.vllm_args(entry)
    assert [n for n, e in REGISTRY.items() if e["config_files"]] == ["chemllm_7b"]
    directory = ROOT / entry["config_files"]
    config = json.loads((directory / "config.json").read_text())
    # Plain RoPE with ChemLLM's base, and nothing else changed from its own config.
    assert "rope_scaling" not in config
    assert config["rotary"] == {"rope_type": "default", "rope_theta": 1000000}
    assert config["architectures"] == ["InternLM2ForCausalLM"] and config["max_position_embeddings"] == 32768
    code = (directory / "configuration_internlm.py").read_text()
    assert 'rotary={"rope_type": "default", "rope_theta": 10000}' in code
    # Without the directory the model's job stops, as for a missing template.
    assert trend_config.missing_files(entry, tools=True) == []
    moved = {**entry, "config_files": "cluster/hf_configs/nowhere"}
    assert trend_config.missing_files(moved) == ["cluster/hf_configs/nowhere"]
    # The weights count as ready only with both files copied over the downloaded ones.
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path))
    target = tmp_path / "chemllm_7b"
    target.mkdir()
    (target / ".download_complete").touch()
    (target / "config.json").write_text("{}")
    assert not trend_config.weights_ready(entry)
    for path in directory.iterdir():
        (target / path.name).write_bytes(path.read_bytes())
    assert trend_config.weights_ready(entry)
    (target / "configuration_internlm.py").write_text("# the downloaded one")
    assert not trend_config.weights_ready(entry)
    # Every model without config_files goes by the marker alone, as before.
    assert trend_config.config_files_in_place(REGISTRY["qwen25_14b"])


def test_external_weights_are_checked_shard_by_shard(tmp_path, monkeypatch):
    entry = {**REGISTRY["ether0"], "model_dir": str(tmp_path / "ether0"), "external_weights": True}
    assert not trend_config.weights_ready(entry)
    (tmp_path / "ether0").mkdir()
    (tmp_path / "ether0/config.json").write_text("{}")
    (tmp_path / "ether0/model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001.safetensors", "b": "model-00002.safetensors"}}))
    (tmp_path / "ether0/model-00001.safetensors").write_bytes(b"")
    assert not trend_config.weights_ready(entry)
    (tmp_path / "ether0/model-00002.safetensors").write_bytes(b"")
    assert trend_config.weights_ready(entry)
    # Workspace models still go by the download marker alone.
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path))
    assert not trend_config.weights_ready(REGISTRY["qwen25_14b"])
    (tmp_path / "qwen25_14b").mkdir()
    (tmp_path / "qwen25_14b/.download_complete").touch()
    assert trend_config.weights_ready(REGISTRY["qwen25_14b"])


def test_the_load_wait_goes_by_the_files_on_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path))
    # Nothing on disk: the bf16 size from the parameters, never under 45 minutes.
    assert trend_config.load_wait_steps(REGISTRY["ether0"]) == 270
    assert trend_config.load_wait_steps(REGISTRY["qwen35_122b_a10b"]) == 450
    # A float32 checkpoint past 160 GB waits as long as the largest models.
    (tmp_path / "ether0").mkdir()
    with open(tmp_path / "ether0/model-00001-of-00001.safetensors", "wb") as handle:
        handle.truncate(170 * 10**9)  # sparse: the size is all that is read
    assert trend_config.disk_gb(REGISTRY["ether0"]) == pytest.approx(170)
    assert trend_config.load_wait_steps(REGISTRY["ether0"]) == 450


def test_a_float32_checkpoint_is_cast_as_vllm_casts_it(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    import convert_bf16

    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    weight, steps = torch.randn(4, 6), torch.arange(3)
    safetensors_torch.save_file({"model.norm.weight": weight}, src / "model-00001-of-00002.safetensors",
                                metadata={"format": "pt"})
    safetensors_torch.save_file({"model.steps": steps}, src / "model-00002-of-00002.safetensors",
                                metadata={"format": "pt"})
    (src / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 108},
        "weight_map": {"model.norm.weight": "model-00001-of-00002.safetensors",
                       "model.steps": "model-00002-of-00002.safetensors"}}))
    (src / "config.json").write_text(json.dumps({"torch_dtype": "float32"}))
    (src / "tokenizer_config.json").write_text("{}")
    info = convert_bf16.convert(src, out)
    cast = safetensors_torch.load_file(out / "model-00001-of-00002.safetensors")["model.norm.weight"]
    # vLLM's loader: param.data.copy_(loaded_weight) into a bfloat16 parameter.
    served = torch.empty(4, 6, dtype=torch.bfloat16).copy_(weight)
    assert cast.dtype == torch.bfloat16 and torch.equal(cast, served)
    kept = safetensors_torch.load_file(out / "model-00002-of-00002.safetensors")["model.steps"]
    assert kept.dtype == steps.dtype and torch.equal(kept, steps)
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert index["metadata"]["total_size"] == 4 * 6 * 2 + 3 * 8 == info["total_size"]
    assert json.loads((out / "config.json").read_text())["torch_dtype"] == "bfloat16"
    assert (out / "tokenizer_config.json").exists() and info["tensors_cast"] == 1
    assert (out / ".download_complete").exists()
    with pytest.raises(SystemExit):  # never over a finished copy
        convert_bf16.convert(src, out)


def test_registry_refuses_inconsistent_pair_fields(tmp_path):
    base = (ROOT / "cluster/trend_models.yaml").read_text()
    cases = {
        "    tool_port: 19012\n": ("    tool_port: 19099\n", "tool_port outside"),
        "    tool_port: 19015\n    tool_parser: hermes\n": ("    tool_port: 19015\n    tool_parser: grpc\n",
                                                           "tool_parser needs"),
        "    pair: chemllm\n    role: ft\n": ("    pair: chemllm\n    role: teacher\n", "role"),
    }
    for old, (new, message) in cases.items():
        assert old in base, old
        path = tmp_path / "bad.yaml"
        path.write_text(base.replace(old, new, 1))
        with pytest.raises(ValueError, match=message):
            trend_config.load_registry(path)


def test_conf_model_files_exist_for_every_pair_config():
    for name in PAIR_MODELS:
        entry = REGISTRY[name]
        configs = [name] + ([f"{name}_tools_{c}" for c in ("none", "bare", "rdkit")]
                            if entry["tool_port"] else [])
        for conf in configs:
            for branch in ("tautomers", "chirality", "charges"):
                text = (ROOT / f"Branches/{branch}/benchmark/conf/model/{conf}.yaml").read_text()
                assert f"name: {entry['served_name']}\n" in text and f"name_safe: {conf}\n" in text
                assert ("merge_system_into_user: true" in text) == entry["merge_system_into_user"]


# --------------------------------------------------------------------------
# Chat templates
# --------------------------------------------------------------------------

INTERNLM2_HF_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + "
    "message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def _jinja():
    jinja2 = pytest.importorskip("jinja2")
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value, indent=None: json.dumps(value, indent=indent)

    def raise_exception(message):
        raise ValueError(message)

    env.globals["raise_exception"] = raise_exception
    return env


def test_the_internlm2_tool_template_is_the_hf_one_without_tools():
    env = _jinja()
    mine = env.from_string((ROOT / "cluster/chat_templates/internlm2_tool.jinja").read_text())
    hf = env.from_string(INTERNLM2_HF_TEMPLATE)
    for messages in ([{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}],
                     [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"},
                      {"role": "user", "content": "Q2"}]):
        for gen in (True, False):
            kw = dict(messages=messages, bos_token="<s>", add_generation_prompt=gen)
            assert mine.render(**kw) == hf.render(**kw)
    tools = [{"type": "function", "function": {"name": "run_python", "parameters": {}}}]
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "x", "type": "function", "function": {"name": "run_python",
                                                     "arguments": '{"code": "print(1)"}'}}]}
    text = mine.render(messages=[{"role": "user", "content": "Q"}, call,
                                 {"role": "tool", "tool_call_id": "x", "content": "1"}],
                       tools=tools, bos_token="<s>", add_generation_prompt=True)
    assert "<|im_start|>system name=<|plugin|>\n[" in text
    assert '<|action_start|><|plugin|>\n{"name": "run_python", "parameters": {"code": "print(1)"}}<|action_end|>' in text
    assert "<|im_start|>environment name=<|plugin|>\n1<|im_end|>" in text


def test_the_llasmol_template_is_its_reference_prompt():
    env = _jinja()
    template = env.from_string((ROOT / "cluster/chat_templates/llasmol.jinja").read_text())
    text = template.render(messages=[{"role": "user", "content": "SYS\n\nQ"}],
                           bos_token="<s>", eos_token="</s>")
    assert text == "<s>[INST] SYS\n\nQ [/INST]"
    with pytest.raises(ValueError, match="user and assistant"):
        template.render(messages=[{"role": "system", "content": "S"}], bos_token="", eos_token="")


# --------------------------------------------------------------------------
# The LoRA merge
# --------------------------------------------------------------------------


def test_the_merge_refuses_what_it_cannot_merge(tmp_path):
    import merge_lora

    (tmp_path / "adapter_config.json").write_text(json.dumps(
        {"peft_type": "LORA", "r": 16, "lora_alpha": 16, "use_dora": True}))
    with pytest.raises(SystemExit):
        merge_lora.load_adapter(tmp_path)


def test_a_lora_merge_adds_scaled_b_times_a(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    import merge_lora

    base, adapter, out = tmp_path / "base", tmp_path / "adapter", tmp_path / "out"
    base.mkdir()
    adapter.mkdir()
    weight = torch.randn(4, 6, dtype=torch.bfloat16)
    safetensors_torch.save_file({"model.layers.0.self_attn.q_proj.weight": weight,
                                 "model.norm.weight": torch.ones(6)}, base / "model.safetensors")
    (base / "config.json").write_text("{}")
    a, b = torch.randn(2, 6), torch.randn(4, 2)
    torch.save({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": a,
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": b},
               adapter / "adapter_model.bin")
    (adapter / "adapter_config.json").write_text(json.dumps(
        {"peft_type": "LORA", "r": 2, "lora_alpha": 4, "bias": "none", "fan_in_fan_out": False}))
    info = merge_lora.merge(base, adapter, out, None)
    merged = safetensors_torch.load_file(out / "model.safetensors")
    expected = (weight.float() + 2.0 * (b @ a)).to(torch.bfloat16)
    assert torch.equal(merged["model.layers.0.self_attn.q_proj.weight"], expected)
    assert info["weights_merged"] == 1 and (out / ".download_complete").exists()
    assert (out / "config.json").exists()


# --------------------------------------------------------------------------
# The analysis
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ft():
    import ft_analysis

    return ft_analysis


def test_pairs_name_the_right_comparators(ft):
    pairs = ft.pairs_of(REGISTRY)
    assert pairs["llasmol"] == {"ft": ["llasmol_mistral_7b"], "base_single": "mistral_7b_v01",
                                "base_tools": "mistral_7b_v03"}
    assert pairs["ether0"]["base_single"] == pairs["ether0"]["base_tools"] == "mistral_small_24b"
    labels = [label for label, _, _ in ft.comparisons(pairs["llasmol"])]
    assert "BASE+rdkit - llasmol_mistral_7b" in labels and "BASE none - BASE single" not in labels
    assert "BASE none - BASE single" in [label for label, _, _ in ft.comparisons(pairs["chemdfm"])]


def _synthetic(ft, shift: float, seed: int = 0, n: int = 100) -> dict:
    rng = np.random.default_rng(seed)
    tasks = {}
    for task in ft.tr.AGGREGATE_TASKS:
        p = min(0.95, 0.5 + shift)
        tasks[task] = {"scores": {f"{task}.{i}": float(rng.random() < p) for i in range(n)}}
    return tasks


def test_aggregate_skill_and_its_ci(ft):
    floors = {task: 0.5 for task in ft.tr.AGGREGATE_TASKS}
    tasks = {t: {"scores": {f"{t}.{i}": float(i % 4 != 0) for i in range(100)}}
             for t in ft.tr.AGGREGATE_TASKS}
    result = ft.aggregate_ci(tasks, floors, 400, 0)
    assert math.isclose(result["value"], (0.75 - 0.5) / 0.5)
    lo, hi = result["ci95"]
    assert lo < result["value"] < hi and hi - lo < 0.3
    tasks.pop(ft.tr.AGGREGATE_TASKS[0])
    assert ft.aggregate_ci(tasks, floors, 10, 0) is None  # an incomplete aggregate is left out


def test_paired_differences_are_paired(ft):
    floors = {task: 0.0 for task in ft.tr.AGGREGATE_TASKS}
    a = _synthetic(ft, 0.0, seed=1)
    same = ft.paired_difference(a, a, floors, 300, 0)
    assert same["value"] == 0.0 and same["ci95"] == [0.0, 0.0]  # pairing removes all noise
    b = _synthetic(ft, 0.3, seed=2)
    diff = ft.paired_difference(a, b, floors, 300, 0)
    assert 0.15 < diff["value"] < 0.45 and diff["ci95"][0] > 0
    # Only questions both answered are compared.
    c = {t: {"scores": dict(list(v["scores"].items())[:50])} for t, v in b.items()}
    assert set(ft.paired_difference(a, c, floors, 50, 0)["n_questions"].values()) == {50}


def test_unsupported_tool_conditions_are_reported_not_scored(ft, monkeypatch):
    monkeypatch.setattr(ft, "unsupported_reason", lambda model: "no tool format")
    assert ft.load_model("chemllm_7b", "bare", 100, {}, REGISTRY, []) == {"unsupported": "no tool format"}


def test_the_analysis_runs_with_nothing_to_analyse(ft, tmp_path, monkeypatch):
    monkeypatch.setattr(ft.tr, "level0_floors", lambda limit: {t: 0.5 for t in ft.tr.TASKS})
    monkeypatch.setattr(ft.ta, "selected_samples", lambda branch, per_task: {})
    result = ft.analyse(["chemllm"], 100, 5000, 20, 0)
    record = result["pairs"]["chemllm"]
    assert record["models"]["chemllm_7b"]["conditions"]["bare"]["supported"] is False
    assert record["models"]["internlm2_chat_7b"]["conditions"]["rdkit"]["aggregate"] is None
    ft.write_csv(result, tmp_path / "ft.csv")
    assert "near-oracle" in result["notes"][0] and "\\begin{tabular}" in ft.latex(result)


# --------------------------------------------------------------------------
# The pipeline, against fake Slurm, workspace and Hub commands
# --------------------------------------------------------------------------


def test_the_pipeline_takes_the_pairs_after_the_trend_models(tmp_path):
    import test_trend

    box = test_trend._sandbox(tmp_path)
    trend_models = [n for n in trend_config.queue(REGISTRY) if trend_config.in_trend(REGISTRY[n])]
    qwen35 = [n for n in trend_models if n.startswith("qwen35_")]
    # Qwen2.5-14B already downloaded; every trend model and its tool runs done.
    (box.ws / "qwen25_14b").mkdir()
    (box.ws / "qwen25_14b/.download_complete").touch()
    out = test_trend._bash(box, "cluster/trend_pipeline.sh", "step", "--budget-gb", "1",
                           FAKE_DONE=" ".join(trend_models), FAKE_TOOLS_DONE=" ".join(qwen35))
    assert out.returncode == 0, out.stdout + out.stderr
    names = [line.split()[1] for line in box.jobs.read_text().splitlines()]
    # Its single-call run, and its tool runs through the generic script.
    assert "trend_qwen25_14b" in names and "tools_qwen25_14b" in names
    assert "cluster/vllm_tools.slurm qwen25_14b 100" in box.sbatch.read_text()
    # Mistral-7B-v0.3 has no single-call run: never submitted as one.
    assert not any(name == "trend_mistral_7b_v03" for name in names)
    # LlaSMol, first of the pairs in the queue, is a LoRA model: base and adapter
    # fetched, then merged -- which needs torch, absent here. The merge fails
    # cleanly: no marker, nothing half-made left, the model stopped by its
    # .failed file rather than retried every pass ...
    assert "llasmol_mistral_7b: download or LoRA merge failed" in out.stdout
    assert not (box.ws / "llasmol_mistral_7b").exists()
    assert not (box.ws / "llasmol_mistral_7b.base").exists()
    assert (box.root / "logs/trend_llasmol_mistral_7b.failed").exists()
    # ... and the downloads after it go on (with room for them).
    out = test_trend._bash(box, "cluster/trend_pipeline.sh", "step", "--budget-gb", "100",
                           FAKE_DONE=" ".join(trend_models), FAKE_TOOLS_DONE=" ".join(qwen35))
    assert out.returncode == 0, out.stdout + out.stderr
    assert not any("llasmol_mistral_7b: downloading" in line for line in out.stdout.splitlines())
    assert any("downloading" in line for line in out.stdout.splitlines()), out.stdout


def test_external_weights_are_never_downloaded(tmp_path):
    import test_trend

    box = test_trend._sandbox(tmp_path)
    # No model has external weights at present: make ether0 one, as it was.
    registry = box.root / "cluster/trend_models.yaml"
    registry.write_text(registry.read_text().replace(
        "    tool_port: 19011\n",
        "    model_dir: ~/models/ether0\n    external_weights: true\n    tool_port: 19011\n", 1))
    out = test_trend._bash(box, "cluster/download_trend_models.sh", "ether0", MODEL_ROOT=str(box.ws))
    assert out.returncode == 1 and "no external weights" in out.stdout
    assert not (tmp_path / "home/models").exists() and not (box.ws / "ether0").exists()
