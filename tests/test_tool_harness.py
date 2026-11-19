"""Tests for scripts/tool_harness.py and the key pairing in scripts/tool_analysis.py.

The loop runs against a fake chat endpoint and a fake executor; the jail
command is checked as a list of arguments; the integration tests build a bare
Python tree from a local uv-managed CPython 3.12 (plus a stub `rdkit` package
for the import-time reporting) and run real jailed calls. They skip cleanly
where bwrap, user namespaces or such a Python are missing.
"""

import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "Branches", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import tool_harness as th  # noqa: E402

TOOLS = [th.tool_spec()]

# --------------------------------------------------------------------------
# A fake OpenAI-compatible endpoint
# --------------------------------------------------------------------------


def tool_call(code=None, *, name="run_python", arguments=None, call_id="call_0"):
    if arguments is None:
        arguments = json.dumps({"code": code})
    return SimpleNamespace(id=call_id, type="function",
                           function=SimpleNamespace(name=name, arguments=arguments))


def response(content=None, tool_calls=None, prompt_tokens=100, completion_tokens=10,
             finish="stop"):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class FakeChat:
    """Plays back scripted responses and keeps a copy of every request."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    def __call__(self, **kwargs):
        kwargs = dict(kwargs, messages=[dict(m) for m in kwargs["messages"]])
        self.requests.append(kwargs)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item(kwargs) if callable(item) else item


def run_result(exit_status=0, rdkit_chem=True, timed_out=False, stdout="42\n", stderr=""):
    return th.ToolRun(stdout=stdout, stderr=stderr, exit_status=exit_status, timed_out=timed_out,
                      seconds=0.1, loaded=["rdkit"] if rdkit_chem else [], rdkit_chem=rdkit_chem)


class FakeExecutor:
    def __init__(self, run=None):
        self.codes = []
        self.run = run or run_result()

    def __call__(self, code):
        self.codes.append(code)
        return self.run


def session(chat, executor=None, **kwargs):
    defaults = dict(model="m", messages=[{"role": "user", "content": "q"}], max_tokens=512,
                    tools=TOOLS, chat_template_kwargs={"enable_thinking": False})
    defaults.update(kwargs)
    return th.ToolSession(chat, executor or FakeExecutor(), lambda text: len(text), **defaults)


RDKIT_CODE = "from rdkit import Chem\nprint(Chem.MolFromSmiles('CCO').GetNumAtoms())"

# --------------------------------------------------------------------------
# The tool loop
# --------------------------------------------------------------------------


def test_tool_call_then_final_json():
    chat = FakeChat([
        response(tool_calls=[tool_call(RDKIT_CODE)], finish="tool_calls"),
        response(content=' {"answer": "B"} '),
    ])
    executor = FakeExecutor()
    s = session(chat, executor)
    assert s.run() == '{"answer": "B"}'
    assert executor.codes == [RDKIT_CODE]

    first, second = chat.requests
    # Tool turns carry the tool, no JSON response format (it would forbid the
    # call), the thinking switch, and a budget for a real program.
    assert first["tool_choice"] == "auto" and "response_format" not in first
    assert first["tools"] == TOOLS
    assert first["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert first["max_tokens"] == th.TOOL_TURN_TOKENS and first["temperature"] == 0.0
    # The result goes back as a tool message answering the call's id.
    assistant, tool = second["messages"][-2:]
    assert assistant["tool_calls"][0]["id"] == "call_0"
    assert tool["role"] == "tool" and tool["tool_call_id"] == "call_0"
    assert tool["content"].startswith("exit status: 0\nstdout:\n42")

    stats = s.stats()
    assert stats["n_calls"] == 1 and stats["n_rdkit_applied"] == 1 and stats["rdkit_used"]
    assert stats["turns"] == 2 and stats["cap_hit"] is None and not stats["final_request"]
    assert stats["prompt_tokens"] == 200 and stats["completion_tokens"] == 20


def test_tool_turns_get_their_own_budget_and_the_answer_keeps_the_task_budget():
    chat = FakeChat([response(tool_calls=[tool_call("print(1)")], finish="tool_calls"),
                     response(content='{"smiles": ["CCO"]}')])
    s = session(chat, max_tokens=4096, max_calls=1)  # enumeration: 4096
    s.run()
    assert chat.requests[0]["max_tokens"] == 4096  # never below the task's own budget
    assert chat.requests[1]["max_tokens"] == 4096 and s.final_request
    chat = FakeChat([response(tool_calls=[tool_call("print(1)")], finish="tool_calls"),
                     response(content='{"answer": "A"}')])
    s = session(chat, max_tokens=512, max_calls=1)
    s.run()
    assert [r["max_tokens"] for r in chat.requests] == [th.TOOL_TURN_TOKENS, 512]


def test_tool_description_is_silent_about_rdkit():
    text = json.dumps(th.tool_spec()) + th.PROMPT_SUFFIX + th.FINAL_ANSWER_REQUEST
    assert "rdkit" not in text.lower()
    assert "60 seconds" in th.tool_spec(60.0)["function"]["description"]


def test_call_cap_asks_once_for_the_final_answer():
    chat = FakeChat([response(tool_calls=[tool_call("print(1)")], finish="tool_calls"),
                     response(tool_calls=[tool_call("print(2)")], finish="tool_calls"),
                     response(tool_calls=[tool_call("print(3)")], finish="tool_calls"),
                     response(content='{"answer": "A"}')])
    executor = FakeExecutor()
    s = session(chat, executor, max_calls=3)
    assert s.run() == '{"answer": "A"}'
    assert len(executor.codes) == 3
    final = chat.requests[-1]
    assert len(chat.requests) == 4
    assert final["messages"][-1] == {"role": "user", "content": th.FINAL_ANSWER_REQUEST}
    assert final["tool_choice"] == "none"
    assert final["response_format"] == {"type": "json_object"}
    assert final["max_tokens"] == 512
    assert s.cap_hit == "calls" and s.final_request


def test_calls_past_the_cap_in_one_turn_are_not_run():
    calls = [tool_call(f"print({i})", call_id=f"c{i}") for i in range(3)]
    chat = FakeChat([response(tool_calls=calls, finish="tool_calls"),
                     response(content='{"answer": "A"}')])
    executor = FakeExecutor()
    s = session(chat, executor, max_calls=2)
    s.run()
    assert executor.codes == ["print(0)", "print(1)"]
    tool_messages = [m for m in chat.requests[-1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c0", "c1", "c2"]
    assert tool_messages[-1]["content"] == th.SKIPPED_CALL
    assert s.skipped_calls == 1 and s.cap_hit == "calls"


def test_parallel_results_are_cut_to_fit_and_the_answer_keeps_its_budget():
    # Five calls in one turn, each printing more than the conversation has room
    # for: the results are cut so that together they fit, and the final answer
    # still gets the task's whole budget.
    big = run_result(stdout="x" * 3900, rdkit_chem=False)
    calls = [tool_call(f"print({i})", call_id=f"c{i}") for i in range(5)]
    chat = FakeChat([response(tool_calls=calls, prompt_tokens=6000, finish="tool_calls"),
                     response(content='{"answer": "A"}')])
    s = session(chat, FakeExecutor(big), max_context=12000, max_calls=8)
    assert s.run() == '{"answer": "A"}'
    final = chat.requests[-1]
    assert final["max_tokens"] == 512 and s.cap_hit == "context"
    results = [m["content"] for m in final["messages"] if m["role"] == "tool"]
    assert all(r.endswith(th.CUT_NOTE) for r in results)
    # What the fake tokenizer counts (a character a token) fits beside the answer.
    assert sum(len(r) + th.MESSAGE_OVERHEAD for r in results) <= 12000 - 6010 - 512
    assert s.stats()["n_results_cut"] == 5


@pytest.mark.parametrize("call, problem", [
    (tool_call(arguments="{'code': print(1)"), "not valid JSON"),
    (tool_call(arguments=json.dumps({"source": "print(1)"})), 'one argument, "code"'),
    (tool_call("print(1)", name="python"), "unknown tool 'python'"),
    (tool_call("   "), "the code is empty"),
])
def test_malformed_calls_are_answered_with_an_error(call, problem):
    chat = FakeChat([response(tool_calls=[call], finish="tool_calls"),
                     response(content='{"answer": "A"}')])
    executor = FakeExecutor()
    s = session(chat, executor)
    assert s.run() == '{"answer": "A"}'
    assert executor.codes == []
    tool = chat.requests[-1]["messages"][-1]
    assert tool["role"] == "tool" and tool["content"].startswith("Error: ")
    assert problem in tool["content"]
    stats = s.stats()
    assert stats["n_calls"] == 1 and stats["n_malformed"] == 1 and stats["n_failed"] == 1
    # vLLM decodes echoed arguments into a mapping for the chat template, so
    # whatever the model wrote goes back as a JSON object.
    echoed = chat.requests[-1]["messages"][-2]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(json.loads(echoed), dict)


def test_context_cap_ends_a_looping_model():
    chat = FakeChat([response(tool_calls=[tool_call("print(1)")], prompt_tokens=7000,
                              finish="tool_calls"),
                     response(content='{"answer": "C"}')])
    s = session(chat, max_context=8192)
    assert s.run() == '{"answer": "C"}'
    assert s.cap_hit == "context" and len(chat.requests) == 2
    final = chat.requests[-1]
    assert final["tool_choice"] == "none" and final["max_tokens"] == 512


def test_a_turn_cut_at_the_limit_and_its_syntax_error_are_counted():
    cut = "from rdkit import Chem\nprint(Chem.MolFromSmiles('CCO'"
    failed = run_result(exit_status=1, rdkit_chem=False, stderr="SyntaxError: '(' was never closed")
    chat = FakeChat([response(tool_calls=[tool_call(cut)], finish="length"),
                     response(content='{"answer": "A"}')])
    s = session(chat, FakeExecutor(failed))
    s.run()
    stats = s.stats()
    assert stats["n_length_turns"] == 1
    assert stats["n_syntax_errors"] == 1 and stats["n_truncated_syntax_errors"] == 1
    assert not stats["rdkit_used"]


def test_a_correction_on_a_full_conversation_is_still_sent():
    # The conversation leaves no room for the correction's budget: old tool
    # results are cut, and the request goes out rather than an empty answer.
    chat = FakeChat([response(tool_calls=[tool_call("print(1)")], prompt_tokens=100,
                              finish="tool_calls"),
                     response(content="no json here", prompt_tokens=7700, completion_tokens=50),
                     response(content='{"answer": "A"}')])
    s = session(chat, FakeExecutor(run_result(stdout="y" * 3000)), max_context=8192)
    s.run()
    s._append({"role": "user", "content": "[Note: ...]"})
    assert s.answer_only(512) == '{"answer": "A"}'
    assert s.compacted and len(chat.requests) == 3 and chat.requests[-1]["max_tokens"] >= 1


def test_none_condition_offers_no_tool_and_handles_answers_alike():
    chat = FakeChat([response(content="the answer is A"), response(content='{"answer": "A"}')])
    s = session(chat, tools=None)
    assert s.run() == "the answer is A"
    first = chat.requests[0]
    assert "tools" not in first and "tool_choice" not in first
    assert "response_format" not in first and first["max_tokens"] == th.TOOL_TURN_TOKENS
    s._append({"role": "user", "content": "[Note: could not be parsed]"})
    assert s.answer_only(512) == '{"answer": "A"}'
    correction = chat.requests[-1]
    assert "tools" not in correction and correction["response_format"] == {"type": "json_object"}


def test_a_model_without_json_mode_is_never_asked_for_it():
    # Intern-S1-mini: the server failed every json_object request (job
    # 4468678), so its corrections never reached the model.
    chat = FakeChat([response(content="the answer is A"), response(content='{"answer": "A"}')])
    s = session(chat, tools=None, json_mode=False)
    s.run()
    s._append({"role": "user", "content": "[Note: could not be parsed]"})
    s.answer_only(512)
    assert not any("response_format" in request for request in chat.requests)
    # Its own key, as its single-call run's; every other model's is unchanged.
    assert key("none", json_mode=False) != key("none") and "json_mode" not in key("none")
    assert th.model_defaults("intern_s1_mini")["json_mode"] is False
    assert th.model_defaults("qwen3_8b")["json_mode"] is True
    assert th.model_defaults("qwen35_9b")["json_mode"] is True


def test_tool_markup_left_in_text_is_flagged():
    chat = FakeChat([response(content='<tool_call>\n<function=run_python>\n<parameter=code>\n'
                                      'print(1)\n</parameter>\n</function>\n</tool_call>')])
    s = session(chat)
    s.run()
    assert s.unparsed_tool_call


def test_empty_choices_raise_for_the_retry_loop():
    from benchmark_client import EmptyResponseError

    s = session(FakeChat([SimpleNamespace(choices=[], usage=None)]))
    with pytest.raises(EmptyResponseError):
        s.run()


# --------------------------------------------------------------------------
# The client the runner sees
# --------------------------------------------------------------------------


def make_client(tmp_path, chat, executor=None, condition="rdkit", **runner_kwargs):
    config = th.HarnessConfig(condition=condition, server="http://127.0.0.1:19003/v1",
                              python_env="/nonexistent",
                              env_label="python3.12.13+rdkit2026.03.5", limits="x",
                              usage_log=str(tmp_path / "usage.jsonl"))
    sandbox = None if condition == "none" else SimpleNamespace(run=executor or FakeExecutor())
    return th.ToolClient("local", config.key(), {"task_a": "SYSTEM A"}, "DEFAULT",
                         {"task_a": '{"answer": "A"}'}, config=config, chat=chat,
                         sandbox=sandbox, count_tokens=len, **runner_kwargs)


def usage_rows(tmp_path):
    return [json.loads(line) for line in (tmp_path / "usage.jsonl").read_text().splitlines()]


def test_client_sends_the_runs_prompts_and_logs_usage(tmp_path):
    chat = FakeChat([response(tool_calls=[tool_call("import numpy, __main__\n" + RDKIT_CODE)],
                              finish="tool_calls"),
                     response(content='{"answer": "A"}')])
    client = make_client(tmp_path, chat)
    answer = client.call_with_retry("qwen35_9b", "QUESTION", max_tokens=4096, json_mode=True,
                                    task="task_a")
    assert answer == '{"answer": "A"}'
    first = chat.requests[0]
    assert first["model"] == "qwen35_9b" and first["max_tokens"] == 4096
    assert first["messages"] == [
        {"role": "system", "content": "SYSTEM A"},
        {"role": "user", "content": "QUESTION" + th.PROMPT_SUFFIX},
    ]
    (row,) = usage_rows(tmp_path)
    assert row["kind"] == "session" and row["task"] == "task_a" and row["failed"] is None
    assert row["prompt_sha1"] == __import__("hashlib").sha1(b"QUESTION").hexdigest()
    assert row["harness"] == client.key and row["n_calls"] == 1 and row["rdkit_used"]
    assert row["other_imports"] == {"numpy": 1}  # __main__ is not a package
    assert row["calls"][0]["rdkit_import"] and row["calls"][0]["rdkit_applied"]


@pytest.mark.parametrize("runner_kwargs", [{}, {"merge_system_into_user": False, "max_context": None},
                                           {"max_context": 8192, "something_new": 1}])
def test_client_accepts_the_runners_options_either_way(tmp_path, runner_kwargs):
    client = make_client(tmp_path, FakeChat([response(content="{}")]), **runner_kwargs)
    # max_context is ignored: set, it would make the runner record per-row budgets.
    assert client.max_context is None


def test_none_client_needs_no_sandbox(tmp_path):
    chat = FakeChat([response(content='{"answer": "A"}')])
    client = make_client(tmp_path, chat, condition="none")
    assert client.sandbox is None and client.tools is None
    assert client.call_with_retry("m", "QUESTION", task="task_a") == '{"answer": "A"}'
    assert "tools" not in chat.requests[0]
    assert chat.requests[0]["messages"][-1]["content"].endswith(th.PROMPT_SUFFIX)


def test_correction_continues_the_same_conversation(tmp_path):
    chat = FakeChat([response(tool_calls=[tool_call("print(1)")], finish="tool_calls"),
                     response(content="the answer is A, I think"),
                     response(content='{"answer": "A"}')])
    client = make_client(tmp_path, chat)
    first = client.call_with_retry("m", "QUESTION", task="task_a")
    fixed = client.correction_request("m", "QUESTION", first, "task_a", max_tokens=2048)
    assert fixed == '{"answer": "A"}'
    request = chat.requests[-1]
    roles = [m["role"] for m in request["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]
    note = request["messages"][-1]["content"]
    assert note.startswith("[Note: your previous response could not be parsed: ")
    assert note.endswith('Respond ONLY with valid JSON in exactly this format: {"answer": "A"}')
    assert request["tool_choice"] == "none" and request["max_tokens"] == 2048
    assert [r["kind"] for r in usage_rows(tmp_path)] == ["session", "correction"]


def test_failed_session_is_retried_and_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(th.time, "sleep", lambda _s: None)
    chat = FakeChat([ConnectionError("down"), ConnectionError("down"), ConnectionError("down")])
    client = make_client(tmp_path, chat)
    assert client.call_with_retry("m", "QUESTION", task="task_a") is None
    rows = usage_rows(tmp_path)
    assert len(rows) == 3 and all(r["failed"].startswith("ConnectionError") for r in rows)
    assert th.read_usage(tmp_path / "usage.jsonl") == {}


def test_sandbox_failure_is_not_shown_to_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr(th.time, "sleep", lambda _s: None)

    def broken(_code):
        raise th.SandboxError("bwrap: setting up uid map: Permission denied")

    chat = FakeChat([response(tool_calls=[tool_call("print(1)")], finish="tool_calls")])
    client = make_client(tmp_path, chat, executor=broken)
    assert client.call_with_retry("m", "QUESTION", task="task_a") is None
    assert all(m["role"] != "tool" for r in chat.requests for m in r["messages"])


def key(condition="rdkit", **kw):
    return th.HarnessConfig(condition=condition, server="http://127.0.0.1:19003/v1", **kw).key()


def test_cache_key_names_condition_parser_and_settings():
    rdkit, bare, none = key("rdkit"), key("bare"), key("none")
    assert rdkit.startswith("tool-harness://rdkit?") and none.startswith("tool-harness://none?")
    assert len({rdkit, bare, none, "http://127.0.0.1:19003/v1"}) == 4
    assert f"protocol={th.PROTOCOL_HASH}" in rdkit and "parser=qwen3_coder" in rdkit
    assert key(tool_parser="hermes") != rdkit
    assert key(max_calls=4) != rdkit and key(chat_template_kwargs={}) != rdkit
    assert key(limits="mem1") != rdkit and key(allow_missing=[]) == rdkit
    # 60 and 60.0 are one setting; the environment's location is none.
    assert key(call_timeout=60) == key(call_timeout=60.0) == rdkit
    assert key(python_env="/elsewhere") == rdkit


def test_ports_are_fixed_and_outside_the_trend_range():
    assert len(set(th.PORTS.values())) == len(th.PORTS) == 7
    assert all(19000 <= port < 19200 for port in th.PORTS.values())


# --------------------------------------------------------------------------
# Usage counting
# --------------------------------------------------------------------------


@pytest.mark.parametrize("code, imported", [
    ("from rdkit import Chem", True),
    ("import rdkit.Chem.AllChem as AllChem", True),
    ("import os, rdkit", True),
    ("m = __import__('rdkit')", True),
    ("import importlib\nimportlib.import_module('rdkit.Chem')", True),
    ("from rdkit import Chem\nmol = Chem.MolFromSmiles('C'", True),  # does not parse
    ("# rdkit is not here, so count by hand\nprint(1)", False),
    ("import json\nprint(json.dumps(1))", False),
])
def test_rdkit_import_detection(code, imported):
    info = th.analyse_code(code)
    assert info["rdkit_import"] is imported
    assert info["rdkit_mention"] is True or "rdkit" not in code.lower()


@pytest.mark.parametrize("code, applied", [
    ("from rdkit import Chem\nprint(Chem.MolFromSmiles('CCO').GetNumAtoms())", True),
    ("from rdkit.Chem import AllChem\nfrom rdkit import Chem\nm = Chem.AddHs(x)\n"
     "AllChem.ComputeGasteigerCharges(m)", True),
    ("from rdkit.Chem.MolStandardize import rdMolStandardize as S\nS.TautomerEnumerator()", True),
    ("import rdkit.Chem\nrdkit.Chem.MolFromSmiles('C')", True),
    ("from rdkit.Chem import MolFromSmiles\nMolFromSmiles('C')", True),
    ("from rdkit import Chem\nmols = list(map(Chem.MolFromSmiles, ['C']))", True),
    ("import importlib\nC = importlib.import_module('rdkit.Chem')\nC.MolFromSmiles('C')", True),
    ("from rdkit import Chem\nAC = Chem.AllChem\nAC.EmbedMolecule(m)", True),
    ("from rdkit.Chem import *\nm = MolFromSmiles('C')", True),
    # Availability checks, logging switches, versions: not applied.
    ("try:\n    from rdkit import Chem\n    print('ok')\nexcept ImportError:\n    pass", False),
    ("import rdkit\nprint(rdkit.__version__)", False),
    ("from rdkit import RDLogger\nRDLogger.DisableLog('rdApp.*')", False),
    ("from rdkit import rdBase\nprint(rdBase.rdkitVersion)", False),
    ("from rdkit.Chem import *\ndef f():\n    pass\nf()\nprint(len('x'))", False),
    ("import numpy as np\nnp.array([1])", False),
])
def test_rdkit_application_detection(code, applied):
    assert th.calls_rdkit(ast.parse(code)) is applied


def test_other_imports_and_pip_attempts():
    info = th.analyse_code("import numpy as np\nimport sys, re, __main__\nfrom openbabel import pybel\n"
                           "import subprocess\n"
                           "subprocess.run([sys.executable, '-m', 'pip', 'install', 'rdkit'])")
    assert info["imports"] == ["numpy", "openbabel"]  # rdkit apart; stdlib and __main__ not counted
    assert info["pip"]
    assert th.analyse_code("import os\nos.system('pip3 install rdkit-pypi')")["pip"]
    assert not th.analyse_code("print('pipeline installed')")["pip"]


@pytest.mark.parametrize("code, run, loaded, applied", [
    (RDKIT_CODE, run_result(), True, True),
    ("from rdkit import Chem\nprint('ok')", run_result(), True, False),   # availability check
    (RDKIT_CODE, run_result(exit_status=1), False, False),                # loaded, then failed
    (RDKIT_CODE, run_result(rdkit_chem=False), False, False),             # never imported here
    (RDKIT_CODE, run_result(exit_status=None, timed_out=True), False, False),
])
def test_rdkit_success_levels(code, run, loaded, applied):
    record = th.call_record(code, run)
    assert record["rdkit_loaded"] is loaded
    assert record["rdkit_applied"] is applied
    assert record["failed"] is not (run.exit_status == 0 and not run.timed_out)


def test_rdkit_used_needs_one_applied_call():
    check = th.call_record("from rdkit import Chem\nprint('ok')", run_result())
    failed = th.call_record(RDKIT_CODE, run_result(rdkit_chem=False, exit_status=1))
    good = th.call_record(RDKIT_CODE, run_result())
    summary = th.summarize_calls([check, failed])
    assert not summary["rdkit_used"] and summary["rdkit_loaded_any"]
    summary = th.summarize_calls([check, failed, good])
    assert summary["rdkit_used"]
    assert (summary["n_calls"], summary["n_rdkit_calls"], summary["n_rdkit_loaded"],
            summary["n_rdkit_applied"], summary["n_failed"]) == (3, 3, 2, 1, 1)


def test_tool_result_shows_head_of_stdout_and_tail_of_stderr():
    run = th.ToolRun(stdout="out", stderr="Traceback ... ValueError", exit_status=1,
                     timed_out=False, seconds=0.1, loaded=[], stdout_dropped=5,
                     stderr_dropped=7)
    text = th.format_result(run)
    assert text.startswith("exit status: 1\nstdout:\nout\n[... 5 more bytes not shown]")
    assert "[... 7 earlier bytes not shown]\nTraceback ... ValueError" in text
    timed = th.ToolRun("", "", None, True, 60.0, None)
    assert th.format_result(timed, 60).startswith("exit status: killed after 60 s")


def test_read_usage_folds_corrections_and_filters_by_key(tmp_path):
    path = tmp_path / "u.jsonl"
    rows = [
        {"kind": "session", "task": "t", "prompt_sha1": "a", "harness": "k1", "failed": None,
         "n_calls": 5, "completion_tokens": 1, "n_length_turns": 0},
        {"kind": "session", "task": "t", "prompt_sha1": "a", "harness": "k2", "failed": "Timeout",
         "n_calls": 9},
        {"kind": "session", "task": "t", "prompt_sha1": "a", "harness": "k2", "failed": None,
         "n_calls": 2, "completion_tokens": 10, "n_length_turns": 0},
        {"kind": "correction", "task": "t", "prompt_sha1": "a", "harness": "k2", "failed": None,
         "turns": 1, "completion_tokens": 5, "length": True},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    merged = th.read_usage(path, "k2")[("t", "a")]
    assert (merged["n_calls"], merged["completion_tokens"], merged["n_length_turns"]) == (2, 15, 1)
    assert th.read_usage(path, "k1")[("t", "a")]["n_calls"] == 5
    assert th.usage_keys(path) == ["k1", "k2"]


# --------------------------------------------------------------------------
# Pairing results with usage (tool_analysis)
# --------------------------------------------------------------------------


@pytest.fixture
def analysis(monkeypatch):
    import tool_analysis as ta

    def fake_fingerprint(branch, name, base_url, max_tokens=None):
        return lambda sample: f"{base_url}:{sample['sample_id']}"

    monkeypatch.setattr(ta, "runner_fingerprint", fake_fingerprint)
    return ta


def write_usage(path, keys):
    path.write_text("".join(json.dumps({"harness": k, "kind": "session"}) + "\n" for k in keys))


def test_rows_are_paired_with_the_key_they_were_answered_under(analysis, tmp_path):
    selected = {f"s{i}": {"sample_id": f"s{i}"} for i in range(4)}
    rows = [{"sample_id": f"s{i}", "inference_fingerprint": f"{'new' if i < 3 else 'old'}:s{i}"}
            for i in range(4)]
    usage = tmp_path / "usage.jsonl"
    write_usage(usage, ["old", "new"])
    notes = []
    key, kept = analysis.pick_key(rows, "cache", "charges", "m", usage, selected, notes)
    assert key == "new" and [r["sample_id"] for r in kept] == ["s0", "s1", "s2"]
    assert "1 cache rows of other settings left out" in notes[0]


def test_no_join_when_the_key_cannot_be_established(analysis, tmp_path, monkeypatch):
    def unavailable(branch, name, base_url, max_tokens=None):
        raise ImportError("runner not importable")

    monkeypatch.setattr(analysis, "runner_fingerprint", unavailable)
    selected = {"s0": {"sample_id": "s0"}}
    rows = [{"sample_id": "s0", "inference_fingerprint": "x"}]
    usage = tmp_path / "usage.jsonl"
    write_usage(usage, ["k1", "k2"])
    notes = []
    key, kept = analysis.pick_key(rows, "result", "charges", "m", usage, selected, notes)
    assert key is None and kept == rows and "left out" in notes[0]
    key, kept = analysis.pick_key(rows, "cache", "charges", "m", usage, selected, [])
    assert key is None and kept == []  # cache rows of unknown settings are not scored


def test_runner_fingerprint_depends_on_the_key():
    pytest.importorskip("hydra")
    sample = {"sample_id": "x", "task": "charge_sign", "input": "Q"}
    try:
        first = th.runner_fingerprint("charges", "qwen35_9b_tools_rdkit", "tool-harness://a")
    except Exception as error:  # the runner is shared with another work stream
        pytest.skip(f"runner not importable here: {error}")
    again = th.runner_fingerprint("charges", "qwen35_9b_tools_rdkit", "tool-harness://a")
    other = th.runner_fingerprint("charges", "qwen35_9b_tools_rdkit", "tool-harness://b")
    assert first(sample) == again(sample) != other(sample)


# --------------------------------------------------------------------------
# The jail command
# --------------------------------------------------------------------------

LIBS = ["/lib64/ld-linux-x86-64.so.2", "/usr/lib64/libc.so.6", "/usr/lib64/libstdc++.so.6"]
ALL = frozenset({"--size", "--disable-userns"})


def binds(cmd):
    """(flag, source, destination) of every bind in a bwrap command."""
    return [(cmd[i], cmd[i + 1], cmd[i + 2]) for i, arg in enumerate(cmd)
            if arg in ("--bind", "--ro-bind", "--bind-try", "--ro-bind-try", "--dev-bind")]


def test_jail_binds_only_the_environment_and_its_libraries():
    cmd = th.jail_command("/home/u/tool_envs/bare", LIBS, bwrap="/usr/bin/bwrap",
                          ld_cache="/nonexistent", features=ALL)
    assert cmd[0] == "/usr/bin/bwrap"
    assert "--unshare-all" in cmd  # network, PID, IPC, UTS and user namespaces
    assert "--die-with-parent" in cmd and "--new-session" in cmd
    found = binds(cmd)
    # Read-only only, no whole-file-system bind, nothing of /usr or $HOME as a whole.
    assert all(flag == "--ro-bind" for flag, _, _ in found)
    sources = [src for _, src, _ in found]
    for forbidden in ("/", "/usr", "/usr/bin", "/lib", "/lib64", "/home", "/home/u", "/etc"):
        assert forbidden not in sources
    # Exactly one environment, at the fixed mount point; libraries at their own paths.
    assert [(s, d) for _, s, d in found if d == th.MOUNT] == [("/home/u/tool_envs/bare", th.MOUNT)]
    assert sorted((s, d) for _, s, d in found if d != th.MOUNT) == sorted((p, p) for p in LIBS)
    # Sized, empty home and /tmp; / and /dev (with /dev/shm) read-only.
    tmpfs = {cmd[i + 1]: cmd[i - 1] for i, arg in enumerate(cmd) if arg == "--tmpfs"}
    assert tmpfs == {"/tmp": str(th.TMP_MB << 20), th.JAIL_HOME: str(th.HOME_MB << 20)}
    remounts = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--remount-ro"]
    assert remounts == ["/dev", "/"] and "/dev/shm" not in cmd
    assert cmd[cmd.index("--chdir") + 1] == th.JAIL_HOME
    assert cmd[cmd.index("--disable-userns") - 1] == "--unshare-user"


def test_without_size_the_jail_writes_to_a_per_call_disk_directory():
    # bwrap 0.6.3, as on the cluster: no --size, no --disable-userns.
    cmd = th.jail_command("/env", LIBS, ld_cache="/nonexistent", features=frozenset(),
                          scratch=Path("/scratch/tools_jail/abc"))
    assert "--size" not in cmd and "--tmpfs" not in cmd and "--disable-userns" not in cmd
    writable = [(s, d) for flag, s, d in binds(cmd) if flag == "--bind"]
    assert writable == [("/scratch/tools_jail/abc/tmp", "/tmp"),
                        ("/scratch/tools_jail/abc/home", th.JAIL_HOME)]
    assert [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--remount-ro"] == ["/dev", "/"]
    # Neither a sized tmpfs nor a scratch directory: unbounded RAM, refused.
    with pytest.raises(th.SandboxError, match="unbounded"):
        th.jail_command("/env", LIBS, features=frozenset())


def test_ld_cache_is_the_only_file_of_etc(tmp_path):
    cache = tmp_path / "ld.so.cache"
    cache.write_bytes(b"")
    cmd = th.jail_command("/env", [], ld_cache=str(cache), features=ALL)
    assert binds(cmd)[-1] == ("--ro-bind", str(cache), str(cache))
    assert not any(src.startswith("/etc") and src != str(cache) for _, src, _ in binds(cmd))


def test_sandbox_runs_isolated_python_with_a_clean_environment(tmp_path, monkeypatch):
    env = tmp_path / "env"
    (env / "bin").mkdir(parents=True)
    (env / "bin/python3").write_text("")
    monkeypatch.setattr(th, "shared_libraries", lambda root, allow=(): LIBS)
    sandbox = th.Sandbox(env, bwrap=shutil.which("true") or "/bin/true")
    assert sandbox.mode == "disk"  # `true --help` lists no --size
    assert sandbox.limits_label.endswith(f"disk-scratch{th.SCRATCH_MB}")
    cmd = sandbox.command(7, Path("/scratch/x"))
    python = cmd.index(f"{th.MOUNT}/bin/python3")
    assert cmd[python + 1:python + 7] == ["-I", "-B", "-u", "-X", "utf8", "-c"]
    assert cmd[python + 8:] == ["7", str(th.MEMORY_MB << 20), str(int(th.CALL_TIMEOUT)),
                                str(th.FILE_MB << 20), str(th.NPROC)]
    # The jail's environment is replaced, not inherited: no keys get in.
    assert set(th.JAIL_ENV) >= {"HOME", "PATH"}
    assert not any(k.endswith(("KEY", "TOKEN")) for k in th.JAIL_ENV)
    assert th.JAIL_ENV["PATH"] == f"{th.MOUNT}/bin"


def test_a_venv_is_refused(tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/python3").write_text("")
    (tmp_path / "pyvenv.cfg").write_text("home = /somewhere/else\n")
    with pytest.raises(th.SandboxError, match="venv"):
        th.Sandbox(tmp_path, bwrap="true")


def test_a_library_ldd_cannot_find_fails_the_check(tmp_path, monkeypatch):
    elf = tmp_path / "lib" / "mod.so"
    elf.parent.mkdir()
    elf.write_bytes(b"\x7fELF" + b"\0" * 60)
    out = (f"{elf}:\n\tlinux-vdso.so.1 (0x00007ffd)\n"
           "\tlibc.so.6 => /usr/lib/libc.so.6 (0x00007f9b85a00000)\n"
           "\tlibXrender.so.1 => not found\n")
    monkeypatch.setattr(th.shutil, "which", lambda name: "/usr/bin/ldd")
    monkeypatch.setattr(th.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(stdout=out, returncode=1))
    with pytest.raises(th.SandboxError, match=r"libXrender.so.1 \(needed by .*mod.so\)"):
        th.shared_libraries(tmp_path)
    assert th.shared_libraries(tmp_path, ["libXrender.so.1"]) == ["/usr/lib/libc.so.6"]


def test_ldd_lines_are_read():
    lines = {
        "\tlinux-vdso.so.1 (0x00007ffd)": None,
        "\tlibc.so.6 => /usr/lib/libc.so.6 (0x00007f9b85a00000)": (None, "/usr/lib/libc.so.6"),
        "\t/lib64/ld-linux-x86-64.so.2 => /usr/lib64/ld-linux-x86-64.so.2 (0x00007f9b)":
            ("/lib64/ld-linux-x86-64.so.2", "/usr/lib64/ld-linux-x86-64.so.2"),
        "\t/lib64/ld-linux-x86-64.so.2 (0x00007f9b)": (None, "/lib64/ld-linux-x86-64.so.2"),
        "\tlibfoo.so.1 => not found": None,
        "\tstatically linked": None,
    }
    for line, expected in lines.items():
        match = th._LDD_LINE.match(line)
        if expected is None:
            assert match is None, line
        else:
            group1 = match.group(1) if match.group(1) and match.group(1).startswith("/") else None
            assert (group1, match.group(2)) == expected, line
    assert th._LDD_MISSING.match("\tlibfoo.so.1 => not found").group(1) == "libfoo.so.1"


# --------------------------------------------------------------------------
# Integration: a real jail around a bare CPython (skipped where impossible)
# --------------------------------------------------------------------------


def _standalone_cpython() -> Path | None:
    """A uv-managed (python-build-standalone) CPython 3.12 on this machine."""
    uv = shutil.which("uv")
    if uv:
        try:
            found = subprocess.run([uv, "python", "find", "--managed-python", "--system", "3.12"],
                                   capture_output=True, text=True, timeout=30, cwd="/")
            if found.returncode == 0 and found.stdout.strip():
                prefix = Path(os.path.realpath(found.stdout.strip())).parents[1]
                if (prefix / "lib/python3.12/os.py").exists():
                    return prefix
        except (OSError, subprocess.SubprocessError):
            pass
    for candidate in sorted(Path.home().glob(".local/share/uv/python/cpython-3.12.*-linux-*")):
        if (candidate / "lib/python3.12/os.py").exists() and not candidate.is_symlink():
            return candidate
    return None


# As cluster/setup_tool_envs.sh: GUI and crypt modules out, site-packages empty.
_DROPPED = {"test", "idlelib", "tkinter", "turtledemo", "include", "turtle.py", "crypt.py"}


@pytest.fixture(scope="module")
def bare_env(tmp_path_factory):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        pytest.skip("bubblewrap (bwrap) is not installed")
    if subprocess.run([bwrap, "--unshare-all", "--die-with-parent", "--ro-bind", "/", "/", "true"],
                      capture_output=True).returncode != 0:
        pytest.skip("bwrap cannot build a sandbox here (no user namespaces?)")
    source = _standalone_cpython()
    if source is None or shutil.which("ldd") is None:
        pytest.skip("no uv-managed CPython 3.12 (or no ldd) to build a bare environment from")
    env = tmp_path_factory.mktemp("tool_env") / "bare"

    def skip(directory, names):
        if directory.endswith("site-packages"):
            return names
        return [n for n in names if n in _DROPPED or n.startswith(("_tkinter", "_crypt"))
                or (Path(directory).name == "lib" and n.startswith(("libtcl", "libtk", "tcl", "tk",
                                                                     "itcl", "thread")))]

    shutil.copytree(source, env, symlinks=True, ignore=skip)
    return env


@pytest.fixture(scope="module")
def stub_env(bare_env, tmp_path_factory):
    """The bare tree with a stub `rdkit` package installed under /opt/python:
    enough to see when rdkit.Chem is reported, without RDKit itself."""
    env = tmp_path_factory.mktemp("tool_env_stub") / "stub"
    shutil.copytree(bare_env, env, symlinks=True)
    chem = env / "lib/python3.12/site-packages/rdkit/Chem"
    chem.mkdir(parents=True)
    (chem.parent / "__init__.py").write_text("")
    (chem / "__init__.py").write_text("def MolFromSmiles(s):\n    return s\n")
    return env


def test_bare_jail_cannot_import_rdkit_and_has_an_empty_home(bare_env):
    sandbox = th.Sandbox(bare_env, timeout=20)
    run = sandbox.run("import os, sys\nprint(os.environ['HOME'], os.listdir(os.environ['HOME']), "
                      "os.listdir('/tmp'))\nimport rdkit")
    assert run.stdout.strip() == f"{th.JAIL_HOME} [] []"
    assert run.exit_status == 1 and "ModuleNotFoundError: No module named 'rdkit'" in run.stderr
    record = th.call_record("import rdkit", run)
    assert record["rdkit_import"] and not record["rdkit_loaded"] and not record["rdkit_applied"]


def test_bare_jail_passes_the_probe(bare_env):
    report, problems = th.probe(bare_env, expect="bare")
    assert problems == []
    assert report["rdkit"] is None and report["numpy"] is None
    assert report["network"].startswith("blocked")
    assert report["visible"] == [] and report["other_pythons"] == [] and report["shell"] == []
    assert report["writable"] == [] and report["nproc"] == th.NPROC
    assert all(p.startswith(th.MOUNT) for p in report["sys_path"])


def test_jail_limits_time_and_output(bare_env):
    sandbox = th.Sandbox(bare_env, timeout=2)
    run = sandbox.run("while True:\n    pass")
    assert run.timed_out and run.exit_status is None
    run = sandbox.run("import json\nprint('x' * 10000)")
    assert run.exit_status == 0 and run.loaded == [] and run.stdout_dropped > 0
    assert len(run.stdout) == th.STDOUT_CAP
    for path in ("/written", "/dev/shm/written", "/usr/written"):
        run = sandbox.run(f"open({path!r}, 'w')")
        assert run.exit_status == 1 and "Read-only file system" in run.stderr, path


def _host_tasks() -> int:
    """Threads of this user on the host -- what RLIMIT_NPROC counted before 5.14."""
    count = 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            fields = dict(line.split(":", 1) for line in open(f"/proc/{pid}/status") if ":" in line)
        except OSError:
            continue
        if int(fields["Uid"].split()[0]) == os.getuid():
            count += int(fields["Threads"])
    return count


def test_nproc_counts_the_jails_processes_only(bare_env):
    """RLIMIT_NPROC inside the jail is counted per user namespace (Linux >= 5.14):
    with this user running far more tasks on the host than the cap, the jail can
    still fork up to the cap, and no further."""
    release = tuple(int(x) for x in os.uname().release.split(".")[:2])
    if release < (5, 14):
        pytest.skip("RLIMIT_NPROC is per user namespace only from Linux 5.14")
    cap = 8
    if _host_tasks() <= cap:
        pytest.skip("too few host tasks to tell per-namespace from per-user counting")
    sandbox = th.Sandbox(bare_env, timeout=20, nproc=cap)
    run = sandbox.run(
        "import os, time\nkids, error = [], None\ntry:\n    for _ in range(40):\n"
        "        pid = os.fork()\n        if pid == 0:\n            time.sleep(2)\n"
        "            os._exit(0)\n        kids.append(pid)\nexcept OSError as e:\n"
        "    error = type(e).__name__\nprint(len(kids), error)")
    forked, error = run.stdout.split()
    assert error == "BlockingIOError"
    assert 1 <= int(forked) < cap  # bwrap's init and python itself count too


def test_rdkit_chem_is_reported_at_import_time_from_the_environment_only(stub_env):
    sandbox = th.Sandbox(stub_env, timeout=20)
    # Reported even though the process leaves through os._exit (no atexit).
    run = sandbox.run("from rdkit import Chem\nChem.MolFromSmiles('C')\nimport os\nos._exit(0)")
    assert run.rdkit_chem and run.loaded is None
    assert th.call_record("from rdkit import Chem\nChem.MolFromSmiles('C')", run)["rdkit_applied"]
    # Not from a forked child.
    run = sandbox.run("import os\npid = os.fork()\nif pid == 0:\n    from rdkit import Chem\n"
                      "    os._exit(0)\nos.waitpid(pid, 0)")
    assert not run.rdkit_chem
    # Not from a stub package the code writes to /tmp and puts first on sys.path.
    run = sandbox.run(
        "import os, sys\nos.makedirs('/tmp/fake/rdkit/Chem')\n"
        "open('/tmp/fake/rdkit/__init__.py', 'w').close()\n"
        "open('/tmp/fake/rdkit/Chem/__init__.py', 'w').close()\n"
        "sys.path.insert(0, '/tmp/fake')\nfrom rdkit import Chem\nprint(Chem.__file__)")
    assert run.stdout.startswith("/tmp/fake/") and not run.rdkit_chem


@pytest.fixture
def disk_sandbox(bare_env, tmp_path, monkeypatch):
    """The jail as the cluster's bwrap 0.6.3 builds it: no --size, no
    --disable-userns, so /tmp and $HOME are per-call directories on disk."""
    monkeypatch.setattr(th, "bwrap_features", lambda bwrap: frozenset())
    monkeypatch.setenv("TOOL_HARNESS_SCRATCH", str(tmp_path))
    sandbox = th.Sandbox(bare_env, timeout=5, scratch_mb=8)
    assert sandbox.mode == "disk"
    return sandbox, tmp_path / "tools_jail"


def test_disk_scratch_is_fresh_per_call_and_removed_after(disk_sandbox):
    sandbox, root = disk_sandbox
    run = sandbox.run("import os\nprint(os.listdir('/tmp'), os.listdir(os.environ['HOME']))\n"
                      "open('/tmp/a', 'w').write('x' * 5000)\n"
                      "open(os.environ['HOME'] + '/b', 'w').write('y')")
    assert run.exit_status == 0 and run.stdout.strip() == "[] []"
    assert run.scratch_bytes >= 5000
    # The next call starts empty again: nothing is shared between calls.
    run = sandbox.run("import os\nprint(os.listdir('/tmp'), os.listdir(os.environ['HOME']))")
    assert run.stdout.strip() == "[] []"
    assert list(root.iterdir()) == []
    # Still nothing writable elsewhere, /dev/shm included.
    for path in ("/written", "/dev/shm/written"):
        run = sandbox.run(f"open({path!r}, 'w')")
        assert "Read-only file system" in run.stderr, path


def test_disk_scratch_is_capped_and_cleaned_up_after_kills(disk_sandbox):
    sandbox, root = disk_sandbox
    run = sandbox.run("i = 0\nwhile True:\n    open(f'/tmp/f{i}', 'wb').write(b'a' * (2 << 20))\n"
                      "    i += 1")
    assert run.scratch_exceeded and run.exit_status is None and not run.timed_out
    assert th.format_result(run).startswith("exit status: killed: the files it wrote")
    record = th.call_record("x = 1", run)
    assert record["failed"] and record["scratch_exceeded"]
    # A tree the code locked (chmod 0) and a call killed at the time limit:
    # the directory still goes.
    run = sandbox.run("import os\nos.makedirs('/tmp/d/e')\nopen('/tmp/d/e/f', 'w').close()\n"
                      "os.chmod('/tmp/d/e', 0)\nos.chmod('/tmp/d', 0)\nwhile True:\n    pass")
    assert run.timed_out
    assert list(root.iterdir()) == []


def test_disk_scratch_jail_passes_the_probe(bare_env, tmp_path, monkeypatch):
    monkeypatch.setattr(th, "bwrap_features", lambda bwrap: frozenset())
    monkeypatch.setenv("TOOL_HARNESS_SCRATCH", str(tmp_path))
    report, problems = th.probe(bare_env, expect="bare")
    assert problems == []
    assert report["limits"].endswith(f"disk-scratch{th.SCRATCH_MB}")
    assert report["writable"] == [] and len(report["scratch_writable"]) == 2
    assert str(tmp_path / "tools_jail") not in report["visible"]


# --------------------------------------------------------------------------
# The Qwen3.5 tool runs are queued: their keys must not move
# --------------------------------------------------------------------------

# As the Qwen3.5 jobs build them (cluster/vllm_tools_qwen35.slurm): their port,
# qwen3_coder, 32768, the registry's thinking switch, and on the cluster's
# bwrap 0.6.3 the disk-scratch limits with the two allowed missing libraries.
QWEN35_LIMITS = "mem4096,cpu60,file64,nproc32,disk-scratch512,missing:libXext.so.6+libXrender.so.1"
QWEN35_ENV = {"none": "none", "bare": "python3.12.13", "rdkit": "python3.12.13+rdkit2026.03.5"}
PINNED_QWEN35_9B = {
    "none": "tool-harness://none?env=none&limits=none&server=http%3A%2F%2F127.0.0.1%3A19003%2Fv1&parser=qwen3_coder&max_calls=8&max_context=32768&call_timeout=60&chat=%7B%22enable_thinking%22%3A+false%7D&protocol=16368cebd7b7",
    "bare": "tool-harness://bare?env=python3.12.13&limits=mem4096%2Ccpu60%2Cfile64%2Cnproc32%2Cdisk-scratch512%2Cmissing%3AlibXext.so.6%2BlibXrender.so.1&server=http%3A%2F%2F127.0.0.1%3A19003%2Fv1&parser=qwen3_coder&max_calls=8&max_context=32768&call_timeout=60&chat=%7B%22enable_thinking%22%3A+false%7D&protocol=16368cebd7b7",
    "rdkit": "tool-harness://rdkit?env=python3.12.13%2Brdkit2026.03.5&limits=mem4096%2Ccpu60%2Cfile64%2Cnproc32%2Cdisk-scratch512%2Cmissing%3AlibXext.so.6%2BlibXrender.so.1&server=http%3A%2F%2F127.0.0.1%3A19003%2Fv1&parser=qwen3_coder&max_calls=8&max_context=32768&call_timeout=60&chat=%7B%22enable_thinking%22%3A+false%7D&protocol=16368cebd7b7",
}
# sha256 over all 21 keys (7 models x 3 conditions, sorted by model/condition).
PINNED_QWEN35_DIGEST = "4df973f0e4a9a72bd2d7fae0d7edb4913bf19489f3f049807e923241a874a9cd"


def _qwen35_key(model, condition, **settings):
    defaults = th.model_defaults(model)
    return th.HarnessConfig(
        condition=condition, server=f"http://127.0.0.1:{th.PORTS[model]}/v1",
        env_label=QWEN35_ENV[condition], limits="none" if condition == "none" else QWEN35_LIMITS,
        tool_parser=settings.get("parser", defaults["parser"]),
        max_context=settings.get("max_context", defaults["max_context"]),
        chat_template_kwargs=defaults["chat_template_kwargs"],
        allow_missing=th.DEFAULT_ALLOW_MISSING.split(","),
        reasoning=defaults["reasoning"], serving=defaults["serving"],
    ).key()


def test_the_queued_qwen35_tool_keys_are_pinned():
    assert th.PROTOCOL_HASH == "16368cebd7b7"
    for condition, key in PINNED_QWEN35_9B.items():
        assert _qwen35_key("qwen35_9b", condition) == key
    keys = {f"{m}/{c}": _qwen35_key(m, c) for m in th.PORTS for c in th.CONDITIONS}
    digest = __import__("hashlib").sha256("\n".join(keys[k] for k in sorted(keys)).encode()).hexdigest()
    assert digest == PINNED_QWEN35_DIGEST
    # What the pipeline's argument-less `done` uses is what the jobs pass.
    for model in th.PORTS:
        assert th.model_defaults(model) == {
            "port": th.PORTS[model], "parser": "qwen3_coder", "max_context": 32768,
            "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": None,
            "reasoning": None, "serving": None, "unsupported": None, "role": None,
            "server_errors_as_answers": False, "json_mode": True}


def test_pair_models_take_their_tool_settings_from_the_registry():
    small = th.model_defaults("mistral_small_24b")
    # Keyed by content: the whole server argument list and every file it names.
    entry = th.registry_entry("mistral_small_24b")
    fingerprint = th.trend_config_module().tool_settings(entry)["serving"]
    assert (small["port"], small["parser"], small["serving"]) == (19010, "mistral", fingerprint)
    assert fingerprint.startswith("sha256:") and small["server_errors_as_answers"] is True
    ether0 = th.model_defaults("ether0")
    assert ether0["max_tokens"] == 6144 and ether0["reasoning"] == "ether0" and ether0["unsupported"]
    assert th.model_defaults("chemdfm_r_14b")["reasoning"] == "in-content"
    # The extra key fields appear only when set.
    plain = th.HarnessConfig(condition="bare", server="s").key()
    assert "reasoning=" not in plain and "serving=" not in plain
    keyed = th.HarnessConfig(condition="bare", server="s", reasoning="ether0",
                             serving="--tokenizer-mode mistral").key()
    assert "reasoning=ether0" in keyed and "serving=--tokenizer-mode+mistral" in keyed
    assert keyed.endswith(f"&protocol={th.PROTOCOL_HASH}")


def test_unsupported_tools_are_recorded_and_count_as_done(tmp_path, monkeypatch):
    monkeypatch.setattr(th, "ROOT", tmp_path)
    monkeypatch.setattr(th, "model_defaults", lambda model: {
        "port": 19099, "parser": "hermes", "max_context": 32768, "chat_template_kwargs": {},
        "max_tokens": None, "reasoning": None, "serving": None, "unsupported": None, "role": "ft"})
    assert th.unsupported_reason("m") is None
    th.mark_unsupported("m", "no call under auto", "smoke")
    assert th.unsupported_reason("m") == "no call under auto"
    record = json.loads((tmp_path / "Branches/charges/benchmark/results/m_tools_unsupported.json").read_text())
    assert record["conditions"] == ["bare", "rdkit"] and record["source"] == "smoke"

    # done(): only the none condition is checked; bare and rdkit are not asked for.
    asked = []

    def build_config(args, condition):
        asked.append(condition)
        return th.HarnessConfig(condition=condition, server="s"), []

    monkeypatch.setattr(th, "build_config", build_config)
    monkeypatch.setitem(sys.modules, "run_sweep", SimpleNamespace(load_summary=lambda *a: {"ok": 1}))
    monkeypatch.setattr(th, "runner_fingerprint", lambda *a: (lambda sample: "fp"))
    for branch in th.BRANCHES:
        bench = tmp_path / f"Branches/{branch}/benchmark"
        (bench / "benchmark.json").write_text("[]")
        (bench / "results/m_tools_none_100ppt.json").write_text('{"results": []}')
    args = SimpleNamespace(model="m", limit=100)
    assert th.done(args) == 0 and asked == ["none"]


def test_a_reasoning_budget_enters_the_runner_fingerprint():
    pytest.importorskip("hydra")
    sample = {"sample_id": "x", "task": "charge_sign", "input": "Q"}
    try:
        plain = th.runner_fingerprint("charges", "ether0_tools_none", "k")
        budget = th.runner_fingerprint("charges", "ether0_tools_none", "k", 6144)
    except Exception as error:  # the runner belongs to another work stream
        pytest.skip(f"runner not importable here: {error}")
    assert plain(sample) != budget(sample)
