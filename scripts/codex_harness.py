#!/usr/bin/env python3
"""Run the benchmark through the Codex CLI agent harness on a ChatGPT subscription.

Each question goes to `codex exec` as one fresh, non-interactive agent session.
The agent may run shell commands, which is the point of a harness run, so every
session is jailed with bubblewrap first:

  * $HOME is an empty tmpfs: the repository (with benchmark.json and every
    model's scored answers), git history, ~/.claude transcripts and earlier
    Codex sessions in ~/.codex are all out of sight;
  * /tmp is an empty tmpfs as well;
  * only the Codex binary and ~/.codex/auth.json (the subscription login) are
    mounted back in, the latter read-write so a token refresh is kept;
  * Codex's own read-only sandbox stays on, so the commands it runs have no
    network and cannot install packages. The system Python has no RDKit, so by
    default the agent can compute, but not look a Gasteiger charge up.

--rdkit-env makes a Python environment with RDKit visible inside the jail
(python/python3 on PATH). RDKit is what the answer key was computed with, so
this run measures whether the agent reaches for the tool and uses it right,
not chemical reasoning; its results carry a _rdkit suffix and their own cache.

--cli grok runs Grok Build (`grok -p`, on a SuperGrok login) instead, with no
tools at all: every built-in tool is removed and the benchmark's system prompt
replaces the agent's, so the model answers by reasoning alone, as a model behind
an API does. It runs in the same jail, with ~/.grok/auth.json the only file of
the login mounted in, so skills, rules and memory kept in ~/.grok, ~/.claude or
~/.cursor stay out of sight. Its results are named grok_<model>_<effort>.

--cli kimi runs Kimi Code (`kimi -p`, on a Kimi subscription login) the same
way: an agent file with `tools: []` and the benchmark's system prompt as its
body, so the model gets no tool and no AGENTS.md; in the jail the Kimi home
holds only the login's tokens and a config naming the one model (no web search
or fetch service). The session record kept for each question shows the system
prompt and the (empty) tool list the model saw, its tokens and its thinking,
which go to the usage log; an answer from a session that had a tool is refused.
Its results are named kimi_<model>_<effort>.

Everything else is the ordinary runner: the client below replaces the API
client, and the runner selects the questions, parses and scores the answers,
caches every answer as it arrives, runs requests concurrently and writes the
usual result file, which scripts/verify_run.py then checks. Per-question token
use and the number of shell commands the agent ran go to
results/<name>_<N>ppt_usage.jsonl next to the result file.

Usage:
  python scripts/codex_harness.py                      # 100 per task, all three sub-benchmarks
  python scripts/codex_harness.py --per-task 20 --branches charges
  python scripts/codex_harness.py --model gpt-5.6-sol --effort high --concurrency 4
  python scripts/codex_harness.py --branches chirality --input benchmark_cip_rewrite.json
      # another question file: all its questions, results/<name>_cip_rewrite.json
  python scripts/codex_harness.py --cli grok --model <model> --branches chirality
      --input benchmark_cip_rewrite.json   # (one line)
  python scripts/codex_harness.py --cli kimi --model <model> --branches chirality
      --input benchmark_cip_rewrite.json   # (one line)

An interrupted run resumes from its cache: run the same command again. Questions
whose session failed (a subscription rate limit, a timeout) are retried then.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRANCHES = ("tautomers", "chirality", "charges")


# --------------------------------------------------------------------------
# The client the runner talks to
# --------------------------------------------------------------------------

class CodexClient:
    """Drop-in for benchmark_client.TaskClient that answers through `codex exec`."""

    def __init__(self, api_key, base_url, system_prompts, default_system,
                 correction_formats=None, timeout=60.0, reasoning_enabled=None):
        self.system_prompts = system_prompts
        self.default_system = default_system
        self.correction_formats = correction_formats or {}
        self.timeout = timeout
        self.model = os.environ["CODEX_HARNESS_MODEL"]
        self.effort = os.environ["CODEX_HARNESS_EFFORT"]
        self.usage_log = Path(os.environ["CODEX_HARNESS_USAGE_LOG"])
        self.lock = threading.Lock()
        # Set once the subscription's usage limit is hit: every later session
        # would fail too, so the remaining questions fail at once (to be
        # retried from the cache on the next run) instead of each waiting out
        # its retries.
        self.limit_hit = None
        self.binary = Path(shutil.which("codex") or "codex").resolve()
        self.release = self.binary.parent.parent
        # Optional: a Python environment with RDKit, visible to the agent. It
        # lives outside the repository, so mounting it shows no answers.
        self.rdkit_env = os.environ.get("CODEX_HARNESS_RDKIT_ENV") or None

    def _jail(self, outdir: Path) -> list[str]:
        home = str(Path.home())
        codex_home = f"{home}/.codex-harness"
        return [
            "bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
            "--tmpfs", "/tmp", "--tmpfs", home,
            "--ro-bind", str(self.release), str(self.release),
            "--dir", codex_home,
            "--bind", f"{home}/.codex/auth.json", f"{codex_home}/auth.json",
            "--bind", str(outdir), "/tmp/out",
            "--dir", f"{home}/work", "--chdir", f"{home}/work",
            "--setenv", "CODEX_HOME", codex_home, "--setenv", "HOME", f"{home}/work",
            "--die-with-parent",
        ] + self._rdkit_mounts()

    def _rdkit_mounts(self) -> list[str]:
        if not self.rdkit_env:
            return []
        env = Path(self.rdkit_env).resolve()
        # A uv/venv environment links to a base interpreter elsewhere in $HOME,
        # which the jail hides, through a chain of links (uv keeps a
        # cpython-3.12-... link beside the cpython-3.12.13-... directory):
        # mount the directory holding the first hop's installation, which
        # holds the rest of the chain too.
        first_hop = Path(os.readlink(env / "bin/python"))
        base = first_hop.parents[2] if first_hop.is_absolute() else \
            Path(os.path.realpath(env / "bin/python")).parents[1]
        # Codex runs every command through a login shell (zsh -lc), and the
        # login profile rebuilds PATH from scratch, so a PATH set here is lost.
        # /usr/local/bin survives it and comes before /usr/bin, and it is
        # empty on this machine: put python/python3 wrappers there instead.
        shims = env / "agent-bin"
        shims.mkdir(exist_ok=True)
        for name in ("python", "python3"):
            shim = shims / name
            shim.write_text(f'#!/bin/sh\nexec "{env}/bin/python" "$@"\n')
            shim.chmod(0o755)
        return ["--ro-bind", str(env), str(env), "--ro-bind", str(base), str(base),
                "--ro-bind", str(shims), "/usr/local/bin"]

    def call_model(self, model, prompt, max_tokens=512, temperature=0.0,
                   json_mode=False, task=None) -> str:
        """One agent session. max_tokens and temperature do not apply to it."""
        system = self.system_prompts.get(task) if task else None
        system = system if system is not None else self.default_system
        message = (
            f"{system}\n\n{prompt}\n\n"
            "Your final message must be the JSON answer only."
        )
        with tempfile.TemporaryDirectory(prefix="codex_out_") as out:
            cmd = self._jail(Path(out)) + [
                str(self.binary), "exec", "--skip-git-repo-check", "--ephemeral",
                "--ignore-user-config", "-s", "read-only",
                "-m", self.model, "-c", f'model_reasoning_effort="{self.effort}"',
                "--json", "-o", "/tmp/out/last.txt", "-",
            ]
            started = time.time()
            proc = subprocess.run(cmd, input=message, capture_output=True, text=True,
                                  timeout=self.timeout)
            elapsed = time.time() - started
            last = Path(out, "last.txt")
            answer = last.read_text().strip() if last.exists() else ""

        usage, commands, other_tools, failed = {}, [], [], None
        for line in proc.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "turn.completed":
                usage = event.get("usage", {})
            elif event.get("type") in ("turn.failed", "error"):
                failed = json.dumps(event)[:500]
            elif event.get("type") == "item.completed":
                item = event.get("item", {})
                kind = item.get("type")
                if kind == "command_execution":
                    commands.append({
                        "command": item.get("command", "")[:2000],
                        "exit_code": item.get("exit_code"),
                        "output": (item.get("aggregated_output") or "")[:500],
                    })
                elif kind not in ("agent_message", "reasoning"):
                    other_tools.append(kind)
        with self.lock, open(self.usage_log, "a") as handle:
            handle.write(json.dumps({
                "task": task,
                # The first call's prompt is the question itself, so this hash
                # ties the row to its sample (sha1 of the sample's "input").
                "prompt_sha1": hashlib.sha1(prompt.encode()).hexdigest(),
                "seconds": round(elapsed, 1), "commands": commands,
                "other_tools": other_tools, "returncode": proc.returncode,
                "usage": usage, "failed": failed,
            }, ensure_ascii=False) + "\n")
        if proc.returncode != 0 or failed:
            raise RuntimeError(failed or proc.stderr[-500:])
        return answer

    def call_with_retry(self, model, prompt, max_tokens=512, temperature=0.0,
                        retries=3, backoff=30.0, json_mode=False, task=None):
        for attempt in range(retries):
            if self.limit_hit:
                return None
            try:
                return self.call_model(model, prompt, max_tokens, temperature, json_mode, task)
            except Exception as exc:  # noqa: BLE001 -- a session that failed is retried
                # Codex: "You've hit your usage limit"; Grok: 402 "spending-limit".
                if "usage limit" in str(exc) or "spending-limit" in str(exc):
                    if not self.limit_hit:
                        self.limit_hit = str(exc)
                        print(f"    [usage limit] {str(exc)[:300]}")
                    return None
                if attempt < retries - 1:
                    print(f"    [retry {attempt + 1}/{retries}] {str(exc)[:200]}")
                    time.sleep(backoff * (attempt + 1))
                else:
                    print(f"    [failed] {str(exc)[:200]}")
                    return None

    def correction_request(self, model, original_prompt, bad_response, task,
                           max_tokens=512, temperature=0.0):
        expected = self.correction_formats.get(task, "valid JSON")
        prompt = (
            f"{original_prompt}\n\n"
            f"[Note: your previous response could not be parsed: {bad_response!r}]\n"
            f"Respond ONLY with valid JSON in exactly this format: {expected}"
        )
        return self.call_with_retry(model, prompt, task=task)


# Every built-in tool `grok -p` offers (the tools of its init line, grok 1.0.70),
# all removed; "Agent" removes subagents as well.
GROK_TOOLS = (
    "run_terminal_command", "read_file", "search_replace", "list_dir", "grep",
    "kill_command_or_subagent", "todo_write", "get_command_or_subagent_output",
    "spawn_subagent", "scheduler_create", "scheduler_delete", "scheduler_list", "monitor",
    "search_tool", "use_tool", "workflow", "enter_plan_mode", "exit_plan_mode",
    "ask_user_question", "send_feedback", "web_search", "web_fetch", "image_gen",
    "image_edit", "image_to_video", "reference_to_video", "write", "Agent",
)


class GrokClient(CodexClient):
    """The same client, answering through Grok Build's `grok -p` with no tools."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.binary = Path(shutil.which("grok") or "grok").resolve()

    def _jail(self, outdir: Path) -> list[str]:
        home = str(Path.home())
        grok_home = f"{home}/.grok-harness"
        return [
            "bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
            "--tmpfs", "/tmp", "--tmpfs", home,
            "--ro-bind", str(self.binary), str(self.binary),
            "--dir", grok_home,
            "--bind", f"{home}/.grok/auth.json", f"{grok_home}/auth.json",
            "--bind", str(outdir), "/tmp/out",
            "--dir", f"{home}/work", "--chdir", f"{home}/work",
            "--setenv", "GROK_HOME", grok_home, "--setenv", "HOME", f"{home}/work",
            "--setenv", "GROK_MEMORY", "0",
            "--die-with-parent",
        ]

    def call_model(self, model, prompt, max_tokens=512, temperature=0.0,
                   json_mode=False, task=None) -> str:
        """One session without tools. max_tokens and temperature do not apply to it."""
        system = self.system_prompts.get(task) if task else None
        system = system if system is not None else self.default_system
        message = f"{prompt}\n\nYour final message must be the JSON answer only."
        with tempfile.TemporaryDirectory(prefix="grok_out_") as out:
            Path(out, "prompt.txt").write_text(message)
            cmd = self._jail(Path(out)) + [
                str(self.binary), "--prompt-file", "/tmp/out/prompt.txt", "--verbatim",
                "--system-prompt-override", system,
                "-m", self.model, "--effort", self.effort,
                "--disallowed-tools", ",".join(GROK_TOOLS), "--disable-web-search",
                "--no-subagents", "--no-plan", "--no-auto-update",
                "--output-format", "streaming-messages-json",
            ]
            started = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
            elapsed = time.time() - started

        answer, usage, offered, thinking, failed = "", {}, None, 0, None
        for line in proc.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "system" and event.get("subtype") == "init":
                offered = event.get("tools")
            elif event.get("type") == "assistant":
                for block in event.get("message", {}).get("content", []):
                    if block.get("type") == "thinking":
                        thinking += len(block.get("thinking") or "")
            elif event.get("type") == "result":
                answer = (event.get("result") or "").strip()
                usage = {"usage": event.get("usage"), "cost_usd": event.get("total_cost_usd"),
                         "num_turns": event.get("num_turns")}
                if event.get("is_error"):
                    failed = json.dumps(event)[:500]
        if offered:
            # Not a session without tools: refuse its answer rather than score it.
            failed = failed or f"tools offered: {offered}"
        with self.lock, open(self.usage_log, "a") as handle:
            handle.write(json.dumps({
                "task": task, "prompt_sha1": hashlib.sha1(prompt.encode()).hexdigest(),
                "seconds": round(elapsed, 1), "tools_offered": offered, "thinking_chars": thinking,
                "returncode": proc.returncode, "usage": usage, "failed": failed,
            }, ensure_ascii=False) + "\n")
        if proc.returncode != 0 or failed:
            raise RuntimeError(failed or proc.stderr[-500:])
        return answer


class KimiClient(CodexClient):
    """The same client, answering through Kimi Code's `kimi -p` with no tools."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.real_home = Path.home() / ".kimi-code"
        self.binary = Path(shutil.which("kimi") or self.real_home / "bin/kimi").resolve()
        self.config = self._config()

    def _config(self) -> str:
        """A config.toml with the subscription's provider and the one model, nothing else.

        The login's own config also names the web search and fetch services; they
        are left out. It is rebuilt from that config on every run, because a new
        login renames the stored token the provider points to.
        """
        import tomllib

        real = tomllib.loads((self.real_home / "config.toml").read_text())
        alias = f"kimi-code/{self.model}"
        if alias not in real.get("models", {}):
            raise SystemExit(f"{alias} is not a model of this Kimi login: {sorted(real.get('models', {}))}")
        model = real["models"][alias]
        name, provider = model["provider"], real["providers"][model["provider"]]
        q = json.dumps  # a JSON string, number, bool or list of strings is valid TOML too
        lines = [f"default_model = {q(alias)}", "", f"[providers.{q(name)}]"]
        lines += [f"{k} = {q(v)}" for k, v in provider.items() if not isinstance(v, dict)]
        for table, values in ((k, v) for k, v in provider.items() if isinstance(v, dict)):
            lines += ["", f"[providers.{q(name)}.{table}]"] + [f"{k} = {q(v)}" for k, v in values.items()]
        lines += ["", f"[models.{q(alias)}]"] + [f"{k} = {q(v)}" for k, v in model.items()]
        lines += ["", "[thinking]", "enabled = true", f"effort = {q(self.effort)}"]
        return "\n".join(lines) + "\n"

    def _jail(self, outdir: Path) -> list[str]:
        home = str(Path.home())
        kimi_home = f"{home}/.kimi-code"
        mounts = []
        for name in ("device_id", "region"):
            if (self.real_home / name).exists():
                mounts += ["--ro-bind", str(self.real_home / name), f"{kimi_home}/{name}"]
        return [
            "bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
            "--tmpfs", "/tmp", "--tmpfs", home,
            "--ro-bind", str(self.binary.parent), str(self.binary.parent),
            "--dir", kimi_home,
            "--ro-bind", str(outdir / "config.toml"), f"{kimi_home}/config.toml",
            # The login's tokens, read-write so a refresh is kept.
            "--bind", str(self.real_home / "credentials"), f"{kimi_home}/credentials",
            *mounts,
            "--bind", str(outdir / "sessions"), f"{kimi_home}/sessions",
            "--bind", str(outdir), "/tmp/out",
            "--dir", f"{home}/work", "--chdir", f"{home}/work",
            "--setenv", "KIMI_CODE_HOME", kimi_home, "--setenv", "HOME", f"{home}/work",
            "--die-with-parent",
        ]

    def call_model(self, model, prompt, max_tokens=512, temperature=0.0,
                   json_mode=False, task=None) -> str:
        """One session without tools. max_tokens and temperature do not apply to it."""
        system = self.system_prompts.get(task) if task else None
        system = system if system is not None else self.default_system
        message = f"{prompt}\n\nYour final message must be the JSON answer only."
        with tempfile.TemporaryDirectory(prefix="kimi_out_") as out:
            out = Path(out)
            (out / "sessions").mkdir()
            (out / "config.toml").write_text(self.config)
            # The body of an agent file replaces the agent's whole system prompt;
            # `tools: []` gives it no tool at all, and without ${agents_md} in the
            # body no AGENTS.md is read into it.
            (out / "agent.md").write_text(
                "---\nname: benchmark-answerer\ndescription: Answers one benchmark question\n"
                f"tools: []\nsubagents: []\n---\n\n{system}\n")
            cmd = self._jail(out) + [
                str(self.binary), "--agent-file", "/tmp/out/agent.md",
                "-m", f"kimi-code/{self.model}", "--output-format", "stream-json", "-p", message,
            ]
            started = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
            elapsed = time.time() - started
            wire = [json.loads(line) for path in out.glob("sessions/*/*/agents/main/wire.jsonl")
                    for line in path.read_text().splitlines() if line.strip()]

        answer, tool_calls, failed = "", 0, None
        for line in proc.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("role") == "assistant":
                tool_calls += len(event.get("tool_calls") or [])
                answer = event.get("content") if isinstance(event.get("content"), str) else answer
            elif event.get("role") == "tool":
                tool_calls += 1
        # The session's own record: the system prompt and the tools the model
        # was given, the tokens of every request, and what it thought.
        offered, prompt_seen, usage, thinking = None, None, {}, []
        for event in wire:
            kind = event.get("type")
            if kind == "llm.tools_snapshot":
                offered = event.get("tools")
            elif kind == "profile.bind":
                prompt_seen = event.get("systemPrompt")
            elif kind == "usage.record":
                for key, value in (event.get("usage") or {}).items():
                    usage[key] = usage.get(key, 0) + (value or 0)
            elif kind == "context.append_loop_event":
                part = (event.get("event") or {}).get("part") or {}
                if part.get("type") == "think":
                    thinking.append(part.get("think") or "")
        if not wire:
            failed = failed or "no session record"
        elif offered:
            failed = f"tools offered: {[t.get('name') for t in offered]}"
        elif tool_calls:
            failed = f"{tool_calls} tool calls"
        elif (prompt_seen or "").strip() != system.strip():
            failed = "the session's system prompt is not the benchmark's"
        if proc.returncode != 0 and not failed:
            failed = (proc.stderr or proc.stdout)[-500:]
        with self.lock, open(self.usage_log, "a") as handle:
            handle.write(json.dumps({
                "task": task, "prompt_sha1": hashlib.sha1(prompt.encode()).hexdigest(),
                "seconds": round(elapsed, 1), "commands": [], "tools_offered": offered,
                "returncode": proc.returncode, "usage": usage,
                "thinking_chars": sum(map(len, thinking)), "thinking": "\n\n".join(thinking),
                "failed": failed,
            }, ensure_ascii=False) + "\n")
        if failed:
            raise RuntimeError(failed)
        return (answer or "").strip()


CLIENTS = {"codex": CodexClient, "grok": GrokClient, "kimi": KimiClient}


# --------------------------------------------------------------------------
# One sub-benchmark, in its own process (Hydra initialises once per process)
# --------------------------------------------------------------------------

def run_branch(branch: str, args) -> int:
    import runpy

    bench_dir = ROOT / f"Branches/{branch}/benchmark"
    os.chdir(bench_dir)
    sys.path.insert(0, str(ROOT / "Branches"))
    # The runner does `from benchmark_client import TaskClient`; replacing the
    # class in that module first makes it build the Codex client instead, and
    # running the file as __main__ lets Hydra find conf/ beside it as usual.
    import benchmark_client
    benchmark_client.TaskClient = CLIENTS[args.cli]

    output = f"results/{args.name}_{args.label}.json"
    os.environ["CODEX_HARNESS_USAGE_LOG"] = str(bench_dir / f"results/{args.name}_{args.label}_usage.jsonl")
    sys.argv = [
        str(bench_dir / "run_benchmark.py"), f"model={args.name}",
        f"concurrency={args.concurrency}", f"timeout={args.timeout}", "delay=0",
        f"output={output}",
    ] + ([f"input={args.input}"] if args.input else []) \
      + ([f"limit_per_task={args.per_task}"] if args.per_task else [])
    try:
        runpy.run_path(str(bench_dir / "run_benchmark.py"), run_name="__main__")
    except SystemExit as exc:  # the runner exits 2 when some sessions failed
        return int(exc.code or 0)
    return 0


def tool_use_summary(name: str, label: str) -> None:
    """Which questions the agent answered with the shell, and with what."""
    import collections
    import re

    print("\n=== Tool use ===")
    for branch in BRANCHES:
        log = ROOT / f"Branches/{branch}/benchmark/results/{name}_{label}_usage.jsonl"
        if not log.exists():
            continue
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        by_task = collections.defaultdict(list)
        for row in rows:
            if not row.get("failed"):
                by_task[row["task"]].append(row)
        for task, task_rows in by_task.items():
            used = [r for r in task_rows if r["commands"]]
            n_cmd = sum(len(r["commands"]) for r in task_rows)
            secs = sum(r["seconds"] for r in task_rows) / len(task_rows)
            print(f"  {task:26} sessions={len(task_rows):4}  used shell in {len(used):3} "
                  f"({len(used) / len(task_rows):4.0%})  commands={n_cmd:4}  mean {secs:5.0f} s")
        programs = collections.Counter()
        for row in rows:
            for cmd in row["commands"]:
                inner = re.sub(r"^\S*(zsh|bash|sh) -lc ", "", cmd["command"]).strip("'\"")
                programs[(inner.split() or ["?"])[0]] += 1
        if programs:
            print(f"  {branch}: programs run {dict(programs.most_common(8))}")


def ensure_model_config(name: str, model: str, cli: str) -> None:
    for branch in BRANCHES:
        path = ROOT / f"Branches/{branch}/benchmark/conf/model/{name}.yaml"
        if not path.exists():
            path.write_text(f"name: {cli}/{model}\nname_safe: {name}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-task", type=int, default=None,
                    help="questions per task, the first ones (default 100; with --input, all)")
    ap.add_argument("--cli", choices=sorted(CLIENTS), default="codex",
                    help="codex: Codex on a ChatGPT login; grok: Grok Build on a SuperGrok login, "
                         "no tools; kimi: Kimi Code on a Kimi login, no tools")
    ap.add_argument("--model", default="gpt-5.6-sol")
    ap.add_argument("--effort", default="high", help="model_reasoning_effort")
    ap.add_argument("--concurrency", type=int, default=4,
                    help="agent sessions at once; keep it low on a subscription")
    ap.add_argument("--timeout", type=float, default=1200, help="seconds per session")
    ap.add_argument("--branches", nargs="+", default=list(BRANCHES), choices=BRANCHES)
    ap.add_argument("--input", help="question file in the sub-benchmark's directory, instead of "
                                    "benchmark.json; all its questions are asked unless --per-task is given")
    ap.add_argument("--rdkit-env",
                    help="Python environment with RDKit to make visible to the agent "
                         "(results get a _rdkit suffix and their own cache)")
    ap.add_argument("--branch", help=argparse.SUPPRESS)  # internal: run one sub-benchmark
    args = ap.parse_args()
    if args.per_task is None and not args.input:
        args.per_task = 100
    args.name = f"{args.cli}_" + args.model.replace("-", "_").replace(".", "") + f"_{args.effort}"
    # Results are named after the question file: benchmark_cip_rewrite.json -> _cip_rewrite.
    args.label = (Path(args.input).stem.removeprefix("benchmark_") if args.input
                  else f"{args.per_task}ppt")
    tools = ""
    if args.rdkit_env and args.cli in ("grok", "kimi"):
        sys.exit(f"--cli {args.cli} runs without tools, so --rdkit-env does not apply")
    if args.rdkit_env:
        args.name += "_rdkit"
        tools = "+rdkit"
        os.environ["CODEX_HARNESS_RDKIT_ENV"] = str(Path(args.rdkit_env).resolve())

    os.environ["CODEX_HARNESS_MODEL"] = args.model
    os.environ["CODEX_HARNESS_EFFORT"] = args.effort
    # Not a key and not an endpoint: the runner requires both, and the endpoint
    # is part of the cache key, so it names the harness, model and effort.
    os.environ["OPENROUTER_API_KEY"] = "codex-subscription"
    os.environ["OPENROUTER_BASE_URL"] = f"{args.cli}-cli://{args.model}/{args.effort}{tools}"
    # Codex reaches OpenAI through whatever proxy the shell has; the runner
    # drops ambient proxies unless told otherwise, which turned every session
    # into a 403.
    os.environ["CHEMBENCH_KEEP_PROXY"] = "1"

    if args.branch:
        return run_branch(args.branch, args)

    if not shutil.which("bwrap"):
        sys.exit("bubblewrap (bwrap) is required: it keeps the agent away from the answers")
    ensure_model_config(args.name, args.model, args.cli)
    codes = {}
    for branch in args.branches:
        print(f"\n=== {branch} ===", flush=True)
        codes[branch] = subprocess.call(
            [sys.executable, __file__, "--branch", branch,
             "--cli", args.cli, "--model", args.model, "--effort", args.effort,
             "--concurrency", str(args.concurrency), "--timeout", str(args.timeout)]
            + (["--per-task", str(args.per_task)] if args.per_task else [])
            + (["--rdkit-env", args.rdkit_env] if args.rdkit_env else [])
            + (["--input", args.input] if args.input else []))
    print(f"\nexit codes: {codes}")
    tool_use_summary(args.name, args.label)
    verify = [sys.executable, str(ROOT / "scripts/verify_run.py"), args.name,
              f"{args.per_task}ppt", "--show", "1"]
    if set(args.branches) == set(BRANCHES) and not args.input:
        return subprocess.call(verify)
    return max(codes.values())


if __name__ == "__main__":
    sys.exit(main())
