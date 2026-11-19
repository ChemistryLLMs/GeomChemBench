#!/usr/bin/env python3
"""Run the benchmark through a chat harness with an optional `run_python` tool,
against a model served locally by vLLM.

Each question is one chat, in three conditions that differ only in the tool:

  none   no tool offered: the same harness, prompts and answer handling, so
         that none / bare / rdkit isolate the tool. (The ordinary single-call
         runs constrain every answer to a JSON object; comparing those with a
         tool run would partly measure the answer format.)
  bare   run_python with a standalone CPython 3.12, standard library only;
  rdkit  run_python with the same CPython plus RDKit 2026.03.5 -- the version
         that computed the answer key -- and its numpy/Pillow dependencies.

The tool description is the same in bare and rdkit and does not mention RDKit,
as in SI Section S9: the model has to find out what it can import. The system
prompt and question are those of the ordinary runs, followed in every
condition by the sentence S9's agent got ("Your final message must be the
JSON answer only."). Note that two tasks name RDKit in their own prompts --
tautomer set prediction (TSP: "the standard RDKit TautomerEnumerator rules")
and acidic-proton identification (AP: "as computed by RDKit") -- so on those
two the model's use of RDKit is not unprompted.

Turns. A turn on which the model may call the tool gets TOOL_TURN_TOKENS (or
the task's own answer budget, if larger), so it can write a real program in one
call; in `none` the single turn gets the same, so a direct answer is treated
alike in all three. The model may run up to 8 calls; then, or when the
conversation would no longer leave room for another turn, it is asked once for
its final JSON answer, with the task's answer budget (512; 4096 for tautomer
enumeration) and the tool switched off. Turns cut at the token limit, and calls
that then fail with a SyntaxError, are logged.

Every run_python call runs in a fresh bubblewrap jail (Sandbox below):

  * --unshare-all (no network, own PID/IPC/UTS/user namespaces),
    --die-with-parent, --disable-userns where bwrap has it;
  * nothing of the host file system is bound but the one Python environment
    (read-only, at /opt/python), the shared libraries its binaries link
    against (found with ldd, bound read-only file by file; a library ldd
    cannot find fails the check) and /etc/ld.so.cache -- no /usr/bin, no
    system Python or its site-packages, no shell, no $HOME, no repository, no
    model weights, no other users' homes;
  * $HOME (/home/sandbox) and /tmp, empty at the start of every call, are
    the only writable places: tmpfs of fixed size where bwrap has --size, and
    otherwise (bwrap 0.6.3 on the cluster) a fresh per-call directory on
    node-local disk, deleted after the call and watched for size -- an unsized
    tmpfs would be RAM charged to the job and could get vLLM killed; / and
    /dev, /dev/shm included, are read-only;
  * the environment is replaced, so API keys and HF_TOKEN stay outside;
  * python runs with -I and sets its own limits before the model's code runs:
    address space, CPU time, file size, and processes (RLIMIT_NPROC, which
    from Linux 5.14 counts per user namespace, so the jail's own processes and
    not the account's); the call is killed after 60 s of wall clock.

Everything else is the ordinary runner, as scripts/codex_harness.py uses it:
the client below replaces the API client, and the runner selects the
questions, parses and scores the final answer, keeps the one correction
request (here one more turn of the same conversation), caches every answer as
it arrives, runs questions concurrently and writes the usual result file,
which scripts/verify_run.py then checks. Per-question tool use goes to
results/<name>_<N>ppt_usage.jsonl next to the result file. "RDKit used" for a
question means at least one call that loaded rdkit.Chem from the environment,
exited 0 and calls an RDKit function in its code (see call_record).

Result names: <model>_tools_none, <model>_tools_bare and <model>_tools_rdkit.
The endpoint the runner hashes into its cache key is a tool-harness:// string
naming the condition, the environment and the sandbox limits, the server and
its tool-call parser, the caps and a hash of the tool protocol, so these runs
never share cached answers with the single-call runs or with each other.

Models of the fine-tune pairs (series ft_pair in cluster/trend_models.yaml,
cluster/vllm_tools.slurm) take their tool port, tool-call parser, chat-template
switches, answer budget and serving arguments from the registry
(model_defaults); the key then also names how a reasoning model's thinking is
handled and the tool job's own serving arguments. Neither field exists for the
Qwen3.5 models, whose keys are pinned by the tests. A fine-tune that has no
tool format, or that makes no tool call the server can read (smoke
--auto-only), runs its none condition only; bare and rdkit are recorded as
unsupported (results/<name>_tools_unsupported.json, mark-unsupported) and
count as done.

Usage (on a node where vLLM serves the model; cluster/vllm_tools_qwen35.slurm):
  python scripts/tool_harness.py probe --python-env ~/tool_envs/rdkit --expect rdkit
  python scripts/tool_harness.py smoke --model qwen35_9b --python-env ~/tool_envs/rdkit
  python scripts/tool_harness.py run --model qwen35_9b --condition rdkit
  python scripts/tool_harness.py run --model qwen35_9b --condition none --per-task 20
  python scripts/tool_harness.py port qwen35_9b      # the fixed port of its server
  python scripts/tool_harness.py done qwen35_9b 100  # exit 0 if all three runs are complete

An interrupted run resumes from its cache: run the same command again.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import fcntl
import functools
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
BRANCHES = ("tautomers", "chirality", "charges")
CONDITIONS = ("none", "bare", "rdkit")
TOOL_CONDITIONS = ("bare", "rdkit")
RDKIT_VERSION = "2026.03.5"
# The parser the Qwen3.5 model cards on Hugging Face give for vLLM; the chat
# template writes calls as <tool_call><function=...><parameter=...> XML.
DEFAULT_TOOL_PARSER = "qwen3_coder"

# One server per model, on a port of its own: the endpoint is part of the cache
# key, so a resubmitted job resumes only if it serves on the same URL. Outside
# the trend scripts' 18765-18999, so no tool run shares a single-call run's key.
PORTS = {
    "qwen35_0_8b": 19000,
    "qwen35_2b": 19001,
    "qwen35_4b": 19002,
    "qwen35_9b": 19003,
    "qwen35_27b": 19004,
    "qwen35_35b_a3b": 19005,
    "qwen35_122b_a10b": 19006,
}

# --------------------------------------------------------------------------
# The protocol. Everything here can change what the model does, so all of it
# is hashed into the cache key (PROTOCOL_HASH): reword a line and the next run
# asks again instead of reusing answers given to other words.
# --------------------------------------------------------------------------

MAX_TOOL_CALLS = 8
CALL_TIMEOUT = 60.0  # seconds of wall clock per run_python call
TOOL_TURN_TOKENS = 2048  # a turn that may call the tool: room for a real program
MEMORY_MB = 4096  # address space per call; numpy + RDKit need a few hundred MB
FILE_MB = 64      # largest file a call may write (stdout is capped separately)
NPROC = 32        # processes and threads inside one jail
TMP_MB, HOME_MB = 256, 64  # tmpfs sizes, where bwrap has --size
# Without --size: per-call directories on disk, killed past this much or this
# many entries (each file is capped at FILE_MB in either mode).
SCRATCH_MB, SCRATCH_FILES = 512, 10000
STDOUT_CAP = 4000  # bytes of stdout shown to the model (the head)
STDERR_CAP = 2000  # bytes of stderr shown to the model (the tail: the error is last)
# Served context of the tool runs. The single-call runs serve 8192 tokens; a
# conversation of eight calls with their outputs needs more, and Qwen3.5's
# native context is 262k, so the tool servers are started with this much.
MAX_CONTEXT = 32768
CONTEXT_MARGIN = 16    # as benchmark_client: what a token count may miss
MESSAGE_OVERHEAD = 16  # role markers and <tool_response> tags around a message
RESULT_RESERVE = 2048  # room kept for the results of a tool turn
MIN_RESULT_BYTES = 256  # the least a result is cut to when several must share room
COMPACT_BYTES = 200    # what an old result keeps when room has to be made

def tool_spec(timeout: float = CALL_TIMEOUT) -> dict:
    """Identical in bare and rdkit, and silent about RDKit: whether the model
    looks for a chemistry library, and finds one, is part of what is measured."""
    return {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Run Python 3 code in an isolated sandbox without network access; "
                "returns stdout and stderr. Each call starts a fresh interpreter, "
                "so nothing is kept between calls, and is stopped after "
                f"{timeout:g} seconds."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python source to run; print what you need to see.",
                    }
                },
                "required": ["code"],
            },
        },
    }


# The sentence S9's agent received after the question, word for word; sent in
# all three conditions.
PROMPT_SUFFIX = "\n\nYour final message must be the JSON answer only."
FINAL_ANSWER_REQUEST = (
    "The run_python budget for this question is used up. "
    "Reply now with your final answer: the JSON answer only."
)
SKIPPED_CALL = (
    f"Not run: the limit of {MAX_TOOL_CALLS} run_python calls for this question is reached."
)
CUT_NOTE = "\n[... output cut to fit the conversation]"

# Runs inside the jail before the model's code, and writes lines to a marker
# fd the host reads: "S" first, so a jail that never started is told apart from
# code that failed; "C" the moment rdkit.Chem has been imported -- at import
# time, so os._exit cannot hide it -- from the environment (a stub package in
# /tmp does not count) and in the original process (a forked child does not
# count); "M <json>" at exit, the non-stdlib modules imported. It sets the
# limits (soft = hard, so the code cannot raise them), reads the code from
# stdin and runs it as __main__ with a traceback that starts at the model's own
# line. The marker fd's number is not handed to the model's code.
BOOTSTRAP = r"""
import os, sys
_fd, _mem, _cpu, _fsize, _nproc = (int(_v) for _v in sys.argv[1:6])
_pid = os.getpid()
os.write(_fd, b"S\n")
import resource
for _lim, _val in ((resource.RLIMIT_AS, _mem), (resource.RLIMIT_FSIZE, _fsize),
                   (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NPROC, _nproc)):
    resource.setrlimit(_lim, (_val, _val))
resource.setrlimit(resource.RLIMIT_CPU, (_cpu, _cpu + 5))
_src = sys.stdin.read()
sys.stdin = open(os.devnull)
os.dup2(sys.stdin.fileno(), 0)
sys.argv = ["-c"]
class _ChemWatch:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name != "rdkit.Chem":
            return None
        for _finder in sys.meta_path:
            if _finder is _ChemWatch or not hasattr(_finder, "find_spec"):
                continue
            _spec = _finder.find_spec(name, path, target)
            if _spec is not None:
                break
        else:
            return None
        _exec = _spec.loader.exec_module
        def exec_module(module, _exec=_exec):
            _exec(module)
            _file = os.path.realpath(getattr(module, "__file__", None) or "")
            if os.getpid() == _pid and _file.startswith("/opt/python/"):
                os.write(_fd, b"C\n")
        _spec.loader.exec_module = exec_module
        return _spec
sys.meta_path.insert(0, _ChemWatch)
def _report(_fd=_fd, _sys=sys, _os=os, _pid=_pid):
    if _os.getpid() != _pid:
        return
    import json
    _names = {_n.partition(".")[0] for _n in list(_sys.modules)}
    _names -= set(_sys.stdlib_module_names) | set(_sys.builtin_module_names) | {"__main__"}
    try:
        _os.write(_fd, b"M " + json.dumps(sorted(_names)).encode() + b"\n")
    except OSError:
        pass
import atexit
atexit.register(_report)
import linecache
linecache.cache["<run_python>"] = (len(_src), None, _src.splitlines(True), "<run_python>")
_globals = {"__name__": "__main__", "__builtins__": __builtins__}
try:
    exec(compile(_src, "<run_python>", "exec"), _globals)
except SystemExit:
    raise
except BaseException as _exc:
    import traceback
    traceback.print_exception(type(_exc), _exc, _exc.__traceback__.tb_next)
    sys.exit(1)
"""

PROTOCOL_HASH = hashlib.sha256(json.dumps({
    "tool": tool_spec(), "suffix": PROMPT_SUFFIX, "final": FINAL_ANSWER_REQUEST,
    "skipped": SKIPPED_CALL, "cut": CUT_NOTE, "bootstrap": BOOTSTRAP,
    "caps": [STDOUT_CAP, STDERR_CAP, TOOL_TURN_TOKENS],
    "budget": [CONTEXT_MARGIN, MESSAGE_OVERHEAD, RESULT_RESERVE, MIN_RESULT_BYTES, COMPACT_BYTES],
    "result_format": 2,
}, sort_keys=True).encode()).hexdigest()[:12]

# Where the environment appears inside the jail (BOOTSTRAP checks the same
# prefix), and the jail's empty home.
MOUNT = "/opt/python"
JAIL_HOME = "/home/sandbox"
# The jail's whole environment. Replacing it, not filtering it, keeps
# OPENROUTER_API_KEY, HF_TOKEN and the Slurm variables out; one BLAS thread per
# call because 16 sandboxes share the job's CPUs.
JAIL_ENV = {
    "HOME": JAIL_HOME, "PATH": f"{MOUNT}/bin", "TMPDIR": "/tmp", "LANG": "C.UTF-8",
    "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
}


# --------------------------------------------------------------------------
# The sandbox
# --------------------------------------------------------------------------

class SandboxError(RuntimeError):
    """The jail itself failed (bwrap missing, no user namespaces, a missing library).

    Raised rather than shown to the model: an answer given after "bwrap: setting
    up uid map: Permission denied" measures the cluster, not the model. The
    runner retries the question and, failing that, writes an error row, which
    verify_run.py reports.
    """


@dataclass
class ToolRun:
    stdout: str
    stderr: str
    exit_status: int | None
    timed_out: bool
    seconds: float
    loaded: list[str] | None  # non-stdlib modules imported; None if not reported
    rdkit_chem: bool = False  # rdkit.Chem imported from the environment
    stdout_dropped: int = 0
    stderr_dropped: int = 0
    scratch_bytes: int | None = None  # left in the disk scratch directory
    scratch_exceeded: bool = False    # killed for writing past the scratch limit


_LDD_LINE = re.compile(r"^\s+(?:(\S+) => )?(/\S+) \(0x[0-9a-fA-F]+\)$")
_LDD_MISSING = re.compile(r"^\s+(\S+) => not found")


def shared_libraries(env_root: Path, allow_missing=()) -> list[str]:
    """System libraries the environment's binaries link against, by ldd.

    Bound into the jail file by file instead of binding /usr or /lib: a bound
    /usr brings /usr/bin/python3 and the system site-packages along, and with
    them whatever numpy or RDKit the node happens to have -- one
    `subprocess.run(["python3", ...])` away from the bare condition. Libraries
    inside the environment (libpython, rdkit.libs/, numpy.libs/) are found
    through RPATH $ORIGIN and come with the environment itself.

    A library ldd cannot find on this node raises SandboxError: the module
    needing it would fail in the jail only, and quietly. `allow_missing` names
    libraries that may be absent anyway -- RDKit's drawing code links X11
    client libraries a headless node may lack, and no task needs drawing --
    and is part of the cache key.
    """
    env_root = Path(env_root).resolve()
    elves: list[str] = []
    for path in sorted(env_root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        if not (path.parent.name == "bin" or path.name.endswith(".so") or ".so." in path.name):
            continue
        with open(path, "rb") as handle:
            if handle.read(4) == b"\x7fELF":
                elves.append(str(path))
    if not elves:
        raise SandboxError(f"no ELF binaries under {env_root}")
    ldd = shutil.which("ldd")
    if not ldd:
        raise SandboxError("ldd is needed to find the shared libraries the jail must hold")
    found: set[str] = set()
    missing: dict[str, set[str]] = {}
    for start in range(0, len(elves), 100):
        out = subprocess.run([ldd, *elves[start:start + 100]], capture_output=True, text=True,
                             env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}).stdout
        current = None
        for line in out.splitlines():
            if not line.startswith(("\t", " ")) and line.endswith(":"):
                current = line[:-1]  # the file whose dependencies follow
                continue
            gone = _LDD_MISSING.match(line)
            if gone:
                missing.setdefault(gone.group(1), set()).add(current or "?")
                continue
            match = _LDD_LINE.match(line)
            if not match:
                continue
            found.add(match.group(2))
            if match.group(1) and match.group(1).startswith("/"):
                found.add(match.group(1))  # the ELF interpreter, at the path the kernel opens
    unexpected = {lib: files for lib, files in missing.items() if lib not in set(allow_missing)}
    if unexpected:
        detail = "; ".join(f"{lib} (needed by {', '.join(sorted(files)[:2])})"
                           for lib, files in sorted(unexpected.items()))
        raise SandboxError(f"libraries not found on this node: {detail}")
    inside = str(env_root) + os.sep
    return sorted(p for p in found if not os.path.realpath(p).startswith(inside))


@functools.lru_cache(maxsize=None)
def bwrap_features(bwrap: str) -> frozenset:
    """The optional bwrap switches this binary knows (0.6.3 on the cluster)."""
    try:
        shown = subprocess.run([bwrap, "--help"], capture_output=True, text=True)
        help_text = shown.stdout + shown.stderr
    except OSError:
        return frozenset()
    return frozenset(opt for opt in ("--size", "--disable-userns") if opt in help_text)


def jail_command(env_root, libraries, bwrap="bwrap", ld_cache="/etc/ld.so.cache",
                 features=frozenset(), scratch=None) -> list[str]:
    """The bwrap invocation, up to (not including) the interpreter's argv.

    The jail's only writable places are /tmp and $HOME, empty at the start of
    every call: tmpfs of fixed size where bwrap has --size; otherwise
    `scratch`, a fresh per-call directory on disk holding tmp/ and home/, bound
    read-write -- an unsized tmpfs is RAM charged to the job's memory cgroup,
    and a call filling it could get vLLM killed. / and /dev, tmpfs bwrap leaves
    writable and unbounded, are remounted read-only, /dev/shm included.
    """
    cmd = [bwrap, "--unshare-all"]
    if "--disable-userns" in features:
        # It needs a user namespace of its own, which --unshare-all only tries for.
        cmd += ["--unshare-user", "--disable-userns"]
    cmd += ["--die-with-parent", "--new-session", "--ro-bind", str(env_root), MOUNT]
    for library in libraries:
        cmd += ["--ro-bind", library, library]
    if ld_cache and os.path.exists(ld_cache):
        cmd += ["--ro-bind", ld_cache, ld_cache]
    cmd += ["--proc", "/proc", "--dev", "/dev", "--remount-ro", "/dev"]
    if scratch is not None:
        cmd += ["--bind", f"{scratch}/tmp", "/tmp", "--bind", f"{scratch}/home", JAIL_HOME]
    elif "--size" in features:
        cmd += ["--size", str(TMP_MB << 20), "--tmpfs", "/tmp",
                "--size", str(HOME_MB << 20), "--tmpfs", JAIL_HOME]
    else:
        raise SandboxError("no --size in this bwrap and no scratch directory: "
                           "/tmp and $HOME would be unbounded RAM")
    return cmd + ["--remount-ro", "/", "--chdir", JAIL_HOME]


def _drain(stream, cap: int, keep: str, out: dict) -> None:
    """Read a pipe to its end, keeping `cap` bytes of its head or tail.

    Read to the end rather than stopped at the cap: a process blocked on a full
    pipe would otherwise run into the timeout, and a loop printing forever must
    not grow the harness's memory either.
    """
    kept, total = b"", 0
    for chunk in iter(lambda: stream.read(65536), b""):
        total += len(chunk)
        if keep == "head":
            if len(kept) < cap:
                kept += chunk[:cap - len(kept)]
        else:
            kept = (kept + chunk)[-cap:]
    out["data"], out["dropped"] = kept.decode("utf-8", "replace"), total - len(kept)


def scratch_root() -> Path:
    """Where per-call scratch directories go: node-local disk, the job's own
    temporary directory where Slurm gives one. TOOL_HARNESS_SCRATCH overrides."""
    base = (os.environ.get("TOOL_HARNESS_SCRATCH") or os.environ.get("SLURM_TMPDIR")
            or os.environ.get("TMPDIR") or "/tmp")
    return Path(base) / "tools_jail"


def _usage(root: Path) -> tuple[int, int]:
    """(bytes on disk, entries) under `root`; what cannot be read is skipped."""
    used = entries = 0
    for directory, dirs, files in os.walk(root):
        for name in dirs + files:
            entries += 1
            try:
                used += os.lstat(os.path.join(directory, name)).st_blocks * 512
            except OSError:
                pass
    return used, entries


def _remove(path: Path) -> None:
    """Delete a scratch directory even where the code took its own permissions
    away (chmod 0 on a directory): every directory is opened up again, top
    down -- we own them all -- before the tree is removed. Never raises: this
    runs in a finally, after the call's result is already decided."""
    stack = [str(path)]
    while stack:
        directory = stack.pop()
        try:
            os.chmod(directory, 0o700)
            with os.scandir(directory) as entries:
                stack.extend(e.path for e in entries if e.is_dir(follow_symlinks=False))
        except OSError:
            continue
    try:
        shutil.rmtree(path)
    except OSError as error:
        print(f"    [sandbox] could not remove {path}: {error}", file=sys.stderr)


class Sandbox:
    """Runs code in a fresh jail around one standalone Python environment.

    mode "tmpfs": /tmp and $HOME are tmpfs of fixed size (bwrap with --size).
    mode "disk": they are a fresh directory pair under scratch_root(), 0700,
    deleted after the call whatever its end; a watcher kills the call once it
    holds more than scratch_mb or SCRATCH_FILES entries there, and the bytes
    left are logged. The default is "tmpfs" where bwrap has --size;
    TOOL_HARNESS_SANDBOX_MODE=disk asks for disk anyway (it is in the cache key).
    """

    def __init__(self, env_root, bwrap: str | None = None, timeout: float = CALL_TIMEOUT,
                 memory_mb: int = MEMORY_MB, file_mb: int = FILE_MB, nproc: int = NPROC,
                 allow_missing=(), mode: str | None = None, scratch_mb: int = SCRATCH_MB):
        self.env_root = Path(env_root).expanduser().resolve()
        if not (self.env_root / "bin/python3").exists():
            raise SandboxError(f"{self.env_root}/bin/python3 not found")
        if (self.env_root / "pyvenv.cfg").exists():
            # A venv's interpreter is a link into a base installation elsewhere,
            # usually under $HOME, which the jail hides.
            raise SandboxError(f"{self.env_root} is a venv; give a standalone Python tree "
                               "(cluster/setup_tool_envs.sh makes them)")
        self.bwrap = shutil.which(bwrap or os.environ.get("TOOL_HARNESS_BWRAP") or "bwrap")
        if not self.bwrap:
            raise SandboxError("bubblewrap (bwrap) not found")
        self.features = bwrap_features(self.bwrap)
        self.mode = (mode or os.environ.get("TOOL_HARNESS_SANDBOX_MODE")
                     or ("tmpfs" if "--size" in self.features else "disk"))
        if self.mode not in ("tmpfs", "disk") or (self.mode == "tmpfs" and "--size" not in self.features):
            raise SandboxError(f"sandbox mode {self.mode!r} is not available with {self.bwrap}")
        self.timeout = timeout
        self.memory_mb = memory_mb
        self.file_mb = file_mb
        self.nproc = nproc
        self.scratch_mb = scratch_mb
        self.allow_missing = tuple(sorted(allow_missing))
        self.libraries = shared_libraries(self.env_root, self.allow_missing)

    @property
    def limits_label(self) -> str:
        """The limits a call runs under, for the cache key: they decide what code can do."""
        space = (f"tmpfs-sized{TMP_MB}/{HOME_MB}" if self.mode == "tmpfs"
                 else f"disk-scratch{self.scratch_mb}")
        label = (f"mem{self.memory_mb},cpu{self.timeout:g},file{self.file_mb},"
                 f"nproc{self.nproc},{space}")
        if "--disable-userns" in self.features:
            label += ",no-userns"
        if self.allow_missing:
            label += ",missing:" + "+".join(self.allow_missing)
        return label

    def command(self, marker_fd: int, scratch: Path | None = None) -> list[str]:
        return jail_command(self.env_root, self.libraries, self.bwrap,
                            features=self.features, scratch=scratch) + [
            f"{MOUNT}/bin/python3", "-I", "-B", "-u", "-X", "utf8", "-c", BOOTSTRAP,
            str(marker_fd), str(self.memory_mb << 20), str(int(self.timeout)),
            str(self.file_mb << 20), str(self.nproc),
        ]

    def _new_scratch(self) -> Path:
        """A fresh, empty tmp/ + home/ pair that no other call ever sees."""
        root = scratch_root()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        scratch = root / uuid.uuid4().hex
        scratch.mkdir(mode=0o700)  # fails rather than reuse an existing directory
        for part in ("tmp", "home"):
            (scratch / part).mkdir(mode=0o700)
        return scratch

    def _watch(self, proc, scratch: Path, stop: threading.Event, out: dict) -> None:
        cap = self.scratch_mb << 20
        while not stop.wait(0.25):
            used, entries = _usage(scratch)
            if used > cap or entries > SCRATCH_FILES:
                out["exceeded"] = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                return

    def run(self, code: str) -> ToolRun:
        scratch = self._new_scratch() if self.mode == "disk" else None
        try:
            return self._run(code, scratch)
        finally:
            if scratch is not None:
                _remove(scratch)

    def _run(self, code: str, scratch: Path | None) -> ToolRun:
        marker_r, marker_w = os.pipe()
        started = time.time()
        try:
            proc = subprocess.Popen(
                self.command(marker_w, scratch), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, pass_fds=(marker_w,), env=JAIL_ENV,
                start_new_session=True,
            )
        except OSError as error:
            os.close(marker_r)
            os.close(marker_w)
            raise SandboxError(f"cannot start bwrap: {error}") from error
        os.close(marker_w)
        streams = {"stdout": {}, "stderr": {}}
        threads = [
            threading.Thread(target=_drain, args=(proc.stdout, STDOUT_CAP, "head", streams["stdout"])),
            threading.Thread(target=_drain, args=(proc.stderr, STDERR_CAP, "tail", streams["stderr"])),
        ]
        stop, watched = threading.Event(), {"exceeded": False}
        if scratch is not None:
            threads.append(threading.Thread(target=self._watch, args=(proc, scratch, stop, watched)))
        for thread in threads:
            thread.start()
        try:
            proc.stdin.write(code.encode("utf-8", "replace"))
            proc.stdin.close()
        except BrokenPipeError:
            pass  # the jail died before reading; reported below
        timed_out = False
        try:
            proc.wait(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGKILL)  # --die-with-parent takes the jail along
            proc.wait()
        stop.set()
        for thread in threads:
            thread.join()
        fcntl.fcntl(marker_r, fcntl.F_SETFL, os.O_NONBLOCK)
        try:
            marker = os.read(marker_r, 1 << 16)
        except BlockingIOError:
            marker = b""
        os.close(marker_r)
        stdout, stderr = streams["stdout"], streams["stderr"]
        lines = marker.split(b"\n")
        if lines[0] != b"S":
            raise SandboxError(f"the jail did not start (exit {proc.returncode}): "
                               f"{stderr.get('data', '')[-500:]}")
        loaded = None
        for line in lines:
            if line.startswith(b"M "):
                try:
                    loaded = json.loads(line[2:])
                except ValueError:
                    pass
        killed = timed_out or watched["exceeded"]
        return ToolRun(
            stdout=stdout["data"], stderr=stderr["data"],
            exit_status=None if killed else proc.returncode, timed_out=timed_out,
            seconds=time.time() - started, loaded=loaded, rdkit_chem=b"C" in lines,
            stdout_dropped=stdout["dropped"], stderr_dropped=stderr["dropped"],
            scratch_bytes=_usage(scratch)[0] if scratch is not None else None,
            scratch_exceeded=watched["exceeded"],
        )


def format_result(run: ToolRun, timeout: float = CALL_TIMEOUT) -> str:
    """What the model reads back: exit status, stdout's head, stderr's tail."""
    if run.timed_out:
        status = f"killed after {timeout:g} s (time limit)"
    elif run.scratch_exceeded:
        status = "killed: the files it wrote exceeded the space limit"
    else:
        status = str(run.exit_status)
    stdout = run.stdout or "(empty)"
    if run.stdout_dropped:
        stdout += f"\n[... {run.stdout_dropped} more bytes not shown]"
    stderr = run.stderr or "(empty)"
    if run.stderr_dropped:
        stderr = f"[... {run.stderr_dropped} earlier bytes not shown]\n" + stderr
    return f"exit status: {status}\nstdout:\n{stdout}\nstderr:\n{stderr}"


# --------------------------------------------------------------------------
# What a call tried: read off its code
# --------------------------------------------------------------------------

_RDKIT = re.compile(r"\brdkit\b", re.IGNORECASE)
_PIP = re.compile(r"\bpip3?\b[^\n]{0,40}\binstall\b|\bensurepip\b|\bconda\s+install\b"
                  r"|\buv\s+(?:pip|add)\b|\bmamba\s+install\b", re.IGNORECASE)
_IMPORT_LINE = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", re.MULTILINE)
# RDKit calls that do no chemistry: logging switches and the version string.
# A call to one of these alone does not make RDKit "applied".
NON_CHEMISTRY = {"DisableLog", "EnableLog", "logger", "LogToPythonStderr", "LogToCppStreams",
                 "LogToPythonLogger", "WrapLogs", "rdkitVersion", "boostVersion"}


def _parse(code: str):
    try:
        return ast.parse(code)
    except (SyntaxError, ValueError):
        return None


def imported_modules(code: str, tree=None) -> set[str]:
    """Top-level names the code imports, including __import__/import_module calls.

    Parsed with ast; code that does not parse (a model's half-finished line) is
    scanned line by line instead, so its import attempt still counts.
    """
    tree = tree if tree is not None else _parse(code)
    names: set[str] = set()
    if tree is None:
        for match in _IMPORT_LINE.finditer(code):
            names.add((match.group(1) or match.group(2)).split(".")[0])
        return names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and _dynamic_import(node):
            names.add(_dynamic_import(node).split(".")[0])
    return names


def _dynamic_import(call: ast.Call) -> str | None:
    """The module name of `__import__("x")` / `importlib.import_module("x")`."""
    func = call.func
    called = func.id if isinstance(func, ast.Name) else \
        func.attr if isinstance(func, ast.Attribute) else None
    if called in ("__import__", "import_module") and call.args \
            and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
        return call.args[0].value
    return None


def _root(node) -> str | None:
    """`Chem` for Chem.rdMolDescriptors.CalcNumRings: the name an attribute chain starts at."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _last(node) -> str | None:
    return node.attr if isinstance(node, ast.Attribute) else \
        node.id if isinstance(node, ast.Name) else None


def calls_rdkit(tree) -> bool:
    """Whether the code calls an RDKit function or method.

    Names bound to RDKit: what `import rdkit...` / `from rdkit... import ...`
    binds, `x = importlib.import_module("rdkit...")`, and plain aliases of
    those (`AC = Chem.AllChem`). A call through one of them counts --
    Chem.MolFromSmiles(s), AllChem.ComputeGasteigerCharges(m),
    rdMolStandardize.TautomerEnumerator() -- and so does an RDKit function
    handed to another call (`map(Chem.MolFromSmiles, smiles)`); calls on the
    molecules they return are then implied. After `from rdkit... import *`, a
    call to a name the code neither defines nor gets from builtins counts.
    Logging switches and version strings do not: `from rdkit import Chem;
    print("ok")` checks that RDKit is there, it does not apply it.
    """
    if tree is None:
        return False
    bound: set[str] = set()
    star = False
    defined: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                (bound if alias.name.split(".")[0] == "rdkit" else defined).add(name)
        elif isinstance(node, ast.ImportFrom):
            from_rdkit = node.level == 0 and (node.module or "").split(".")[0] == "rdkit"
            for alias in node.names:
                if alias.name == "*":
                    star = star or from_rdkit
                else:
                    (bound if from_rdkit else defined).add(alias.asname or alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined.add(node.id)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
    changed = True
    while changed:  # aliases of aliases
        changed = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            value = node.value
            rdkit_value = (isinstance(value, ast.Call) and _dynamic_import(value)
                           and _dynamic_import(value).split(".")[0] == "rdkit") \
                or (isinstance(value, (ast.Name, ast.Attribute)) and _root(value) in bound)
            for target in node.targets:
                if rdkit_value and isinstance(target, ast.Name) and target.id not in bound:
                    bound.add(target.id)
                    changed = True

    def chemistry(func) -> bool:
        last = _last(func)
        return bool(last) and last not in NON_CHEMISTRY and not last.startswith("__")

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if _root(func) in bound and isinstance(func, ast.Attribute) and chemistry(func):
            return True
        if isinstance(func, ast.Name) and func.id in bound and chemistry(func):
            return True  # from rdkit.Chem import MolFromSmiles; MolFromSmiles(s)
        if star and isinstance(func, ast.Name) and func.id not in defined \
                and not hasattr(builtins, func.id) and chemistry(func):
            return True
        for arg in list(node.args) + [kw.value for kw in node.keywords]:
            if isinstance(arg, ast.Attribute) and _root(arg) in bound and chemistry(arg):
                return True
    return False


def analyse_code(code: str) -> dict:
    """rdkit imported / mentioned / called, other third-party imports, package installs."""
    tree = _parse(code)
    modules = imported_modules(code, tree)
    third_party = sorted(m for m in modules if m and not m.startswith("__")
                         and m not in sys.stdlib_module_names)
    return {
        "rdkit_import": "rdkit" in modules,
        "rdkit_mention": bool(_RDKIT.search(code)),
        "rdkit_call": calls_rdkit(tree),
        "syntax_error": tree is None,
        "imports": [m for m in third_party if m != "rdkit"],
        "pip": bool(_PIP.search(code)),
    }


def call_record(code: str, run: ToolRun, turn_truncated: bool = False) -> dict:
    """One call as the usage log keeps it.

    rdkit_loaded: rdkit.Chem was imported from the environment, in the call's
    own process, and the call exited 0. rdkit_applied: rdkit_loaded, and the
    code calls an RDKit function (calls_rdkit) -- what "RDKit used" counts.
    RDKit run in a child process of the call is not seen; the code still
    counts as mentioning it. turn_truncated: the turn that wrote this call
    ended at its token limit; with a SyntaxError that usually means the code
    was cut off.
    """
    ok = run.exit_status == 0 and not run.timed_out and not run.scratch_exceeded
    info = analyse_code(code)
    loaded = run.rdkit_chem and ok
    return {
        "code": code[:4000],
        "exit_status": run.exit_status,
        "timed_out": run.timed_out,
        "scratch_exceeded": run.scratch_exceeded,
        "scratch_bytes": run.scratch_bytes,
        "seconds": round(run.seconds, 2),
        "loaded": run.loaded,
        **info,
        "rdkit_imported": run.rdkit_chem,
        "rdkit_loaded": loaded,
        "rdkit_applied": loaded and info["rdkit_call"],
        "failed": not ok,
        "malformed": None,
        "turn_truncated": turn_truncated,
        "truncated_syntax_error": turn_truncated and info["syntax_error"],
        "result_cut": False,
        "stdout": run.stdout[:500],
        "stderr": run.stderr[-500:],
    }


def malformed_record(name, arguments, problem: str, turn_truncated: bool = False) -> dict:
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {
        "code": None, "arguments": str(text)[:2000], "name": name,
        "exit_status": None, "timed_out": False, "scratch_exceeded": False,
        "scratch_bytes": None, "seconds": 0.0, "loaded": None,
        "rdkit_import": False, "rdkit_mention": bool(_RDKIT.search(str(text))),
        "rdkit_call": False, "syntax_error": False, "imports": [], "pip": False,
        "rdkit_imported": False, "rdkit_loaded": False, "rdkit_applied": False,
        "failed": True, "malformed": problem, "turn_truncated": turn_truncated,
        "truncated_syntax_error": False, "result_cut": False, "stdout": "", "stderr": "",
    }


def echoed_arguments(arguments) -> str:
    """A call's arguments as they go back into the conversation.

    vLLM decodes them into a mapping to render the chat template, so arguments
    that are not a JSON object would turn the next request into a 400. Those
    are wrapped, the model's text intact, under an "arguments" key.
    """
    try:
        if isinstance(json.loads(arguments), dict):
            return arguments
    except (TypeError, ValueError):
        pass
    return json.dumps({"arguments": arguments if isinstance(arguments, str) else str(arguments)})


def parse_tool_arguments(name, arguments) -> tuple[str | None, str | None]:
    """(code, None) for a well-formed run_python call, else (None, problem)."""
    if name != "run_python":
        return None, f"unknown tool {name!r}; the only tool is run_python"
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
    except ValueError:
        return None, 'arguments are not valid JSON; call run_python with {"code": "<python source>"}'
    if not isinstance(args, dict) or not isinstance(args.get("code"), str):
        return None, 'run_python takes one argument, "code", holding the Python source'
    if not args["code"].strip():
        return None, "the code is empty"
    return args["code"], None


def summarize_calls(calls: list[dict]) -> dict:
    """Per-question counts for the usage log. "RDKit used" is at least one
    applied call; loaded calls (imported, exit 0) are counted too."""
    imports = Counter(m for call in calls for m in call["imports"])
    return {
        "n_calls": len(calls),
        "n_rdkit_calls": sum(call["rdkit_import"] or call["rdkit_mention"] for call in calls),
        "n_rdkit_import": sum(call["rdkit_import"] for call in calls),
        "n_rdkit_loaded": sum(call["rdkit_loaded"] for call in calls),
        "n_rdkit_applied": sum(call["rdkit_applied"] for call in calls),
        "n_failed": sum(call["failed"] for call in calls),
        "n_malformed": sum(bool(call["malformed"]) for call in calls),
        "n_timeouts": sum(call["timed_out"] for call in calls),
        "n_scratch_exceeded": sum(call["scratch_exceeded"] for call in calls),
        "max_scratch_bytes": max((call["scratch_bytes"] or 0 for call in calls), default=0),
        "n_syntax_errors": sum(call["syntax_error"] for call in calls),
        "n_truncated_syntax_errors": sum(call["truncated_syntax_error"] for call in calls),
        "n_results_cut": sum(call["result_cut"] for call in calls),
        "pip_attempts": sum(call["pip"] for call in calls),
        "other_imports": dict(sorted(imports.items())),
        "rdkit_loaded_any": any(call["rdkit_loaded"] for call in calls),
        "rdkit_used": any(call["rdkit_applied"] for call in calls),
    }


# --------------------------------------------------------------------------
# One question's conversation
# --------------------------------------------------------------------------

# Tool-call markup left in the text: the server's tool parser did not read the
# model's call (or the turn was cut mid-call). Counted, because a parser that
# fits the model badly would otherwise look like a model that never calls.
_TOOL_MARKUP = re.compile(r"<tool_call>|<function=|\"name\"\s*:\s*\"run_python\"")


def _message_text(message) -> str:
    from benchmark_parsing import final_json_payload

    content = message.content
    if not content:  # as benchmark_client: an answer left in the reasoning field
        thinking = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
        if isinstance(thinking, str):
            content = final_json_payload(thinking)
    return content.strip() if content else ""


def _cut(text: str, max_bytes: int) -> str:
    """At most `max_bytes` bytes -- and so at most that many tokens, since a
    byte-level BPE token holds at least one byte."""
    keep = max(0, max_bytes - len(CUT_NOTE.encode()))
    return text.encode("utf-8")[:keep].decode("utf-8", "ignore") + CUT_NOTE


class ToolSession:
    """Turns until the model answers in text, then -- if a cap ended them -- one
    request for the final answer with the tool switched off.

    `chat(**kwargs)` is an OpenAI-compatible chat.completions.create;
    `execute(code)` returns a ToolRun; `count_tokens(text)` counts as the server
    does; `tools` is None in the `none` condition. The caps: MAX_TOOL_CALLS
    executed calls, and a context check before every tool turn -- the
    conversation so far (as the server counted it) must leave room for the
    turn, the results it may produce and the final answer. The results of one
    turn are cut, if need be, so that together they fit that reserve; so the
    final-answer request is always sent with its full budget. That check is
    also what stops a model that loops: its conversation grows until it no
    longer fits.
    """

    def __init__(self, chat, execute, count_tokens, *, model, messages, max_tokens,
                 tools=None, temperature=0.0, max_calls=MAX_TOOL_CALLS,
                 max_context=MAX_CONTEXT, call_timeout=CALL_TIMEOUT,
                 tool_tokens=TOOL_TURN_TOKENS, chat_template_kwargs=None, json_mode=True):
        self.chat = chat
        self.execute = execute
        self.count_tokens = count_tokens
        self.model = model
        self.messages = list(messages)
        self.max_tokens = max_tokens  # the task's answer budget
        # A turn that may call the tool, or (none) the turn that answers.
        self.turn_tokens = max(tool_tokens, max_tokens)
        self.tools = tools
        self.temperature = temperature
        self.max_calls = max_calls
        self.max_context = max_context
        self.call_timeout = call_timeout
        self.chat_template_kwargs = chat_template_kwargs
        self.json_mode = json_mode
        self.calls: list[dict] = []
        self.skipped_calls = 0
        self.turns = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.max_prompt_tokens = 0
        self.known: int | None = None  # conversation tokens, as of the last response
        self.pending = 0               # tokens appended since
        self._sent = 0                 # messages the last request carried
        self._final_tokens: int | None = None
        self.cap_hit: str | None = None
        self.final_request = False
        self.compacted = False
        self.unparsed_tool_call = False
        self.finish_reasons: list[str | None] = []
        self.last_budget: int | None = None

    def room(self) -> int:
        if self.known is None:
            return self.max_context
        return self.max_context - self.known - self.pending - CONTEXT_MARGIN

    def final_request_tokens(self) -> int:
        if self._final_tokens is None:
            self._final_tokens = self.count_tokens(FINAL_ANSWER_REQUEST) + MESSAGE_OVERHEAD
        return self._final_tokens

    def turn_need(self) -> int:
        """Room a tool turn needs: itself, its results, the final request and answer."""
        return self.turn_tokens + RESULT_RESERVE + self.final_request_tokens() + self.max_tokens

    def _append(self, message: dict) -> None:
        self.messages.append(message)
        content = message.get("content") or ""
        self.pending += (self.count_tokens(content) if content else 0) + MESSAGE_OVERHEAD

    def _request(self, budget: int, answer_only: bool):
        from benchmark_client import EmptyResponseError

        kwargs = dict(model=self.model, messages=self.messages, max_tokens=budget,
                      temperature=self.temperature)
        if self.tools:
            kwargs["tools"] = self.tools
            kwargs["tool_choice"] = "none" if answer_only else "auto"
        if answer_only and self.json_mode:
            # The runners ask for a JSON object on every request; here only
            # where the tool is off, because on a tool turn the grammar would
            # forbid the call itself -- and in `none` on the same turns as in
            # bare and rdkit, so the three handle answers alike. Never for a
            # model whose single-call run goes without one (json_mode).
            kwargs["response_format"] = {"type": "json_object"}
        if self.chat_template_kwargs:
            kwargs["extra_body"] = {"chat_template_kwargs": self.chat_template_kwargs}
        self.last_budget = budget
        self._sent = len(self.messages)
        response = self.chat(**kwargs)
        if not getattr(response, "choices", None):
            raise EmptyResponseError(f"model {self.model!r} returned no choices")
        self.turns += 1
        usage = getattr(response, "usage", None)
        prompt = getattr(usage, "prompt_tokens", None) or 0
        completion = getattr(usage, "completion_tokens", None) or 0
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.max_prompt_tokens = max(self.max_prompt_tokens, prompt)
        if usage is not None:
            self.known, self.pending = prompt + completion, 0
        choice = response.choices[0]
        finish = getattr(choice, "finish_reason", None)
        self.finish_reasons.append(finish)
        return choice.message, finish

    def _run_tool(self, tool_call, truncated: bool) -> tuple[str, int | None]:
        """The result text, and the index of its record in self.calls."""
        if len(self.calls) >= self.max_calls:
            self.skipped_calls += 1
            return SKIPPED_CALL, None
        function = tool_call.function
        code, problem = parse_tool_arguments(function.name, function.arguments)
        if problem:
            self.calls.append(malformed_record(function.name, function.arguments, problem,
                                               truncated))
            return f"Error: {problem}", len(self.calls) - 1
        run = self.execute(code)
        self.calls.append(call_record(code, run, truncated))
        return format_result(run, self.call_timeout), len(self.calls) - 1

    def _add_results(self, tool_calls, truncated: bool) -> None:
        """Run a turn's calls, and fit their results into what the turn reserved."""
        results = [self._run_tool(call, truncated) for call in tool_calls]
        room = (self.room() - self.final_request_tokens() - self.max_tokens
                - MESSAGE_OVERHEAD * len(tool_calls))
        share = max(MIN_RESULT_BYTES, room // max(1, len(tool_calls)))
        for call, (text, index) in zip(tool_calls, results):
            if len(text.encode("utf-8")) > share and self.count_tokens(text) > share:
                text = _cut(text, share)
                if index is not None:
                    self.calls[index]["result_cut"] = True
            self._append({"role": "tool", "tool_call_id": call.id, "content": text})

    def run(self) -> str:
        while True:
            if self.tools and len(self.calls) >= self.max_calls:
                self.cap_hit = "calls"
                break
            if self.known is not None and self.room() < self.turn_need():
                self.cap_hit = "context"
                break
            message, finish = self._request(self.turn_tokens, answer_only=False)
            tool_calls = list(getattr(message, "tool_calls", None) or [])
            if not tool_calls:
                content = _message_text(message)
                self.unparsed_tool_call = self.unparsed_tool_call or bool(_TOOL_MARKUP.search(content))
                self.messages.append({"role": "assistant", "content": content})
                return content
            self.messages.append({
                "role": "assistant", "content": message.content or "",
                "tool_calls": [{"id": call.id, "type": "function",
                                "function": {"name": call.function.name,
                                             "arguments": echoed_arguments(call.function.arguments)}}
                               for call in tool_calls],
            })
            self._add_results(tool_calls, truncated=finish == "length")
        return self.final_answer()

    def final_answer(self) -> str:
        self.final_request = True
        self._append({"role": "user", "content": FINAL_ANSWER_REQUEST})
        return self.answer_only(self.max_tokens)

    def _compact(self, needed: int) -> None:
        """Cut old tool results, oldest first, until `needed` tokens are free.

        A fallback: the reserve taken before each tool turn normally leaves
        room. A correction comes on top of a full conversation, though, and an
        answer is never given up while there is something to shorten.
        """
        for index, message in enumerate(self.messages):
            if self.room() >= needed:
                return
            content = message.get("content") or ""
            if message.get("role") != "tool" or len(content.encode("utf-8")) <= COMPACT_BYTES + 64:
                continue
            short = _cut(content, COMPACT_BYTES + len(CUT_NOTE.encode()))
            freed = self.count_tokens(content) - self.count_tokens(short)
            message["content"] = short
            self.compacted = True
            if index < self._sent:
                self.known -= freed
            else:
                self.pending -= freed

    def answer_only(self, max_tokens: int) -> str:
        """One turn with the tool switched off: the final answer or the correction."""
        from benchmark_client import ContextOverflowError

        if self.room() < max_tokens:
            self._compact(max_tokens)
        budget = min(max_tokens, self.room())
        if budget < 1:
            raise ContextOverflowError(f"no room for an answer in {self.max_context} tokens")
        message, _finish = self._request(budget, answer_only=True)
        content = _message_text(message)
        self.messages.append({"role": "assistant", "content": content})
        return content

    def stats(self) -> dict:
        return {
            "turns": self.turns, "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "max_prompt_tokens": self.max_prompt_tokens,
            "cap_hit": self.cap_hit, "final_request": self.final_request,
            "compacted": self.compacted, "skipped_calls": self.skipped_calls,
            "unparsed_tool_call": self.unparsed_tool_call,
            "finish_reasons": self.finish_reasons,
            "n_length_turns": self.finish_reasons.count("length"),
            **summarize_calls(self.calls), "calls": self.calls,
        }


# --------------------------------------------------------------------------
# The client the runner talks to
# --------------------------------------------------------------------------

@dataclass
class HarnessConfig:
    """Settings the client reads from TOOL_HARNESS_CONFIG (set by `run`)."""

    condition: str
    server: str
    python_env: str = ""
    env_label: str = "none"  # e.g. python3.12.13+rdkit2026.03.5, from the probe
    limits: str = "none"     # Sandbox.limits_label, from the probe
    usage_log: str | None = None
    tool_parser: str = DEFAULT_TOOL_PARSER
    max_calls: int = MAX_TOOL_CALLS
    max_context: int = MAX_CONTEXT
    call_timeout: float = CALL_TIMEOUT
    memory_mb: int = MEMORY_MB
    allow_missing: list = field(default_factory=list)
    chat_template_kwargs: dict = field(default_factory=lambda: {"enable_thinking": False})
    bwrap: str | None = None
    # Fine-tune pairs only, so absent -- and out of the key -- for Qwen3.5:
    # how a reasoning model's thinking is handled (the vLLM reasoning parser,
    # or "in-content" where none fits), the tool job's own serving arguments
    # (a tokenizer mode, a tool chat template), and the runner's answer budget,
    # which the runner hashes itself.
    reasoning: str | None = None
    serving: str | None = None
    max_tokens: int | None = None
    # Fine-tune pairs only: a question whose every attempt the server answers
    # with an error (vLLM's internlm tool parser raises on a malformed call) is
    # the model's malformed output -- scored as an unreadable answer and logged
    # as a server_error -- not an API error that keeps the run from completing.
    server_errors_as_answers: bool = False
    # As the model's single-call run (conf/model json_mode): false only where
    # no structured-output backend takes the tokenizer (Intern-S1-mini's).
    json_mode: bool = True

    @classmethod
    def from_env(cls) -> HarnessConfig:
        return cls(**json.loads(os.environ["TOOL_HARNESS_CONFIG"]))

    def key(self) -> str:
        """The endpoint the runner hashes into its cache key.

        Everything that can change an answer: the condition, the environment
        and the limits it runs under, the server and how it parses tool calls,
        the caps, the chat-template switches and the protocol hash. Numbers are
        written canonically (60 and 60.0 alike). Not the environment's path or
        the bwrap binary.
        """
        fields = {
            "env": self.env_label, "limits": self.limits, "server": self.server,
            "parser": self.tool_parser, "max_calls": int(self.max_calls),
            "max_context": int(self.max_context), "call_timeout": f"{float(self.call_timeout):g}",
            "chat": json.dumps(self.chat_template_kwargs, sort_keys=True),
        }
        if self.reasoning:
            fields["reasoning"] = self.reasoning
        if self.serving:
            fields["serving"] = self.serving
        if self.server_errors_as_answers:
            fields["server_errors"] = "unreadable"
        if not self.json_mode:
            fields["json_mode"] = "off"
        fields["protocol"] = PROTOCOL_HASH
        return f"tool-harness://{self.condition}?{urlencode(fields)}"


class ToolClient:
    """Drop-in for benchmark_client.TaskClient that answers through the harness.

    The runner's per-model options are accepted whether or not it passes them:
    merge_system_into_user is honoured (a chat-template property; false for
    Qwen3.5), max_context is ignored -- the harness keeps its own context cap,
    and leaving the attribute unset keeps the runner from recording a per-row
    budget -- and anything else is ignored.
    """

    def __init__(self, api_key, base_url, system_prompts, default_system,
                 correction_formats=None, timeout=60.0, reasoning_enabled=None,
                 merge_system_into_user=False, max_context=None, *, config=None,
                 chat=None, sandbox=None, count_tokens=None, **_unused):
        try:
            import httpx
        except ImportError:  # openai >= 3 ships the same API as httpx2
            import httpx2 as httpx

        self.system_prompts = system_prompts
        self.default_system = default_system
        self.correction_formats = correction_formats or {}
        self.merge_system_into_user = bool(merge_system_into_user)
        self.max_context = None
        self.config = config or HarnessConfig.from_env()
        self.key = self.config.key()
        if base_url and base_url != self.key:
            print(f"    [harness] warning: the runner hashes {base_url!r}, not this run's key")
        self.lock = threading.Lock()
        self._local = threading.local()
        # Straight to the local server: an ambient proxy has answered requests
        # to private addresses with 502 before (CHEMBENCH_KEEP_PROXY is set).
        self._http = httpx.Client(timeout=timeout, trust_env=False)
        if chat is None:
            from openai import OpenAI

            client = OpenAI(api_key=api_key or "local", base_url=self.config.server,
                            timeout=timeout, http_client=self._http)
            chat = client.chat.completions.create
        self.chat = chat
        tools_on = self.config.condition != "none"
        self.tools = [tool_spec(self.config.call_timeout)] if tools_on else None
        if tools_on and sandbox is None:
            sandbox = Sandbox(self.config.python_env, bwrap=self.config.bwrap,
                              timeout=self.config.call_timeout, memory_mb=self.config.memory_mb,
                              allow_missing=self.config.allow_missing)
        self.sandbox = sandbox
        self._count_tokens = count_tokens
        self._server_root = self.config.server.rstrip("/").removesuffix("/v1")
        self._warned = False
        self._model = None

    def count_tokens(self, text: str, model: str | None = None) -> int:
        """Tokens of `text` by the server's tokenizer; bytes if it cannot say."""
        if self._count_tokens is not None:
            return self._count_tokens(text)
        try:
            response = self._http.post(f"{self._server_root}/tokenize", json={
                "model": model or self._model, "prompt": text, "add_special_tokens": False})
            response.raise_for_status()
            return int(response.json()["count"])
        except Exception as error:  # noqa: BLE001 -- any failure: the safe upper bound
            if not self._warned:
                self._warned = True
                print(f"    [context] /tokenize unavailable ({error}); counting bytes instead")
            return len(text.encode("utf-8"))

    def messages(self, prompt: str, task: str | None) -> list[dict]:
        system = self.system_prompts.get(task) if task else None
        system = system if system is not None else self.default_system
        user = prompt + PROMPT_SUFFIX
        if self.merge_system_into_user:
            return [{"role": "user", "content": f"{system}\n\n{user}"}]
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _log(self, row: dict) -> None:
        if not self.config.usage_log:
            return
        with self.lock, open(self.config.usage_log, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _session(self, model, messages, max_tokens, temperature) -> ToolSession:
        self._model = model
        return ToolSession(
            self.chat, self.sandbox.run if self.sandbox else None,
            lambda text: self.count_tokens(text, model),
            model=model, messages=messages, max_tokens=max_tokens, tools=self.tools,
            temperature=temperature, max_calls=self.config.max_calls,
            max_context=self.config.max_context, call_timeout=self.config.call_timeout,
            chat_template_kwargs=self.config.chat_template_kwargs, json_mode=self.config.json_mode,
        )

    def call_model(self, model, prompt, max_tokens=512, temperature=0.0,
                   json_mode=False, task=None) -> str:
        """One question: the harness loop. json_mode is not sent on tool turns."""
        session = self._session(model, self.messages(prompt, task), max_tokens, temperature)
        started, failed = time.time(), None
        self._local.session = None
        try:
            answer = session.run()
        except Exception as error:
            failed = f"{type(error).__name__}: {error}"[:500]
            raise
        finally:
            self._log({
                "kind": "session", "task": task,
                # The question itself is the prompt, so this hash ties the row to
                # its sample (sha1 of the sample's "input"), as in codex_harness.
                "prompt_sha1": hashlib.sha1(prompt.encode()).hexdigest(),
                "harness": self.key, "condition": self.config.condition,
                "time": round(time.time(), 1), "seconds": round(time.time() - started, 1),
                "max_tokens": max_tokens, "failed": failed, **session.stats(),
            })
        self._local.session = (prompt, session)
        return answer

    def last_max_tokens(self) -> int | None:
        stored = getattr(self._local, "session", None)
        return stored[1].last_budget if stored else None

    def call_with_retry(self, model, prompt, max_tokens=512, temperature=0.0,
                        retries=3, backoff=5.0, json_mode=False, task=None):
        """As TaskClient.call_with_retry: a failed session is run again from the start."""
        from benchmark_client import is_retryable

        for attempt in range(retries):
            try:
                return self.call_model(model, prompt, max_tokens, temperature, json_mode, task)
            except Exception as error:  # noqa: BLE001 -- the same policy as TaskClient
                if not is_retryable(error):
                    print(f"    [failed, not retryable] {type(error).__name__}: {error}")
                    return None
                if attempt < retries - 1:
                    print(f"    [retry {attempt + 1}/{retries}] {str(error)[:200]}")
                    time.sleep(backoff * (attempt + 1))
                else:
                    print(f"    [failed] {str(error)[:200]}")
                    status = getattr(error, "status_code", None)
                    if self.config.server_errors_as_answers and status is not None and status >= 500:
                        self._log({
                            "kind": "server_error", "task": task,
                            "prompt_sha1": hashlib.sha1(prompt.encode()).hexdigest(),
                            "harness": self.key, "condition": self.config.condition,
                            "time": round(time.time(), 1), "status": status,
                            "failed": f"{type(error).__name__}: {error}"[:500],
                        })
                        return ""  # scored as an unreadable answer
                    return None

    def correction_request(self, model, original_prompt, bad_response, task,
                           max_tokens=512, temperature=0.0):
        """The runner's one correction request, as one more turn of the same chat.

        The wording is the runner's; the question is already in the
        conversation, and so is everything the tool returned, which a fresh
        session would have to compute again. The tool stays switched off.
        """
        from benchmark_client import is_retryable

        stored = getattr(self._local, "session", None)
        expected = self.correction_formats.get(task, "valid JSON")
        if not stored or stored[0] != original_prompt:  # not this thread's last question
            prompt = (f"{original_prompt}\n\n[Note: your previous response could not be parsed: "
                      f"{bad_response!r}]\nRespond ONLY with valid JSON in exactly this format: "
                      f"{expected}")
            return self.call_with_retry(model, prompt, max_tokens, temperature, task=task)
        session = stored[1]
        note = (f"[Note: your previous response could not be parsed: {bad_response!r}]\n"
                f"Respond ONLY with valid JSON in exactly this format: {expected}")
        session._append({"role": "user", "content": note})
        base = len(session.messages)
        retries = 3
        for attempt in range(retries):
            del session.messages[base:]  # nothing of a failed attempt stays in the chat
            started, failed, answer, retry = time.time(), None, None, False
            turns, completion = session.turns, session.completion_tokens
            try:
                answer = session.answer_only(max_tokens)
            except Exception as error:  # noqa: BLE001 -- the same policy as call_with_retry
                failed = f"{type(error).__name__}: {error}"[:500]
                retry = is_retryable(error) and attempt < retries - 1
            self._log({
                "kind": "correction", "task": task,
                "prompt_sha1": hashlib.sha1(original_prompt.encode()).hexdigest(),
                "harness": self.key, "condition": self.config.condition,
                "time": round(time.time(), 1), "seconds": round(time.time() - started, 1),
                "max_tokens": max_tokens, "turns": session.turns - turns,
                "completion_tokens": session.completion_tokens - completion,
                "length": session.finish_reasons[-1:] == ["length"] and failed is None,
                "compacted": session.compacted, "failed": failed,
            })
            if failed is None:
                return answer
            if not retry:
                # None, as an exhausted retry in TaskClient: the runner keeps the
                # first answer, scored as unreadable.
                print(f"    [correction failed] {failed[:200]}")
                return None
            print(f"    [correction retry {attempt + 1}/{retries}] {failed[:200]}")
            time.sleep(5.0 * (attempt + 1))
        return None


# --------------------------------------------------------------------------
# Checks: the jail (probe) and the server's tool calling (smoke)
# --------------------------------------------------------------------------

PROBE_CODE = r"""
import glob, json, os, resource, socket, sys
out = {"python": sys.version.split()[0], "executable": sys.executable, "sys_path": sys.path,
       "home": os.environ.get("HOME"), "cwd": os.getcwd(), "env": sorted(os.environ)}
out["home_listing"] = sorted(os.listdir(out["home"]))
out["tmp_listing"] = sorted(os.listdir("/tmp"))
out["root_listing"] = sorted(os.listdir("/"))
out["homes"] = sorted(os.listdir(os.path.dirname(out["home"])))
out["visible"] = [p for p in FORBIDDEN if os.path.exists(p)]
out["other_pythons"] = sorted(set(sum((glob.glob(p) for p in (
    "/usr/bin/python*", "/bin/python*", "/usr/local/bin/python*", "/usr/lib*/python*",
    "/usr/local/lib*/python*", "/lib*/python*")), [])))
out["shell"] = [p for p in ("/bin/sh", "/usr/bin/sh", "/bin/bash") if os.path.exists(p)]
out["writable"] = []
for path in ("/probe", "/usr/probe", "/dev/probe", "/dev/shm/probe", "/opt/python/probe"):
    try:
        open(path, "w").close()
        out["writable"].append(path)
    except OSError:
        pass
out["nproc"] = resource.getrlimit(resource.RLIMIT_NPROC)[0]
out["tmpfs_mb"] = {p: os.statvfs(p).f_blocks * os.statvfs(p).f_frsize >> 20
                   for p in ("/tmp", os.environ["HOME"])}
out["scratch_writable"] = []
for path in ("/tmp/probe", os.environ["HOME"] + "/probe"):
    try:
        open(path, "w").write("x")
        os.remove(path)
        out["scratch_writable"].append(path)
    except OSError:
        pass
for name in ("rdkit", "numpy"):
    try:
        out[name] = getattr(__import__(name), "__version__", "?")
    except Exception as error:
        out[name] = None
        out[name + "_error"] = f"{type(error).__name__}: {error}"
if out["rdkit"]:
    # Real chemistry, one call per task family: canonical SMILES, Gasteiger
    # charges, CIP labels, tautomer enumeration.
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, rdCIPLabeler
        from rdkit.Chem.MolStandardize import rdMolStandardize
        chem = {"canonical": Chem.MolToSmiles(Chem.MolFromSmiles("OCC"))}
        mol = Chem.MolFromSmiles("CCO")
        AllChem.ComputeGasteigerCharges(mol)
        chem["gasteiger_O"] = round(mol.GetAtomWithIdx(2).GetDoubleProp("_GasteigerCharge"), 4)
        ala = Chem.MolFromSmiles("C[C@H](N)C(=O)O")
        rdCIPLabeler.AssignCIPLabels(ala)
        chem["cip"] = ala.GetAtomWithIdx(1).GetProp("_CIPCode")
        enumerator = rdMolStandardize.TautomerEnumerator()
        chem["tautomers"] = sorted(Chem.MolToSmiles(t)
                                   for t in enumerator.Enumerate(Chem.MolFromSmiles("Oc1ccccn1")))
        out["chemistry"] = chem
    except Exception as error:
        out["chemistry"] = {"error": f"{type(error).__name__}: {error}"}
try:
    socket.create_connection(("1.1.1.1", 53), timeout=3).close()
    out["network"] = "open"
except OSError as error:
    out["network"] = f"blocked ({type(error).__name__})"
print(json.dumps(out))
"""
# What RDKit 2026.03.5 gives for the probe's molecules.
EXPECTED_CHEMISTRY = {
    "canonical": "CCO", "cip": "S",
    "tautomers": ["O=C1CC=CC=N1", "O=c1cccc[nH]1", "Oc1ccccn1"],
}


def forbidden_paths(env_root: Path) -> list[str]:
    """Host paths that must not exist inside the jail."""
    home = Path.home()
    models = Path(os.environ.get("CHEMBENCH_MODELS", "~/models")).expanduser()
    paths = {str(ROOT), str(ROOT / "Branches/tautomers/benchmark/benchmark.json"),
             str(home), str(models), str(env_root), str(scratch_root()), "/root", "/s/ls4"}
    return sorted(paths)


def probe(env_root, expect: str | None = None, bwrap: str | None = None,
          allow_missing=()) -> tuple[dict, list[str]]:
    """Run PROBE_CODE in the jail; return its report and the failed checks."""
    try:
        sandbox = Sandbox(env_root, bwrap=bwrap, allow_missing=allow_missing)
        code = f"FORBIDDEN = {forbidden_paths(sandbox.env_root)!r}\n" + PROBE_CODE
        run = sandbox.run(code)
    except SandboxError as error:
        return {}, [str(error)]
    if run.exit_status != 0:
        return {"stderr": run.stderr}, [f"probe exited {run.exit_status}: {run.stderr[-500:]}"]
    report = json.loads(run.stdout)
    report["libraries"] = sandbox.libraries
    report["limits"] = sandbox.limits_label
    report["rdkit_chem_reported"] = run.rdkit_chem
    problems = []
    if report["home_listing"]:
        problems.append(f"$HOME is not empty: {report['home_listing']}")
    if report["tmp_listing"]:
        problems.append(f"/tmp is not empty: {report['tmp_listing']}")
    if report["homes"] != [Path(JAIL_HOME).name]:
        problems.append(f"other home directories visible: {report['homes']}")
    if report["visible"]:
        problems.append(f"host paths visible in the jail: {report['visible']}")
    if report["other_pythons"]:
        problems.append(f"another Python is visible: {report['other_pythons']}")
    if report["shell"]:
        problems.append(f"a shell is visible: {report['shell']}")
    if report["writable"]:
        problems.append(f"writable outside /tmp and $HOME: {report['writable']}")
    if len(report["scratch_writable"]) != 2:
        problems.append(f"/tmp and $HOME are not both writable: {report['scratch_writable']}")
    if report["nproc"] != sandbox.nproc:
        problems.append(f"RLIMIT_NPROC is {report['nproc']}, not {sandbox.nproc}")
    if sandbox.mode == "tmpfs" and report["tmpfs_mb"].get("/tmp") != TMP_MB:
        problems.append(f"/tmp is not {TMP_MB} MiB: {report['tmpfs_mb']}")
    if not report["network"].startswith("blocked"):
        problems.append("the network is reachable")
    outside = [p for p in report["sys_path"] if not p.startswith(MOUNT)]
    if outside:
        problems.append(f"sys.path reaches outside the environment: {outside}")
    if expect == "bare" and (report["rdkit"] or report["numpy"]):
        problems.append(f"bare environment imports rdkit={report['rdkit']} numpy={report['numpy']}")
    if expect == "bare" and run.rdkit_chem:
        problems.append("bare environment reported rdkit.Chem")
    if expect == "rdkit":
        if report["rdkit"] != RDKIT_VERSION:
            problems.append(f"rdkit {report['rdkit']!r} instead of {RDKIT_VERSION}: "
                            f"{report.get('rdkit_error', '')}")
        chem = report.get("chemistry", {})
        wrong = {k: chem.get(k) for k, v in EXPECTED_CHEMISTRY.items() if chem.get(k) != v}
        if wrong or not (chem.get("gasteiger_O") or 0) < 0:
            problems.append(f"RDKit chemistry in the jail is off: {chem}")
        if not run.rdkit_chem:
            problems.append("rdkit.Chem was imported but the jail did not report it")
    return report, problems


def env_label(report: dict) -> str:
    label = f"python{report['python']}"
    return label + (f"+rdkit{report['rdkit']}" if report.get("rdkit") else "")


def smoke(args) -> int:
    """One real tool round trip through the server, before anything is scored.

    Hard failures: the server refuses a request with tools; the model writes
    tool-call markup the server's parser does not turn into a call (wrong
    --tool-call-parser); a turn with tool_choice "none" plus a JSON response
    format is refused. A model that simply answers without calling the tool is
    retried once with tool_choice "required", so that the round trip itself --
    call, jail, result, answer -- is still exercised.
    """
    try:
        import httpx
    except ImportError:  # openai >= 3 ships the same API as httpx2
        import httpx2 as httpx
    from openai import OpenAI

    sys.path.insert(0, str(ROOT / "Branches"))
    allow = [lib for lib in (args.allow_missing or "").split(",") if lib]
    report, problems = probe(args.python_env, bwrap=args.bwrap, allow_missing=allow)
    if problems:
        print("Jail check failed:\n  " + "\n  ".join(problems))
        return 1
    sandbox = Sandbox(args.python_env, bwrap=args.bwrap, allow_missing=allow)
    http = httpx.Client(timeout=300, trust_env=False)
    client = OpenAI(api_key="local", base_url=args.server, timeout=300, http_client=http)
    if args.chat_template_kwargs is not None:  # the fine-tune pairs' tool jobs pass the registry's
        kwargs = json.loads(args.chat_template_kwargs) or None
    else:
        kwargs = {"enable_thinking": False} if args.thinking_off else None
    question = ("Use the run_python tool to compute the sum of the squares of the integers "
                'from 1 to 20, then reply with JSON only: {"answer": <number>}.')
    messages = [{"role": "user", "content": question}]
    json_mode = model_defaults(args.model)["json_mode"]

    def session_for(chat):
        return ToolSession(chat, sandbox.run, lambda text: len(text.encode()), model=args.model,
                           messages=messages, max_tokens=args.max_tokens or 512,
                           tools=[tool_spec()], max_calls=2, chat_template_kwargs=kwargs,
                           json_mode=json_mode)

    session = session_for(client.chat.completions.create)
    answer = session.run()
    print(f"auto: {len(session.calls)} call(s); answer {answer[:200]!r}")
    # Markup with no parsed call at all means the parser does not fit. Markup left
    # in a later message after a call that did parse is the model's own garbling
    # (Qwen3.5-0.8B wraps its final JSON in <tool_call> tags): logged per question
    # as unparsed_tool_call, not a reason to stop.
    if session.unparsed_tool_call and not session.calls:
        print("Tool-call markup in the text but no parsed call: the --tool-call-parser does "
              "not fit this model")
        # The whole turn, so that the verdict can be checked against what the model wrote.
        print(f"the model's turn: {answer!r}")
        return UNSUPPORTED if args.auto_only else 1
    if args.auto_only and not session.calls:
        # A fine-tune: whether it calls the tool by itself is the question.
        # tool_choice=required would make the server write the call for it.
        session = session_for(client.chat.completions.create)
        session.messages[-1:] = [{"role": "user", "content": (
            "You have a run_python tool. Call it with code that prints 20 * 21 * 41 // 6, "
            'then reply with JSON only: {"answer": <number>}.')}]
        answer = session.run()
        print(f"auto, second prompt: {len(session.calls)} call(s); answer {answer[:200]!r}")
        if not session.calls:
            print("No parsed tool call under tool_choice=auto: tools unsupported for this model")
            print(f"the model's turn: {answer!r}")
            return UNSUPPORTED
    if session.unparsed_tool_call:
        print("Warning: the parser read the call, but a later message still holds tool-call "
              "markup (the model's own formatting, counted per question)")
    if not session.calls:
        print("The model answered without the tool; repeating with tool_choice=required")

        def required(**request):
            if request.get("tool_choice") == "auto":
                request["tool_choice"] = "required"
            return client.chat.completions.create(**request)

        session = session_for(required)
        answer = session.run()
        print(f"required: {len(session.calls)} call(s); answer {answer[:200]!r}")
        if not session.calls:
            print("No tool call even with tool_choice=required")
            return 1
    call = session.calls[0]
    print(f"code: {call['code']!r}\nexit {call['exit_status']}, stdout {call['stdout']!r}")
    if "2870" not in answer:
        print("warning: the final answer does not contain 2870")
    session._append({"role": "user", "content": "Repeat your answer as JSON only."})
    final = session.answer_only(128)
    print(f"answer-only turn (tool_choice none{', json_object' if json_mode else ''}): "
          f"{final[:200]!r}")
    print(f"Smoke test passed ({env_label(report)}, {report['limits']}, "
          f"{len(sandbox.libraries)} system libraries)")
    return 0


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------

def run_name(model: str, condition: str) -> str:
    return f"{model}_tools_{condition}"


def ensure_model_config(name: str, served: str) -> None:
    for branch in BRANCHES:
        path = ROOT / f"Branches/{branch}/benchmark/conf/model/{name}.yaml"
        if not path.exists():
            path.write_text(f"name: {served}\nname_safe: {name}\n")


UNSUPPORTED = 3  # smoke --auto-only: the model makes no tool call the parser can read
DEFAULT_ALLOW_MISSING = "libXext.so.6,libXrender.so.1"  # as the job scripts (GPU nodes lack them)


@functools.lru_cache(maxsize=None)
def registry_entry(model: str) -> dict | None:
    """The model's entry in cluster/trend_models.yaml, or None."""
    try:
        sys.path.insert(0, str(ROOT / "cluster"))
        import trend_config

        return trend_config.load_registry().get(model)
    except Exception:  # noqa: BLE001
        # A Qwen3.5 model has the harness's own defaults, exactly what its job
        # passes. Any other model's settings live only in the registry: fail
        # closed rather than run it -- or key it -- with the wrong ones.
        if model in PORTS:
            return None
        raise


def trend_config_module():
    sys.path.insert(0, str(ROOT / "cluster"))
    import trend_config

    return trend_config


def model_defaults(model: str) -> dict:
    """What a tool run of this model uses unless told otherwise.

    The Qwen3.5 models: the harness's constants (their PORTS, qwen3_coder, 32768,
    thinking off) -- exactly what their queued jobs pass. A fine-tune-pair
    model: its registry fields (cluster/trend_config.py tool_settings), so that
    `done` and the pipeline compute the same key as its job.
    """
    entry = registry_entry(model)
    if model in PORTS or entry is None or entry["tool_port"] is None:
        return {
            "port": PORTS.get(model), "parser": DEFAULT_TOOL_PARSER, "max_context": MAX_CONTEXT,
            "chat_template_kwargs": (entry or {}).get("chat_template_kwargs",
                                                      {"enable_thinking": False}),
            "max_tokens": None, "reasoning": None, "serving": None, "unsupported": None,
            "role": None, "server_errors_as_answers": False, "json_mode": True,
        }
    reasoning = entry["reasoning_parser"] or ("in-content" if entry["reasoning"] else None)
    return {
        "port": entry["tool_port"], "parser": entry["tool_parser"] or "none",
        "max_context": entry["tool_max_model_len"],
        "chat_template_kwargs": entry["chat_template_kwargs"],
        "max_tokens": entry["max_tokens"], "reasoning": reasoning,
        # By content: the whole server argument list and every template or
        # plugin it names (trend_config.tool_settings).
        "serving": trend_config_module().tool_settings(entry)["serving"],
        "unsupported": entry["tools_unsupported"], "role": entry["role"],
        "server_errors_as_answers": True, "json_mode": single_call_json_mode(model),
    }


@functools.lru_cache(maxsize=None)
def single_call_json_mode(model: str) -> bool:
    """Whether the model's single-call run asks for a JSON object: its
    conf/model json_mode (benchmark_runner.json_constrained), the same in every
    branch."""
    from omegaconf import OmegaConf

    values = set()
    for branch in BRANCHES:
        path = ROOT / f"Branches/{branch}/benchmark/conf/model/{model}.yaml"
        if path.exists():
            values.add(OmegaConf.load(path).get("json_mode") is not False)
    if len(values) > 1:
        sys.exit(f"{model}: conf/model json_mode differs between the branches")
    return values != {False}


def default_server(model: str) -> str:
    port = model_defaults(model)["port"]
    if port is None:
        sys.exit(f"{model}: no tool port (PORTS or the registry's tool_port); give --server")
    return f"http://127.0.0.1:{port}/v1"


def unsupported_path(branch: str, model: str) -> Path:
    return ROOT / f"Branches/{branch}/benchmark/results/{model}_tools_unsupported.json"


def unsupported_reason(model: str) -> str | None:
    """Why bare/rdkit do not run for this model: the registry's reason, or the
    one its job recorded when the smoke test found no tool call it could read."""
    reason = model_defaults(model)["unsupported"]
    if reason:
        return reason
    for branch in BRANCHES:
        path = unsupported_path(branch, model)
        if path.exists():
            return json.loads(path.read_text())["reason"]
    return None


def mark_unsupported(model: str, reason: str, source: str) -> None:
    """Record, beside the results, that bare and rdkit cannot run for this model."""
    record = {"model": model, "conditions": list(TOOL_CONDITIONS), "reason": reason,
              "source": source, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    for branch in BRANCHES:
        path = unsupported_path(branch, model)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1) + "\n")


def build_config(args, condition: str) -> tuple[HarnessConfig | None, list[str]]:
    """The run's settings; for a tool condition the jail is probed for them."""
    defaults = model_defaults(args.model)
    kwargs = (json.loads(args.chat_template_kwargs) if args.chat_template_kwargs is not None
              else defaults["chat_template_kwargs"])
    allow = DEFAULT_ALLOW_MISSING if args.allow_missing is None else args.allow_missing
    config = HarnessConfig(
        condition=condition, server=args.server or default_server(args.model),
        tool_parser=args.tool_parser or defaults["parser"], max_calls=args.max_calls,
        max_context=args.max_context or defaults["max_context"], call_timeout=args.call_timeout,
        chat_template_kwargs=kwargs,
        allow_missing=sorted(lib for lib in allow.split(",") if lib),
        bwrap=args.bwrap, reasoning=defaults["reasoning"], serving=defaults["serving"],
        max_tokens=args.max_tokens or defaults["max_tokens"],
        server_errors_as_answers=defaults["server_errors_as_answers"],
        json_mode=defaults["json_mode"],
    )
    if condition == "none":
        return config, []
    env = getattr(args, "python_env", None) or f"{args.envs}/{condition}"
    config.python_env = str(Path(env).expanduser())
    report, problems = probe(config.python_env, expect=condition, bwrap=args.bwrap,
                             allow_missing=config.allow_missing)
    if problems:
        return None, problems
    config.env_label, config.limits = env_label(report), report["limits"]
    return config, []


@functools.lru_cache(maxsize=None)
def _runner_module(branch: str):
    import importlib.util

    path = ROOT / f"Branches/{branch}/benchmark/run_benchmark.py"
    spec = importlib.util.spec_from_file_location(f"_tool_runner_{branch}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runner_fingerprint(branch: str, name: str, base_url: str, max_tokens: int | None = None):
    """sample -> the inference fingerprint the runner gives it at this endpoint.

    Computed by the runner's own build_inference_config, from conf/run.yaml and
    conf/model/<name>.yaml as Hydra composes them for a run that overrides
    nothing that enters the key but, where given, the answer budget
    (max_tokens=..., a reasoning model's). How a result row, or a cache row, is
    tied to the harness key it was answered under.
    """
    from benchmark_cache import inference_fingerprint
    from omegaconf import OmegaConf

    bench = ROOT / f"Branches/{branch}/benchmark"
    cfg = OmegaConf.load(bench / "conf/run.yaml")
    for key in ("defaults", "hydra"):
        if key in cfg:
            del cfg[key]
    cfg.model = OmegaConf.load(bench / f"conf/model/{name}.yaml")
    cfg.api = {"base_url": base_url}
    if max_tokens:
        cfg.max_tokens = int(max_tokens)
    config = _runner_module(branch).build_inference_config(cfg, base_url)
    model = str(cfg.model.name)
    return lambda sample: inference_fingerprint(sample, model, config)


def run_branch(branch: str, args, config: HarnessConfig) -> int:
    import runpy

    bench_dir = ROOT / f"Branches/{branch}/benchmark"
    os.chdir(bench_dir)
    sys.path.insert(0, str(ROOT / "Branches"))
    # As codex_harness: the runner does `from benchmark_client import
    # TaskClient`, so replacing the class in that module first makes it build
    # this client; running the file as __main__ lets Hydra find conf/ beside it.
    import benchmark_client
    benchmark_client.TaskClient = ToolClient

    output = f"results/{args.name}_{args.per_task}ppt.json"
    config.usage_log = str(bench_dir / f"results/{args.name}_{args.per_task}ppt_usage.jsonl")
    os.environ["TOOL_HARNESS_CONFIG"] = json.dumps(asdict(config))
    sys.argv = [
        str(bench_dir / "run_benchmark.py"), f"model={args.name}",
        f"limit_per_task={args.per_task}", f"concurrency={args.concurrency}",
        f"timeout={args.timeout}", "delay=0", f"output={output}",
    ]
    if config.max_tokens:  # a reasoning model's budget; never set for Qwen3.5
        sys.argv.append(f"max_tokens={config.max_tokens}")
    try:
        runpy.run_path(str(bench_dir / "run_benchmark.py"), run_name="__main__")
    except SystemExit as exc:  # the runner exits 2 when some questions failed
        return int(exc.code or 0)
    return 0


def read_usage(path: Path, key: str | None = None) -> dict[tuple, dict]:
    """(task, prompt_sha1) -> the question's last successful session, with its
    corrections folded in. Rows of another harness key (another config) are
    skipped when `key` is given."""
    merged: dict[tuple, dict] = {}
    if not path.exists():
        return merged
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if key and row.get("harness") != key or row.get("failed"):
            continue
        ident = (row.get("task"), row.get("prompt_sha1"))
        if row.get("kind") == "correction":
            if ident in merged:
                session = merged[ident]
                session["correction_turns"] = session.get("correction_turns", 0) + row["turns"]
                session["completion_tokens"] = (session.get("completion_tokens", 0)
                                                + row.get("completion_tokens", 0))
                session["n_length_turns"] = session.get("n_length_turns", 0) + bool(row.get("length"))
        else:
            merged[ident] = dict(row)
    return merged


def usage_keys(path: Path) -> list[str]:
    """The harness keys a usage log holds, the most recent last."""
    keys: dict[str, None] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                key = json.loads(line).get("harness")
            except ValueError:
                continue
            if key:
                keys.pop(key, None)
                keys[key] = None
    return list(keys)


def tool_use_summary(name: str, per_task: int, key: str | None = None) -> None:
    print(f"\n=== Tool use: {name} ===")
    for branch in BRANCHES:
        rows = read_usage(ROOT / f"Branches/{branch}/benchmark/results/{name}_{per_task}ppt_usage.jsonl",
                          key)
        by_task: dict[str, list[dict]] = {}
        for row in rows.values():
            by_task.setdefault(row["task"], []).append(row)
        for task, task_rows in by_task.items():
            n = len(task_rows)

            def total(field):
                return sum(row.get(field, 0) or 0 for row in task_rows)

            print(f"  {task:26} q={n:4}  with a call {sum(r['n_calls'] > 0 for r in task_rows):4}"
                  f"  calls/q {total('n_calls') / n:4.1f}"
                  f"  RDKit used {sum(r['rdkit_used'] for r in task_rows):4}"
                  f"  loaded {sum(r.get('rdkit_loaded_any', False) for r in task_rows):4}"
                  f"  rdkit calls {total('n_rdkit_calls'):4}"
                  f"  failed {total('n_failed'):4}"
                  f"  pip {total('pip_attempts'):3}"
                  f"  cap hit {sum(bool(r['cap_hit']) for r in task_rows):3}"
                  f"  cut turns {total('n_length_turns'):3}"
                  f"  cut-off SyntaxError {total('n_truncated_syntax_errors'):3}"
                  f"  unparsed {sum(r['unparsed_tool_call'] for r in task_rows):3}")
        imports = Counter()
        for row in rows.values():
            imports.update(row.get("other_imports", {}))
        if imports:
            print(f"  {branch}: other imports {dict(imports.most_common(8))}")


def run(args) -> int:
    args.name = run_name(args.model, args.condition)
    args.server = args.server or default_server(args.model)
    if args.condition in TOOL_CONDITIONS and not args.branch and unsupported_reason(args.model):
        print(f"{args.model}: tools unsupported ({unsupported_reason(args.model)}); "
              f"no {args.condition} run")
        return 0
    if args.branch:
        config = HarnessConfig(**json.loads(os.environ["TOOL_HARNESS_PARENT_CONFIG"]))
        return run_branch(args.branch, args, config)

    # The jail is checked once per run, on the node that runs it: a node
    # without bwrap or user namespaces, or an environment that is not what the
    # condition says, stops here rather than after an hour of error rows.
    config, problems = build_config(args, args.condition)
    if problems:
        print("Jail check failed:\n  " + "\n  ".join(problems))
        return 1
    print(f"{args.name}: {config.env_label}, limits {config.limits}")
    print(f"Endpoint key: {config.key()}")
    ensure_model_config(args.name, args.served_name or args.model)

    env = dict(os.environ)
    env["TOOL_HARNESS_PARENT_CONFIG"] = json.dumps(asdict(config))
    env.setdefault("OPENROUTER_API_KEY", "local")  # the runner insists on a key
    # Not an endpoint the runner calls -- the client calls config.server -- but
    # the string it hashes into the cache key.
    env["OPENROUTER_BASE_URL"] = config.key()
    env["CHEMBENCH_KEEP_PROXY"] = "1"
    codes = {}
    for branch in args.branches:
        print(f"\n=== {branch} ===", flush=True)
        codes[branch] = subprocess.call(
            [sys.executable, __file__, *sys.argv[1:], "--branch", branch], env=env)
    print(f"\nexit codes: {codes}")
    tool_use_summary(args.name, args.per_task, config.key())
    sys.stdout.flush()  # before the checker writes to the same stream
    if set(args.branches) == set(BRANCHES):
        budget = ["--max-tokens", str(config.max_tokens)] if config.max_tokens else []
        # A fine-tune's empty answers are a finding, not a broken setup.
        if model_defaults(args.model)["role"] == "ft":
            budget.append("--empty-warn-only")
        return subprocess.call([sys.executable, str(ROOT / "scripts/verify_run.py"), args.name,
                                f"{args.per_task}ppt", "--show", "1", *budget])
    return max(codes.values())


def done(args) -> int:
    """Exit 0 if every condition is complete, passes run_sweep's checks, and was
    answered under the key a run with these settings would use now."""
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "Branches"))
    import run_sweep
    from benchmark_runner import select_samples

    unsupported = unsupported_reason(args.model)
    for condition in CONDITIONS:
        if condition in TOOL_CONDITIONS and unsupported:
            continue  # recorded as unsupported: counts as done
        config, problems = build_config(args, condition)
        if problems:
            print(f"{condition}: jail check failed ({problems[0]})")
            return 1
        name, key = run_name(args.model, condition), config.key()
        for branch in BRANCHES:
            if not run_sweep.load_summary(branch, name, args.limit):
                print(f"{name} {branch}: not complete")
                return 1
            bench = ROOT / f"Branches/{branch}/benchmark"
            rows = json.loads((bench / f"results/{name}_{args.limit}ppt.json").read_text())["results"]
            samples = {s["sample_id"]: s for s in select_samples(
                json.loads((bench / "benchmark.json").read_text()), None, args.limit, None)}
            fingerprint = runner_fingerprint(branch, name, key, config.max_tokens)
            stale = sum(row.get("inference_fingerprint") != fingerprint(samples[row["sample_id"]])
                        for row in rows)
            if stale:
                print(f"{name} {branch}: {stale} rows were answered under another key")
                return 1
    return 0


def add_run_options(parser) -> None:
    parser.add_argument("--server", help="default http://127.0.0.1:<PORTS[model]>/v1")
    parser.add_argument("--envs", default="~/tool_envs",
                        help="directory holding the bare and rdkit environments")
    # Defaults: the model's (model_defaults) -- for Qwen3.5 the values below.
    parser.add_argument("--tool-parser",
                        help=f"the server's --tool-call-parser (part of the cache key; {DEFAULT_TOOL_PARSER})")
    parser.add_argument("--max-calls", type=int, default=MAX_TOOL_CALLS)
    parser.add_argument("--max-context", type=int,
                        help=f"the server's --max-model-len ({MAX_CONTEXT})")
    parser.add_argument("--call-timeout", type=float, default=CALL_TIMEOUT)
    parser.add_argument("--chat-template-kwargs", help='JSON ({"enable_thinking": false})')
    parser.add_argument("--max-tokens", type=int,
                        help="the runner's answer budget, for a reasoning model (default: none)")
    parser.add_argument("--allow-missing",
                        help=f"comma-separated libraries the environment may lack ({DEFAULT_ALLOW_MISSING})")
    parser.add_argument("--bwrap", help="bubblewrap binary (default: bwrap on PATH)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", allow_abbrev=False, help="score one model in one condition")
    p_run.add_argument("--model", required=True, help="name_safe, also the served model name")
    p_run.add_argument("--served-name", help="if the server names the model otherwise")
    p_run.add_argument("--condition", required=True, choices=CONDITIONS)
    p_run.add_argument("--python-env", help="standalone Python tree (default <envs>/<condition>)")
    p_run.add_argument("--per-task", type=int, default=100)
    p_run.add_argument("--concurrency", type=int, default=16,
                       help="questions at once; vLLM batches, the jails share the CPUs")
    p_run.add_argument("--timeout", type=float, default=900, help="seconds per chat request")
    p_run.add_argument("--branches", nargs="+", default=list(BRANCHES), choices=BRANCHES)
    p_run.add_argument("--branch", help=argparse.SUPPRESS)  # internal: one sub-benchmark
    add_run_options(p_run)

    p_probe = sub.add_parser("probe", help="check the jail around one environment")
    p_probe.add_argument("--python-env", required=True)
    p_probe.add_argument("--expect", choices=TOOL_CONDITIONS)
    p_probe.add_argument("--allow-missing", default="")
    p_probe.add_argument("--bwrap")

    p_smoke = sub.add_parser("smoke", help="one tool round trip through the server")
    p_smoke.add_argument("--model", required=True)
    p_smoke.add_argument("--python-env", required=True)
    p_smoke.add_argument("--server")
    p_smoke.add_argument("--allow-missing", default="")
    p_smoke.add_argument("--bwrap")
    p_smoke.add_argument("--thinking-on", dest="thinking_off", action="store_false")
    p_smoke.add_argument("--chat-template-kwargs", help="JSON; default: thinking off")
    p_smoke.add_argument("--max-tokens", type=int, help="the turn budget's floor (default 512)")
    p_smoke.add_argument("--auto-only", action="store_true",
                         help=f"a fine-tune: exit {UNSUPPORTED} if it makes no tool call by itself")

    p_port = sub.add_parser("port", help="the tool port of a model (the Qwen3.5 ones, without one)")
    p_port.add_argument("model", nargs="?")

    p_mark = sub.add_parser("mark-unsupported", help="record that bare/rdkit cannot run")
    p_mark.add_argument("model")
    p_mark.add_argument("--reason", required=True)
    p_mark.add_argument("--source", default="smoke")

    p_done = sub.add_parser("done", help="exit 0 if all three conditions are complete")
    p_done.add_argument("model")
    p_done.add_argument("limit", type=int)
    add_run_options(p_done)

    args = ap.parse_args()
    if args.command == "port":
        if not args.model:  # the Qwen3.5 tool runs (submit_tools_qwen35.sh --all)
            print("\n".join(f"{name} {port}" for name, port in PORTS.items()))
            return 0
        port = model_defaults(args.model)["port"]
        if port is None:
            print(f"{args.model}: no tool runs", file=sys.stderr)
            return 1
        print(port)
        return 0
    if args.command == "mark-unsupported":
        mark_unsupported(args.model, args.reason, args.source)
        print(f"{args.model}: bare and rdkit recorded as unsupported ({args.reason})")
        return 0
    if args.command == "done":
        return done(args)
    if args.command == "probe":
        allow = [lib for lib in args.allow_missing.split(",") if lib]
        report, problems = probe(args.python_env, expect=args.expect, bwrap=args.bwrap,
                                 allow_missing=allow)
        print(json.dumps(report, indent=1))
        if problems:
            print("FAILED:\n  " + "\n  ".join(problems))
            return 1
        print(f"Jail check passed: {env_label(report)}, {report['limits']}")
        return 0
    if args.command == "smoke":
        args.server = args.server or default_server(args.model)
        return smoke(args)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
