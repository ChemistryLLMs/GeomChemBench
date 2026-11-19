#!/usr/bin/env python3
"""The two reasoning fine-tunes in their own answer format (reviewer request).

ether0 and ChemDFM-R-14B were scored like every other model: our system prompt
("JSON only, no chain-of-thought"), JSON mode, greedy decoding with vLLM's own
sampling defaults instead of the model's. Here each one is asked the way it was
trained to be asked, on the first N questions of every task (the selection of
the runners' limit_per_task=N), and scored with the runners' own scorers:

  ether0         no system message, so its chat template puts in the one it was
                 trained with ("You are a scientific reasoning AI assistant.");
                 it reasons in <|think_start|>...<|think_end|> and answers in
                 <|answer_start|>...<|answer_end|> (futurehouse/ether0, Future-
                 House/ether0 model_prompts.py); sampled at the temperature of
                 its generation_config.json (0.15).
  ChemDFM-R-14B  the reasoning system prompt of its model card, which asks for
                 <think> </think> and <answer> </answer>; sampled with the
                 card's settings (temperature 0.9, top_p 0.9, top_k 20,
                 repetition_penalty 1.05).

Both: no response_format, a fixed seed per request, 8192 tokens to answer in a
16384-token context, and the server started without --generation-config vllm,
so each model's generation_config.json (end-of-sequence tokens, defaults) is
read as published -- all but its max_new_tokens, which vLLM would make a cap on
every request (ChemDFM-R's 2048) and which is set to the 8192 budget instead. The question is ours -- the task description of our system
prompt without its role sentence and its JSON / no-reasoning instruction, then
the question with its worked examples -- except that each example's JSON answer
is written in the model's answer tags and the closing "Respond with JSON only"
line asks for the final answer between those tags.

The answer is the content of the last answer tag, converted to what the task's
scorer reads (a letter, Yes/No, an integer, one SMILES, SMILES one per line, an
order of atom numbers). Unreadable means no usable tag content: no answer tag,
or one that holds nothing the task can score. Every row keeps the raw text and
the reasoning.

Nothing here touches the runners or the registry: the results are
Branches/<branch>/benchmark/results/<model>_native_<N>ppt.json (rows and
summary as the runners write them) beside its own .jsonl cache of raw answers.

  native_format.py prompts ether0                     # system prompt + one rendered question per task
  native_format.py env ether0                         # shell variables for cluster/vllm_eval_native.slurm
  native_format.py run ether0 --limit 100 --port 19040
  native_format.py rescore ether0 --limit 100         # parse and score again from the cache
  native_format.py done ether0 --limit 100            # exit 0 once every question has an answer
  native_format.py gate ether0 --limit 3              # exit 0 if enough of those answers are readable
  native_format.py compare ether0 chemdfm_r_14b --limit 100   # native vs JSON mode, same questions
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import re
import shlex
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "Branches", ROOT / "cluster"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

BRANCHES = {
    "tautomers": ["tautomer_detection", "tautomer_multi_detection", "tautomer_enumeration"],
    "chirality": ["chirality_enantiomer", "chirality_rs", "chirality_convert", "chirality_count"],
    "charges": ["charge_sign", "charge_comparison", "charge_ranking", "charge_acidic"],
}
TASK_BRANCH = {task: branch for branch, tasks in BRANCHES.items() for task in tasks}

# The model card's system prompt, with one fix: the card prints the first
# answer tag as "<ans    wer>" (spaces inside the tag, an editing slip; the
# example output and the card's own regex both use <answer>).
CHEMDFM_R_SYSTEM = (
    "You are a helpful assistant that is good at reasoning. You always reason thoroughly "
    "before giving response. The reasoning process and answer are enclosed within <think> "
    "</think> and <answer> </answer> tags, respectively.\ni.e.,\n<think>\nreasoning process "
    "here\n</think>\n<answer>\nanswer here\n</answer>"
)

# Per model: which registry entry (cluster/trend_models.yaml) holds the weights
# and serving basics, and what is native about the request.
MODELS = {
    "ether0": {
        "registry": "ether0",
        "system_prompt": None,  # the chat template's default, the one it was trained with
        "think": ("<|think_start|>", "<|think_end|>"),
        "answer": ("<|answer_start|>", "<|answer_end|>"),
        "sampling": {"temperature": 0.15},  # generation_config.json: do_sample, temperature 0.15
        "sources": "model card (no system prompt given); chat template default system prompt; "
                   "generation_config.json; github.com/Future-House/ether0 model_prompts.py",
        "port": 19040,
    },
    "chemdfm_r_14b": {
        "registry": "chemdfm_r_14b",
        "system_prompt": CHEMDFM_R_SYSTEM,
        "think": ("<think>", "</think>"),
        "answer": ("<answer>", "</answer>"),
        "sampling": {"temperature": 0.9, "top_p": 0.9, "top_k": 20, "repetition_penalty": 1.05},
        "sources": "model card (system prompt, GenerationConfig of its inference example)",
        "port": 19041,
    },
}
MAX_TOKENS = 8192
MAX_MODEL_LEN = 16384
SEED = 1234
CONCURRENCY = 64
REQUEST_TIMEOUT = 1800
PARSER_VERSION = "native-parse-v1"

# The last line of every question, per task; replaced by NATIVE_INSTRUCTION.
JSON_TAIL = {
    "tautomer_detection": 'Respond with JSON only: {"answer": "Yes"} or {"answer": "No"}',
    "tautomer_multi_detection": 'Respond with JSON only: {"answer": "A"}, {"answer": "B"}, {"answer": "C"} or {"answer": "D"}',
    "tautomer_enumeration": 'Respond with JSON only: {"smiles": ["tautomer1", "tautomer2", ...]}',
    "chirality_enantiomer": 'Respond with JSON only: {"answer": "A"}, {"answer": "B"} or {"answer": "C"}',
    "chirality_rs": 'Respond with JSON only: {"answer": "A"}, {"answer": "B"} or {"answer": "C"}',
    "chirality_convert": 'Respond with JSON only: {"smiles": "..."}',
    "chirality_count": 'Respond with JSON only: {"count": N}',
    "charge_sign": 'Respond with JSON only: {"answer": "A"} or {"answer": "B"}',
    "charge_comparison": 'Respond with JSON only: {"answer": "A"}, {"answer": "B"}, {"answer": "C"} or {"answer": "D"}',
    "charge_ranking": 'Respond with JSON only: {"ranking": ["1","2","3","4"]} (replace with the actual order, most negative first)',
    "charge_acidic": 'Respond with JSON only: {"answer": "A"}, {"answer": "B"}, {"answer": "C"} or {"answer": "D"}',
}
_LETTERS = {"AB": "A or B", "ABC": "A, B or C", "ABCD": "A, B, C or D"}
LETTER_TASKS = {
    "tautomer_multi_detection": "ABCD",
    "chirality_enantiomer": "ABC",
    "chirality_rs": "ABC",
    "charge_sign": "AB",
    "charge_comparison": "ABCD",
    "charge_acidic": "ABCD",
}
NATIVE_INSTRUCTION = {
    "tautomer_detection": "Put only your final answer, Yes or No, between {o} and {c}.",
    "tautomer_enumeration": ("Put only your final answer, the SMILES of every tautomer (the input "
                             "molecule included) separated by dots, between {o} and {c}."),
    "chirality_convert": "Put only your final answer, the SMILES of the enantiomer, between {o} and {c}.",
    "chirality_count": ("Put only your final answer, the number of stereocenters as an integer, "
                        "between {o} and {c}."),
    "charge_ranking": ("Put only your final answer, the atom numbers ordered from most negative to "
                       "least negative and separated by commas, between {o} and {c}."),
    **{task: ("Put only your final answer, the letter of the correct option (" + _LETTERS[letters]
              + "), between {o} and {c}.") for task, letters in LETTER_TASKS.items()},
}
EXAMPLES_END = "Now answer the question below."
ARROW = "→ "


# --------------------------------------------------------------------------
# The runners' own pieces: scorer, validator, system prompts
# --------------------------------------------------------------------------

_RUNNERS: dict = {}


def runner(branch: str):
    """Branches/<branch>/benchmark/run_benchmark.py, imported once under its own name."""
    if branch not in _RUNNERS:
        path = ROOT / f"Branches/{branch}/benchmark/run_benchmark.py"
        spec = importlib.util.spec_from_file_location(f"run_benchmark_{branch}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _RUNNERS[branch] = module
    return _RUNNERS[branch]


def validator(branch: str):
    import benchmark_validation as bv

    return {"tautomers": bv.validate_tautomer_benchmark, "chirality": bv.validate_chirality_benchmark,
            "charges": bv.validate_charge_benchmark}[branch]


def load_samples(branch: str, limit: int) -> list[dict]:
    """The first ``limit`` questions of each task, as the runners' limit_per_task selects them."""
    from benchmark_runner import select_samples

    with open(ROOT / f"Branches/{branch}/benchmark/benchmark.json", encoding="utf-8") as handle:
        samples = json.load(handle)
    samples = select_samples(samples, None, limit, None)
    validator(branch)(samples)
    return samples


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------


def task_context(task: str) -> str:
    """Our system prompt for the task without its role sentence and its format instruction.

    The definitions it gives (what counts as a tautomer, that the key is
    RDKit's Gasteiger charge, ...) are part of the question, so they stay; the
    role and the "JSON only, no chain-of-thought" part are format, and go.
    """
    text = runner(TASK_BRANCH[task]).SYSTEM_PROMPTS[task]
    text = re.sub(r"^You are an expert [^.]*\.\s+", "", text)
    text = re.sub(r"\s*Respond ONLY with valid JSON:.*$", "", text, flags=re.S).strip()
    if "JSON" in text or "chain-of-thought" in text.lower() or text.startswith("You are"):
        raise ValueError(f"{task}: the format instruction is still in the context: {text!r}")
    return text


def native_value(payload: dict) -> str:
    """A worked example's JSON answer as the bare answer the tags hold."""
    if "answer" in payload:
        return str(payload["answer"])
    if "count" in payload:
        return str(int(payload["count"]))
    if "ranking" in payload:
        return ", ".join(str(item) for item in payload["ranking"])
    if "smiles" in payload:
        smiles = payload["smiles"]
        return ".".join(smiles) if isinstance(smiles, list) else str(smiles)
    raise ValueError(f"no answer field in example {payload!r}")


def native_question(sample: dict, model: str) -> str:
    """Our question with every JSON answer and the JSON instruction in the model's answer tags."""
    task, text = sample["task"], sample["input"]
    open_tag, close_tag = MODELS[model]["answer"]
    tail = JSON_TAIL[task]
    if not text.endswith(tail) or text.count(tail) != 1:
        raise ValueError(f"{sample['sample_id']}: the question does not end with its JSON instruction")
    text = text[: -len(tail)] + NATIVE_INSTRUCTION[task].format(o=open_tag, c=close_tag)

    head, found, rest = text.partition(EXAMPLES_END)
    if not found:
        raise ValueError(f"{sample['sample_id']}: no worked examples block")
    decoder = json.JSONDecoder()
    pieces, position, converted = [], 0, 0
    while (index := head.find(ARROW, position)) >= 0:
        start = index + len(ARROW)
        payload, end = decoder.raw_decode(head, start)
        pieces += [head[position:start], open_tag + native_value(payload) + close_tag]
        position = end
        converted += 1
    pieces.append(head[position:])
    if converted == 0 or "{" in "".join(pieces):
        raise ValueError(f"{sample['sample_id']}: worked examples not converted")
    question = "".join(pieces) + found + rest
    return task_context(task) + "\n\n" + question


def messages(sample: dict, model: str) -> list[dict]:
    system = MODELS[model]["system_prompt"]
    user = {"role": "user", "content": native_question(sample, model)}
    return [user] if system is None else [{"role": "system", "content": system}, user]


# --------------------------------------------------------------------------
# Serving
# --------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def registry_entry(model: str) -> dict:
    import trend_config

    return trend_config.load_registry()[MODELS[model]["registry"]]


@functools.lru_cache(maxsize=None)
def server_args(model: str) -> tuple[str, ...]:
    """vLLM arguments: the registry's dtype and tokenizer mode, a 16k context, and
    neither --generation-config vllm (the model's generation_config.json is read)
    nor the reasoning parser (the whole text comes back as content)."""
    entry = registry_entry(model)
    args = ["--max-model-len", str(MAX_MODEL_LEN), "--gpu-memory-utilization", "0.90"]
    if entry["dtype"] != "auto":
        args += ["--dtype", entry["dtype"]]
    # The generation config is read as published (--generation-config auto, vLLM's
    # default) except for max_new_tokens, which vLLM turns into a server-wide cap
    # on every request's max_tokens: ChemDFM-R's 2048 would cut its reasoning.
    args += ["--override-generation-config", json.dumps({"max_new_tokens": MAX_TOKENS})]
    args += list(entry["extra_vllm_args"])
    if entry["chat_template_kwargs"]:
        args += ["--default-chat-template-kwargs", json.dumps(entry["chat_template_kwargs"])]
    if MAX_MODEL_LEN > entry["context_len"]:
        raise ValueError(f"{model}: context {MAX_MODEL_LEN} above the native {entry['context_len']}")
    return tuple(args)


def request_body(sample: dict, model: str) -> dict:
    return {
        "model": registry_entry(model)["served_name"],
        "messages": messages(sample, model),
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
        **MODELS[model]["sampling"],
    }


def request_fingerprint(body: dict, model: str) -> str:
    """Everything that decides the answer: the request and the server's arguments."""
    key = {"body": body, "server_args": list(server_args(model))}
    return hashlib.sha256(json.dumps(key, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _httpx():
    try:
        import httpx
    except ImportError:  # openai >= 3 ships the same API as httpx2 (the cluster's runner env)
        import httpx2 as httpx
    return httpx


def call(base_url: str, body: dict, attempts: int = 3) -> dict:
    """One chat completion: text, finish reason and usage, or an error."""
    httpx = _httpx()
    error = None
    for attempt in range(attempts):
        try:
            response = httpx.post(f"{base_url}/v1/chat/completions", json=body,
                                  timeout=REQUEST_TIMEOUT, trust_env=False)
            if 400 <= response.status_code < 500:
                return {"error": f"HTTP {response.status_code}: {response.text[:500]}"}
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            return {"text": choice["message"].get("content") or "",
                    "finish_reason": choice.get("finish_reason"), "usage": data.get("usage")}
        except Exception as exc:  # noqa: BLE001 -- a transient failure is retried, then recorded
            error = f"{type(exc).__name__}: {exc}"
            if attempt < attempts - 1:
                time.sleep(10 * (attempt + 1))
    return {"error": error}


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def split_response(text: str, model: str, finish_reason: str | None):
    """(reasoning, answer tag content, where the tag was) from the raw text.

    The answer is the last complete answer tag; a final tag left open by a
    response that ended on its own (finish stop) counts with what follows it.
    The reasoning is what lies inside the think tags (all before the answer if
    the closing think tag is missing).
    """
    think_open, think_close = MODELS[model]["think"]
    open_tag, close_tag = MODELS[model]["answer"]
    think_end = text.rfind(think_close)
    if think_end >= 0:
        reasoning = text[:think_end]
    else:
        first_answer = text.find(open_tag)
        reasoning = text if first_answer < 0 else text[:first_answer]
    reasoning = reasoning.replace(think_open, "", 1).strip() or None

    pairs = list(re.finditer(re.escape(open_tag) + r"(.*?)" + re.escape(close_tag), text, re.S))
    last_open = text.rfind(open_tag)
    if last_open >= 0 and close_tag not in text[last_open:] and finish_reason == "stop":
        content = text[last_open + len(open_tag):].strip()
        if content:
            return reasoning, content, "tag_unclosed"
    if not pairs:
        return reasoning, None, None
    match = pairs[-1]
    where = "tag" if think_end < 0 or match.start() > think_end else "tag_in_reasoning"
    return reasoning, match.group(1).strip(), where


def clean(content: str) -> str:
    """Wrapping a model may put around the bare answer: markdown, quotes, \\boxed{}, a label."""
    text = content.strip()
    boxed = re.fullmatch(r"\$*\s*\\boxed\{(.*)\}\s*\$*", text, re.S)
    if boxed:
        text = boxed.group(1).strip()
    text = re.sub(r"^(?:\*\*)?(?:final\s+)?answer\s*(?:is)?\s*[:：]?\s*(?:\*\*)?\s*", "", text, flags=re.I)
    for _ in range(3):
        text = text.strip().strip("*`\"'").strip()
        text = re.sub(r"[.。]$", "", text)
    return text.strip()


def canonical(smiles: str) -> str | None:
    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(smiles.strip())
        return Chem.MolToSmiles(mol) if mol else None
    except Exception:  # noqa: BLE001
        return None


_OPTION = re.compile(r"^\s*([A-D])\)\s*(.+?)\s*$", re.M)


def question_options(sample: dict) -> dict[str, str]:
    """The answer options of the question itself (after the worked examples)."""
    question = sample["input"].split(EXAMPLES_END, 1)[-1]
    return {letter: text for letter, text in _OPTION.findall(question)}


def _norm(text: str) -> str:
    return re.sub(r"[\s.,;:!]+", " ", text.lower()).strip()


def option_from_text(text: str, options: dict[str, str], valid: str) -> str | None:
    """The one option whose text the answer repeats: the words, the SMILES, or the atom number."""
    hits = set()
    answer = _norm(text).strip("()[] ")
    answer_atom = re.fullmatch(r"(?:h\s+(?:attached\s+to|on)\s+)?(?:atom\s*)?\[?(\d+)\]?(?:\s*\(.*\))?", answer)
    answer_smiles = canonical(text) if len(text.split()) == 1 else None
    for letter, option in options.items():
        if letter not in valid:
            continue
        option_norm = _norm(option)
        forms = {option_norm, _norm(re.sub(r"\s*\(.*\)\s*$", "", option))}
        if answer in forms or answer.rstrip("s") in {form.rstrip("s") for form in forms}:
            hits.add(letter)
        option_atom = re.search(r"atom \[?(\d+)\]?", option_norm)
        if answer_atom and option_atom and answer_atom.group(1) == option_atom.group(1):
            hits.add(letter)
        if answer_smiles and len(option.split()) == 1 and canonical(option) == answer_smiles:
            hits.add(letter)
    return hits.pop() if len(hits) == 1 else None


_NUMBER_WORDS = {word: n for n, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}


def convert(sample: dict, content: str):
    """The tag content as the task's scorer reads it, and how it was read; (None, reason) if it cannot be."""
    task = sample["task"]
    text = clean(content)
    if not text:
        return None, "empty tag"
    if task == "tautomer_detection":
        match = re.match(r"^(yes|no)\b", text, re.I)
        if match:
            return match.group(1).capitalize(), "yes/no"
        words = {word.lower() for word in re.findall(r"\b(yes|no)\b", text, re.I)}
        return (words.pop().capitalize(), "yes/no in text") if len(words) == 1 else (None, "no Yes/No")
    if task in LETTER_TASKS:
        valid = LETTER_TASKS[task]
        upper = text.upper()
        for pattern in (r"^\(?([A-D])\)?$", r"^(?:OPTION|CHOICE)\s*\(?([A-D])\)?$", r"^\(?([A-D])[).:]\s*\S.*$"):
            match = re.fullmatch(pattern, upper, re.S)
            if match and match.group(1) in valid:
                return match.group(1), "letter"
        letter = option_from_text(text, question_options(sample), valid)
        return (letter, "option text") if letter else (None, "no option letter")
    if task == "chirality_count":
        if re.fullmatch(r"\+?\d+", text):
            return str(int(text)), "integer"
        numbers = set(re.findall(r"(?<![\w.])\d+(?![\w.])", text))
        words = {_NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _NUMBER_WORDS}
        values = {int(n) for n in numbers} | words
        return (str(values.pop()), "integer in text") if len(values) == 1 else (None, "no single integer")
    if task == "chirality_convert":
        tokens = [token.strip(".,;:`\"'") for token in text.split()]
        valid_tokens = [token for token in tokens if token and canonical(token)]
        if len(tokens) == 1:
            return tokens[0], "smiles"
        if len(valid_tokens) == 1:
            return valid_tokens[0], "smiles in text"
        return text, "text (not one SMILES)"
    if task == "tautomer_enumeration":
        try:
            listed = json.loads(text)
        except ValueError:
            listed = None
        if not (isinstance(listed, list) and all(isinstance(item, str) for item in listed)):
            listed = re.split(r"[\s,;]+", text)
        items = [item.strip("`\"'") for item in listed]
        items = [item for item in items if item and not re.fullmatch(r"\d+[.)]|[-*•]", item)]
        return ("\n".join(items), "smiles list") if items else (None, "no SMILES")
    if task == "charge_ranking":
        digits = re.findall(r"(?<![\d.])([1-4])(?![\d.])", text)
        order = list(dict.fromkeys(digits))
        if sorted(order) == ["1", "2", "3", "4"]:
            return order, "atom order"
        return None, "not an order of atoms 1-4"
    raise ValueError(f"unknown task {task}")


_STATED = re.compile(
    r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|would\s+be|should\s+be)?\s*[:：]?\s*"
    r"(?:\*\*)?\s*([^\n*]+?)\s*(?:\*\*|\n|\.(?=\s|$)|$)", re.I)


def stated_answer(reasoning: str | None) -> str | None:
    """The last answer the reasoning states in words ("the answer is **B**"), or None."""
    if not reasoning:
        return None
    matches = list(_STATED.finditer(reasoning))
    return matches[-1].group(1).strip() if matches else None


def reasoning_fallback(sample: dict, fields: dict, finish_reason: str | None) -> tuple:
    """(value, detail) for the second, lenient reading of an unreadable answer.

    ether0 writes a SMILES in its answer tag whatever the question asks, and
    states its choice in the reasoning ("Therefore, the answer is **Yes**").
    The strict reading scores the tag alone; this one, used only where the tag
    gives nothing usable and the model stopped on its own, reads the last
    answer stated in the reasoning instead. Readable tags are never replaced.
    """
    if fields["parsed"] is not None:
        return fields["parsed"], fields["parse_source"]
    if finish_reason != "stop":
        return None, "unreadable (cut)"
    candidate = stated_answer(fields["reasoning"])
    if candidate is None:
        return None, "unreadable (no answer stated in the reasoning)"
    value, how = convert(sample, candidate)
    return (value, f"reasoning: {how}") if value is not None else (None, "unreadable (stated answer unusable)")


def parse(sample: dict, model: str, generation: dict) -> dict:
    """Row fields from one raw answer: reasoning, tag content, parsed value and how it was read."""
    text = generation.get("text") or ""
    reasoning, content, where = split_response(text, model, generation.get("finish_reason"))
    if content is None:
        parsed, detail = None, "no answer tag" + (" (cut at max_tokens)" if generation.get("finish_reason") == "length" else "")
    else:
        parsed, detail = convert(sample, content)
    return {"reasoning": reasoning, "answer_text": content, "parsed": parsed,
            "parse_source": where if parsed is not None else None, "parse_detail": detail}


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------


def result_path(branch: str, model: str, limit: int) -> Path:
    return ROOT / f"Branches/{branch}/benchmark/results/{model}_native_{limit}ppt.json"


def load_cache(path: Path) -> dict[str, dict]:
    """sample_id -> the last successful raw answer, keyed by its request fingerprint."""
    rows: dict[str, dict] = {}
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not row.get("error"):
                rows[(row["sample_id"], row["request_fingerprint"])] = row
    return rows


def build_rows(branch: str, model: str, limit: int) -> tuple[list[dict], list[dict]]:
    """(samples, result rows) for one branch, from the cache; a missing answer is an error row."""
    from benchmark_cache import sample_fingerprint

    module = runner(branch)
    samples = load_samples(branch, limit)
    cache = load_cache(result_path(branch, model, limit).with_suffix(".jsonl"))
    rows = []
    for sample in samples:
        body = request_body(sample, model)
        generation = cache.get((sample["sample_id"], request_fingerprint(body, model)))
        base = {"sample_id": sample["sample_id"], "task": sample["task"]}
        meta = {"model": f"{model}_native", "sample_fingerprint": sample_fingerprint(sample),
                "request_fingerprint": request_fingerprint(body, model),
                "evaluator_version": f"{module.EVALUATOR_VERSION}+{PARSER_VERSION}"}
        if generation is None:
            rows.append({**base, "raw_response": None, "reasoning": None, "answer_text": None,
                         "parsed": None, "ground_truth": sample["raw_output"], "score": {},
                         "error": True, "correction": False, **meta})
            continue
        fields = parse(sample, model, generation)
        lenient, lenient_source = reasoning_fallback(sample, fields, generation.get("finish_reason"))
        rows.append({
            **base, "raw_response": generation["text"], "reasoning": fields["reasoning"],
            "answer_text": fields["answer_text"], "parsed": fields["parsed"],
            "ground_truth": sample["raw_output"], "score": module.score(sample, fields["parsed"]),
            "error": False, "correction": False, "parse_failure": fields["parsed"] is None,
            "parse_source": fields["parse_source"], "parse_detail": fields["parse_detail"],
            "finish_reason": generation.get("finish_reason"), "usage": generation.get("usage"),
            "prompt": body["messages"][-1]["content"],
            "lenient": {"parsed": lenient, "source": lenient_source,
                        "score": module.score(sample, lenient)},
            **meta,
        })
    return samples, rows


def lenient_view(rows: list[dict]) -> list[dict]:
    """The rows as the lenient reading scores them (reasoning_fallback)."""
    out = []
    for row in rows:
        if row.get("error"):
            out.append(row)
            continue
        out.append({**row, "parsed": row["lenient"]["parsed"], "score": row["lenient"]["score"],
                    "parse_failure": row["lenient"]["parsed"] is None,
                    "parse_source": row["lenient"]["source"]})
    return out


def task_metrics(rows: list[dict]) -> dict:
    """The runners' summary fields for one task's rows, and the native run's counts."""
    scored = [row for row in rows if not row.get("error")]
    total = len(scored)
    correct = sum(1 for row in scored if row["score"].get("correct"))
    entry: dict = {"correct": correct, "total": total, "accuracy": round(correct / total, 4) if total else None}
    scores = [row["score"] for row in scored]
    if scores and "jaccard" in scores[0]:
        for key in ("jaccard", "precision", "recall", "f1", "sorensen", "pct_valid_smiles"):
            entry[f"avg_{key}"] = round(sum(s[key] for s in scores) / total, 4)
        entry["n"] = total
        entry["support"] = {
            f"avg_{key}": round(sum(s["support"][key] for s in scores) / total, 4)
            for key in ("jaccard_with_penalty", "f1_with_penalty")
        }
    if scores and "kendall_tau" in scores[0]:
        entry["mean_kendall_tau"] = round(sum(s["kendall_tau"] for s in scores) / total, 4)
    if scores and "valid_smiles" in scores[0]:
        valid = sum(1 for s in scores if s["valid_smiles"])
        entry["valid_smiles"] = valid
        entry["pct_valid_smiles"] = round(valid / total, 4)
    entry["unreadable"] = sum(1 for row in scored if row.get("parse_failure"))
    entry["cut_at_max_tokens"] = sum(1 for row in scored if row.get("finish_reason") == "length")
    entry["parse_sources"] = dict(Counter(row.get("parse_source") or "unreadable" for row in scored))
    completion = [row["usage"]["completion_tokens"] for row in scored if row.get("usage")]
    if completion:
        entry["median_completion_tokens"] = sorted(completion)[len(completion) // 2]
    return entry


def settings(model: str) -> dict:
    config = MODELS[model]
    return {
        "condition": "native answer format (scripts/native_format.py)",
        "system_prompt": config["system_prompt"] or "(none: the chat template's default)",
        "answer_tags": list(config["answer"]), "think_tags": list(config["think"]),
        "sampling": config["sampling"], "seed": SEED, "max_tokens": MAX_TOKENS,
        "max_model_len": MAX_MODEL_LEN, "response_format": None,
        "server_args": list(server_args(model)), "parser": PARSER_VERSION, "sources": config["sources"],
    }


def write_results(model: str, limit: int) -> dict[str, dict]:
    """Score every branch from its cache and write the result files; returns the summaries."""
    from benchmark_runner import coverage, save_output

    summaries = {}
    for branch, tasks in BRANCHES.items():
        samples, rows = build_rows(branch, model, limit)
        summary = {task: task_metrics([row for row in rows if row["task"] == task]) for task in tasks}
        lenient = lenient_view(rows)
        summary["lenient"] = {task: task_metrics([row for row in lenient if row["task"] == task]) for task in tasks}
        summary["coverage"] = coverage(rows, len(samples))
        summary["reasoning_enabled"] = True
        output = {"model": f"{model}_native", "temperature": MODELS[model]["sampling"]["temperature"],
                  "native_format": settings(model), "results": rows, "summary": summary}
        save_output(result_path(branch, model, limit), output)
        summaries[branch] = summary
    return summaries


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def cmd_run(args) -> int:
    base_url = f"http://127.0.0.1:{args.port}"
    todo = []
    for branch in BRANCHES:
        cache_path = result_path(branch, args.model, args.limit).with_suffix(".jsonl")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache = load_cache(cache_path)
        for sample in load_samples(branch, args.limit):
            body = request_body(sample, args.model)
            fingerprint = request_fingerprint(body, args.model)
            if (sample["sample_id"], fingerprint) not in cache:
                todo.append((cache_path, sample, body, fingerprint))
    print(f"{args.model} native: {len(todo)} questions to ask, {args.concurrency} at once", flush=True)
    handles = {}
    started, done = time.time(), 0
    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {pool.submit(call, base_url, body): (path, sample, fingerprint)
                       for path, sample, body, fingerprint in todo}
            for future in as_completed(futures):
                path, sample, fingerprint = futures[future]
                generation = future.result()
                row = {"sample_id": sample["sample_id"], "task": sample["task"],
                       "request_fingerprint": fingerprint, "error": "error" in generation, **generation}
                if path not in handles:
                    handles[path] = open(path, "a", encoding="utf-8")
                handles[path].write(json.dumps(row, ensure_ascii=False) + "\n")
                handles[path].flush()
                done += 1
                fields = parse(sample, args.model, generation) if "error" not in generation else {}
                print(f"[{done}/{len(todo)} {time.time() - started:6.0f}s] {sample['sample_id']}: "
                      f"{generation.get('error') or repr(fields.get('parsed'))} "
                      f"({generation.get('finish_reason')}, "
                      f"{(generation.get('usage') or {}).get('completion_tokens')} tok)", flush=True)
    finally:
        for handle in handles.values():
            handle.close()
    print_summaries(args.model, write_results(args.model, args.limit))
    return 0


def print_summaries(model: str, summaries: dict) -> None:
    for branch, summary in summaries.items():
        for task in BRANCHES[branch]:
            entry = summary[task]
            extra = "".join(f" {key}={entry[key]}" for key in ("avg_jaccard", "avg_f1", "mean_kendall_tau")
                            if key in entry)
            print(f"  {model} {task:<26} acc={entry['accuracy']} n={entry['total']} "
                  f"unreadable={entry['unreadable']} cut={entry['cut_at_max_tokens']}{extra}")
        print(f"  {branch} coverage: {summary['coverage']}")


def cmd_done(args) -> int:
    for branch in BRANCHES:
        _samples, rows = build_rows(branch, args.model, args.limit)
        if any(row["error"] for row in rows):
            return 1
    return 0


def cmd_gate(args) -> int:
    """Exit 0 if the cached answers of this (smoke) run are readable often enough
    to go on: the full run's check that the model follows the answer-tag format."""
    rows = [row for branch in BRANCHES for row in build_rows(branch, args.model, args.limit)[1]]
    answered = [row for row in rows if not row["error"]]
    readable = [row for row in answered if not row["parse_failure"]]
    for task in TASK_BRANCH:
        task_rows = [row for row in answered if row["task"] == task]
        print(f"  gate {task:<26} readable {sum(not r['parse_failure'] for r in task_rows)}/{len(task_rows)}"
              f"  {[r['parse_detail'] for r in task_rows]}")
    share = len(readable) / len(rows) if rows else 0.0
    print(f"gate: {len(readable)}/{len(rows)} readable ({share:.0%}), need {args.min_readable:.0%}")
    return 0 if share >= args.min_readable else 1


def cmd_env(args) -> int:
    import trend_config

    entry = registry_entry(args.model)
    values = {
        "REGISTRY_NAME": entry["name_safe"], "LABEL": entry["label"],
        "SERVED_NAME": entry["served_name"], "MODEL_DIR": trend_config.model_dir(entry),
        "PORT": MODELS[args.model]["port"], "CONCURRENCY": CONCURRENCY,
        "LOAD_WAIT_STEPS": trend_config.load_wait_steps(entry),
    }
    for key, value in values.items():
        print(f"{key}={shlex.quote(str(value))}")
    print("VLLM_ARGS=(" + " ".join(shlex.quote(arg) for arg in server_args(args.model)) + ")")
    return 0


def cmd_smoke(args) -> int:
    """One real question to the server, before the run: the raw text and how it parses."""
    sample = next(s for s in load_samples("chirality", 1) if s["task"] == "chirality_rs")
    generation = call(f"http://127.0.0.1:{args.port}", request_body(sample, args.model), attempts=1)
    if "error" in generation:
        print(f"smoke request failed: {generation['error']}")
        return 1
    fields = parse(sample, args.model, generation)
    print(f"smoke: finish={generation['finish_reason']} usage={generation['usage']}")
    print(f"smoke: text head {generation['text'][:400]!r}")
    print(f"smoke: text tail {generation['text'][-300:]!r}")
    print(f"smoke: parsed {fields['parsed']!r} via {fields['parse_source']} ({fields['parse_detail']})")
    return 0


def cmd_prompts(args) -> int:
    print(f"=== {args.model}: system prompt ===")
    print(MODELS[args.model]["system_prompt"] or "(none sent; the chat template inserts its default)")
    print(f"sampling {MODELS[args.model]['sampling']}, seed {SEED}, max_tokens {MAX_TOKENS}")
    for branch, tasks in BRANCHES.items():
        samples = load_samples(branch, 1)
        for sample in samples:
            if args.task and sample["task"] != args.task:
                continue
            print(f"\n=== {sample['sample_id']} ===")
            print(native_question(sample, args.model))
    return 0


def json_mode_rows(branch: str, model: str, limit: int, ids: list[str]) -> tuple[list[dict], str]:
    """The JSON-mode rows of the same questions, scored again with the current scorer."""
    results = ROOT / f"Branches/{branch}/benchmark/results"
    path = results / f"{model}_{limit}ppt.json"
    if not path.exists():
        path = results / f"{model}_5000ppt.json"
    with open(path, encoding="utf-8") as handle:
        by_id = {row["sample_id"]: row for row in json.load(handle)["results"]}
    module = runner(branch)
    samples = {sample["sample_id"]: sample for sample in load_samples(branch, limit)}
    rows = []
    for sample_id in ids:
        row = dict(by_id[sample_id])
        if not row.get("error"):
            row["score"] = module.score(samples[sample_id], row["parsed"])
        rows.append(row)
    return rows, path.name


def metric_cell(task: str, entry: dict) -> str:
    if task == "tautomer_enumeration":
        return f"J {entry['avg_jaccard']:.3f} / F1 {entry['avg_f1']:.3f}"
    if task == "charge_ranking":
        return f"tau {entry['mean_kendall_tau']:+.3f} (exact {entry['accuracy']:.2f})"
    return f"{entry['accuracy']:.2f}"


def cmd_compare(args) -> int:
    for model in args.models:
        print(f"\n### {model}: native format vs JSON mode, first {args.limit} per task\n")
        print("| task | native, tag | unreadable | native, tag or reasoning | unreadable | JSON mode | unreadable | JSON-mode file |")
        print("|---|---|---|---|---|---|---|---|")
        for branch, tasks in BRANCHES.items():
            with open(result_path(branch, model, args.limit), encoding="utf-8") as handle:
                native = json.load(handle)
            ids = [row["sample_id"] for row in native["results"]]
            json_rows, source = json_mode_rows(branch, model, args.limit, ids)
            for task in tasks:
                n_entry = native["summary"][task]
                l_entry = native["summary"]["lenient"][task]
                j_entry = task_metrics([row for row in json_rows if row["task"] == task])
                print(f"| {task} | {metric_cell(task, n_entry)} | {n_entry['unreadable']} "
                      f"| {metric_cell(task, l_entry)} | {l_entry['unreadable']} "
                      f"| {metric_cell(task, j_entry)} | {j_entry['unreadable']} | {source} |")
    return 0


def cmd_skill(args) -> int:
    """Mean skill above Level-0 (the nine aggregate tasks, Level-0 on the same
    questions) in JSON mode and in the native format, read strictly and
    leniently, with paired-bootstrap differences against JSON mode."""
    import ft_analysis as fa
    import trend_analysis as tr

    floors = tr.level0_floors(args.limit)
    report: dict = {"limit": args.limit, "level0": floors, "models": {}}
    for model in args.models:
        conditions: dict[str, dict] = {"json": {}, "native": {}, "native_lenient": {}}
        for branch, tasks in BRANCHES.items():
            with open(result_path(branch, model, args.limit), encoding="utf-8") as handle:
                native = json.load(handle)["results"]
            json_rows, _source = json_mode_rows(branch, model, args.limit, [r["sample_id"] for r in native])
            for name, rows in (("json", json_rows), ("native", native), ("native_lenient", lenient_view(native))):
                for task in tasks:
                    conditions[name][task] = {"scores": fa.per_question([r for r in rows if r["task"] == task], task)}
        entry: dict = {}
        for name, tasks in conditions.items():
            entry[name] = fa.aggregate_ci(tasks, floors, args.boot, args.seed)
        for name in ("native", "native_lenient"):
            entry[f"{name}_minus_json"] = fa.paired_difference(conditions["json"], conditions[name], floors,
                                                              args.boot, args.seed)
        report["models"][model] = entry
        print(f"\n{model}: mean skill above Level-0, first {args.limit} per task (points)")
        for name in ("json", "native", "native_lenient"):
            e = entry[name]
            print(f"  {name:16s} {100 * e['value']:+6.1f} [{100 * e['ci95'][0]:+.1f}, {100 * e['ci95'][1]:+.1f}]")
        for name in ("native", "native_lenient"):
            d = entry[f"{name}_minus_json"]
            print(f"  {name} - json: {100 * d['value']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]")
    out = ROOT / "output" / f"native_format_skill_{args.limit}ppt.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nWritten to {out}")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "rescore", "done", "env", "smoke", "prompts", "gate"):
        command = sub.add_parser(name)
        command.add_argument("model", choices=sorted(MODELS))
        command.add_argument("--limit", type=int, default=100)
        command.add_argument("--port", type=int, default=None)
        command.add_argument("--concurrency", type=int, default=CONCURRENCY)
        command.add_argument("--task", default=None)
        command.add_argument("--min-readable", type=float, default=0.5)
    compare = sub.add_parser("compare")
    compare.add_argument("models", nargs="+", choices=sorted(MODELS))
    compare.add_argument("--limit", type=int, default=100)
    skill = sub.add_parser("skill")
    skill.add_argument("models", nargs="+", choices=sorted(MODELS))
    skill.add_argument("--limit", type=int, default=100)
    skill.add_argument("--boot", type=int, default=2000)
    skill.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if getattr(args, "port", None) is None and args.command in ("run", "smoke"):
        args.port = MODELS[args.model]["port"]
    if args.command == "rescore":
        print_summaries(args.model, write_results(args.model, args.limit))
        return 0
    return {"run": cmd_run, "done": cmd_done, "env": cmd_env, "smoke": cmd_smoke,
            "prompts": cmd_prompts, "compare": cmd_compare, "gate": cmd_gate,
            "skill": cmd_skill}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
