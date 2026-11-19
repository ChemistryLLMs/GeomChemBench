"""Shared response parsing that records how confidently an answer was recovered.

Every runner used to fall back to "last A-D letter anywhere in the response".
A model that merely echoes its option list ("A) Positive / B) Negative") then
scores as if it had answered B, which biases results toward the last listed
option and drives ``parse_failures_counted_incorrect`` to zero. Parsing here
returns the source of the answer so the runners can report low-confidence
recoveries instead of hiding them.
"""

from __future__ import annotations

import json
import re

# Source labels, ordered from most to least trustworthy.
SOURCE_JSON = "json"
SOURCE_TAG = "tag"
SOURCE_FALLBACK = "fallback"

# The loose single-letter fallback only looks at the end of a response: a
# restated question at the top must not outvote the actual answer.
FALLBACK_TAIL_CHARS = 160

_OPTION_LINE = re.compile(r"^\s*[A-Z]\s*[).:]\s", re.MULTILINE)


def json_payloads(text: str) -> list:
    """Every JSON value embedded in ``text``, outermost first per position.

    ``raw_decode`` is string-aware, so bracket atoms inside SMILES and nested
    objects survive, unlike the ``\\{[^{}]*\\}`` regexes this replaces.
    """
    return [payload for payload, _start, _end in _located_payloads(text)]


def final_json_payload(text: str) -> str | None:
    """The JSON object ``text`` *ends with*, re-serialised, or None.

    This is the only safe way to read an answer out of a model's reasoning field.
    Merely asking whether the field contains JSON is not enough: every system
    prompt here supplies a format example, a chain of thought routinely quotes it
    back ("The user wants JSON only, in the form {\"answer\": \"A\"} ..."), and
    a deliberation truncated before its conclusion then scores as a confident
    answer of A. Requiring the payload to sit at the very end separates a model
    that finished from one that ran out of budget, and returning the payload
    alone keeps the surrounding prose away from the loose tail scan.
    """
    stripped = text.strip()
    if not stripped.endswith("}"):
        return None
    for payload, _start, end in _located_payloads(stripped):
        if end == len(stripped) and isinstance(payload, dict):
            return json.dumps(payload)
    return None


def _located_payloads(text: str) -> list:
    """``(payload, start, end)`` for every JSON object the text contains.

    The span matters: a nested object is also found by the brace scan, so
    without knowing that it sits inside another payload there is no way to tell
    a model's declared answer from one it merely discusses.
    """
    decoder = json.JSONDecoder()
    located: list = []
    stripped = text.strip()
    try:
        located.append((json.loads(stripped), 0, len(text)))
    except json.JSONDecodeError:
        pass
    for match in re.finditer(r"\{", text):
        try:
            payload, end = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        located.append((payload, match.start(), match.start() + end))
    return located


def _walk(payload, depth: int = 0):
    """Yield the payload and any dicts nested up to two levels below it."""
    if isinstance(payload, dict):
        yield payload
        if depth < 2:
            for value in payload.values():
                yield from _walk(value, depth + 1)
    elif isinstance(payload, list) and depth < 2:
        for value in payload:
            yield from _walk(value, depth + 1)


def extract_json_field(text: str, field: str):
    """Return the last value stored under ``field`` in any embedded JSON object."""
    hits = []
    for payload, start, end in _located_payloads(text):
        for candidate in _walk(payload):
            if field in candidate:
                hits.append((candidate[field], start, end))
                break
    if not hits:
        return None

    # An object nested inside another is the model discussing an answer, not
    # giving one: {"answer": "B", "explanation": {"answer": "A"}} answers B.
    # Among objects that do not contain one another the last still wins, which
    # is a model correcting itself.
    def inside(hit, other):
        # Strictly larger, or two identical spans -- the whole-text parse and
        # the brace scan find the same object -- would exclude each other.
        return (
            other[1] <= hit[1] and hit[2] <= other[2] and (other[2] - other[1]) > (hit[2] - hit[1])
        )

    outermost = [hit for hit in hits if not any(inside(hit, other) for other in hits)]
    return (outermost or hits)[-1][0]


def extract_tag(text: str, tag: str) -> str | None:
    """Extract content between <TAG> and </TAG>, case-insensitive."""
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else None


def strip_echoed_prompt(text: str, prompt: str | None) -> str:
    """Drop lines the response copied verbatim from the question.

    Every prompt ends with a literal format instruction -- ``Respond with JSON
    only: {"answer": "A"}, {"answer": "B"} ...`` -- and carries a worked example
    in the same form. A model that echoes its prompt therefore hands the JSON
    reader a valid-looking answer, which was then recorded at the highest
    confidence: replaying each task's own input as the response scored between
    27% and 52% across tasks, all labelled ``json``. The option-line stripper
    below cannot help, because those are not option lines.

    A genuine answer is not a whole prompt line, so removing exact line matches
    leaves it untouched.
    """
    if not prompt:
        return text
    # Two characters, not more: the few-shot block's option lines are as short
    # as "B) CCC=O", and leaving them in let the loose fallback read a letter
    # off them and score at chance. No genuine answer is a whole prompt line --
    # the format instruction embeds {"answer": "A"} inside a longer sentence,
    # so a response consisting of just that JSON does not match any line.
    echoed = {line.strip() for line in prompt.splitlines() if len(line.strip()) > 2}
    # One option line is an answer, not an echo. "B) Negative" is terse but
    # unambiguous, and it is also a line of the prompt, so stripping every
    # echoed line would turn the correct answer strip_option_lines below
    # deliberately preserves into a parse failure -- and a paid correction.
    answered = len({match.strip()[0] for match in _OPTION_LINE.findall(text)}) == 1
    kept = [
        line
        for line in text.splitlines()
        if line.strip() not in echoed or (answered and _OPTION_LINE.match(line))
    ]
    return "\n".join(kept)


def strip_option_lines(text: str) -> str:
    """Drop lines that merely restate an option list.

    An echoed prompt (``A) Positive`` / ``B) Negative``) is not an answer, and
    the loose fallback below must not read the last letter off it. A *single*
    such line is the opposite case: ``B) Negative`` is terse but unambiguous,
    and blanking it would turn a correct answer into a parse failure. What
    makes the text a list rather than an answer is two or more distinct option
    letters, so that is the condition for stripping.
    """
    letters = {match.strip()[0] for match in _OPTION_LINE.findall(text)}
    if len(letters) < 2:
        return text
    return _OPTION_LINE.sub("\n", text)


def loose_choice(text: str, valid: set[str]) -> str | None:
    """Last standalone letter from ``valid`` in the tail of a cleaned response."""
    cleaned = strip_option_lines(text)[-FALLBACK_TAIL_CHARS:]
    letters = "".join(sorted(valid))
    matches = re.findall(rf"\b([{letters}])\b", cleaned)
    return matches[-1] if matches else None


def parse_choice(
    raw_response: str, valid: set[str], prompt: str | None = None
) -> tuple[str | None, str | None]:
    """Recover a single-letter answer and report where it came from."""
    if not raw_response:
        return None, None
    raw_response = strip_echoed_prompt(raw_response, prompt)

    answer = extract_json_field(raw_response, "answer")
    if isinstance(answer, str) and answer.strip().upper() in valid:
        return answer.strip().upper(), SOURCE_JSON

    tagged = extract_tag(raw_response, "ANSWER")
    if tagged and tagged.strip().rstrip(".").upper() in valid:
        return tagged.strip().rstrip(".").upper(), SOURCE_TAG

    loose = loose_choice(raw_response, valid)
    return (loose, SOURCE_FALLBACK) if loose else (None, None)


def parse_yes_no(raw_response: str, prompt: str | None = None) -> tuple[str | None, str | None]:
    """Recover a Yes/No answer and report where it came from."""
    if not raw_response:
        return None, None
    raw_response = strip_echoed_prompt(raw_response, prompt)

    answer = extract_json_field(raw_response, "answer")
    if isinstance(answer, str) and answer.strip().lower() in {"yes", "no"}:
        return answer.strip().capitalize(), SOURCE_JSON

    tagged = extract_tag(raw_response, "ANSWER")
    if tagged and tagged.strip().rstrip(".").lower() in {"yes", "no"}:
        return tagged.strip().rstrip(".").capitalize(), SOURCE_TAG

    cleaned = strip_option_lines(raw_response)[-FALLBACK_TAIL_CHARS:]
    matches = re.findall(r"\b(Yes|No)\b", cleaned, re.IGNORECASE)
    return (matches[-1].capitalize(), SOURCE_FALLBACK) if matches else (None, None)
