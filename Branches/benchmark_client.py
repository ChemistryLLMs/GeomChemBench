"""Shared OpenRouter client for the benchmark runners.

The three runners each carried their own copy of this layer -- client
construction, the chat call, the retry loop and the correction round-trip --
identical apart from two default argument values. Fixing anything here meant
editing three files and hoping none was missed: the retry loop below used to
catch bare ``Exception`` in all three, and the fix had to be applied three
times. Nothing about talking to the API is specific to tautomers, charges or
chirality, so it lives here once and each runner supplies only its prompts.

What deliberately stays in the runners: ``SYSTEM_PROMPTS``, the correction
formats, ``parse_answer_with_source``, ``score`` and ``EVALUATOR_VERSION``.
Those are what a sub-benchmark *is*.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time

try:
    import httpx
except ImportError:  # openai >= 3 ships the same API as httpx2 (the cluster's runner env)
    import httpx2 as httpx
from openai import (
    APIStatusError,
    OpenAI,
)

from benchmark_parsing import final_json_payload

# Tokens kept free between prompt and answer when a context cap applies. The
# prompt count comes from the server's own tokenizer, so this only absorbs what
# the count may miss -- a chat-template default the tokenize route does not
# apply, such as an empty thinking block.
CONTEXT_MARGIN = 16
# Attempts at /tokenize before a request is given up. There is no estimate to
# fall back on: a budget fitted to a guessed prompt length either wastes the
# context or overruns it, and either would differ from question to question.
TOKENIZE_ATTEMPTS = 3
# Opt-in: CHEMBENCH_RAW_LOG=<file> appends every call's request and whole
# response (reasoning, usage, provider) to that file, one JSON line per call.
RAW_LOG_LOCK = threading.Lock()

# Named as what must NOT be retried, rather than as what may be. A 401, a 400 or
# a 404 fails identically on every attempt, so retrying one burned 5s + 10s of
# backoff per sample: a wrong API key spent 15s x N before reporting itself.
# Those are the failures worth refusing, and they are a short, closed list.
#
# The inverse -- listing what may be retried -- was tried first and was worse.
# Anything the list did not anticipate became permanently fatal on its first
# occurrence, and one such row is not one lost sample: the runner exits 2 and
# run_sweep deletes the whole sub-benchmark output. A malformed response body
# raising json.JSONDecodeError, which the transport can produce at any time, cost
# a 300-sample tautomer run exactly that way. Retrying a genuine bug three times
# wastes 15 seconds; refusing to retry a transient one discards a paid run.
PERMANENT_STATUS_CODES = {
    400,  # malformed request -- the prompt or parameters, unchanged on a retry
    401,  # bad or missing API key
    403,  # key lacks access to this model
    404,  # no such model
    422,  # request rejected on validation
}


class EmptyResponseError(Exception):
    """A 200 that carried no choice to read.

    OpenRouter returns this while an upstream provider is briefly unavailable.
    It is a transient failure wearing a success code, and unpacking it raised
    IndexError before this was raised explicitly.
    """


class ContextOverflowError(Exception):
    """The prompt alone fills the model's context, so no answer can fit.

    Raised before anything is sent. For a correction request -- the original
    prompt plus a long unreadable answer -- this keeps the first answer, scored
    as unreadable; for a first request it becomes an error row, because a
    question the model cannot be shown has not been answered.
    """


class TokenizerUnavailable(Exception):
    """The server could not count a prompt's tokens, so no budget can be fitted.

    Retried like any transient failure; once retries run out the sample is an
    error row, which the next run asks again.
    """


def is_retryable(error: BaseException) -> bool:
    """Whether another attempt could plausibly succeed.

    Everything is worth one more attempt except the statuses above, which
    describe the request rather than the moment it was sent.
    """
    if isinstance(error, ContextOverflowError):
        return False
    if isinstance(error, APIStatusError):
        return error.status_code not in PERMANENT_STATUS_CODES
    return True


class TaskClient:
    """An OpenAI-compatible client that knows each task's system prompt.

    ``default_system`` is used for a task the prompt table does not cover. It is
    a per-runner value rather than a shared constant because it is not part of
    the cache key -- ``inference_fingerprint`` hashes the prompt *table* -- so a
    shared default could change one sub-benchmark's requests without any run
    noticing the difference.

    Two per-model options exist for older open models served locally, and both
    default to the request every earlier run sent:

    ``merge_system_into_user``  send the system prompt as the opening paragraph
                                of the user message; Mixtral's chat template
                                raises on a system role.
    ``max_context``             the served context length. Each request's
                                ``max_tokens`` is cut to what is left after the
                                prompt, so a 4k-context model is not refused the
                                4096-token enumeration budget outright, and a
                                correction quotes only as much of the unreadable
                                answer as leaves its own budget room.

    One more is for hosted models that count their reasoning in ``max_tokens``:

    ``reasoning_headroom``      tokens added to every request's ``max_tokens``,
                                corrections included. Anthropic models bill
                                thinking and answer against one cap, so the
                                512-token answer budget would cut their
                                reasoning short; Grok's reasoning was never
                                counted against it. With the headroom the
                                answer keeps its usual budget and the reasoning
                                gets room of its own.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        system_prompts: dict,
        default_system: str,
        correction_formats: dict | None = None,
        timeout: float = 60.0,
        reasoning_enabled: bool | None = None,
        merge_system_into_user: bool = False,
        max_context: int | None = None,
        json_mode: bool = True,
        reasoning_effort: str | None = None,
        reasoning_headroom: int | None = None,
    ):
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.reasoning_headroom = reasoning_headroom
        self.system_prompts = system_prompts
        self.default_system = default_system
        self.correction_formats = correction_formats or {}
        self.reasoning_enabled = reasoning_enabled
        self.reasoning_effort = reasoning_effort
        self.merge_system_into_user = merge_system_into_user
        self.max_context = max_context
        # False for a model whose server cannot constrain its output to JSON:
        # no request of its run then asks for it, corrections included.
        self.json_mode = json_mode
        # vLLM serves /tokenize at the server root, beside /v1 rather than under it.
        self._server_root = base_url.rstrip("/").removesuffix("/v1")
        self._http = httpx.Client(timeout=timeout) if max_context is not None else None
        self.tokenize_backoff = 1.0
        # Worker threads share the client; each reads back its own last budget.
        self._local = threading.local()

    def messages(self, prompt: str, task: str | None) -> list[dict]:
        """The chat messages one request sends."""
        system_content = self.system_prompts.get(task) if task else None
        if system_content is None:
            system_content = self.default_system
        if self.merge_system_into_user:
            return [{"role": "user", "content": f"{system_content}\n\n{prompt}"}]
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": prompt},
        ]

    def prompt_tokens(self, model: str, messages: list[dict]) -> int:
        """Tokens the prompt occupies, as the serving model counts them.

        Asked of the server, which applies the model's own chat template and
        tokenizer. The last count is kept per thread, so a retry or the request
        that follows a correction's fitting does not ask again.
        """
        cached = getattr(self._local, "count", None)
        if cached is not None and cached[0] == (model, messages):
            return cached[1]
        for attempt in range(TOKENIZE_ATTEMPTS):
            try:
                response = self._http.post(
                    f"{self._server_root}/tokenize", json={"model": model, "messages": messages}
                )
                response.raise_for_status()
                count = int(response.json()["count"])
                break
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
                failure = error
                time.sleep(self.tokenize_backoff * (attempt + 1))
        else:
            raise TokenizerUnavailable(f"/tokenize failed {TOKENIZE_ATTEMPTS} times: {failure}")
        self._local.count = ((model, messages), count)
        return count

    def fit_max_tokens(self, model: str, messages: list[dict], max_tokens: int) -> int:
        """``max_tokens``, cut so that prompt and answer fit ``max_context``."""
        room = self.max_context - self.prompt_tokens(model, messages) - CONTEXT_MARGIN
        if room < 1:
            raise ContextOverflowError(
                f"the prompt leaves no room for an answer in {self.max_context} tokens"
            )
        return min(max_tokens, room)

    def last_max_tokens(self) -> int | None:
        """The answer budget of the last request this thread sent."""
        return getattr(self._local, "max_tokens", None)

    def last_correction_truncated(self) -> bool:
        """Whether this thread's last correction prompt showed only part of the answer."""
        return getattr(self._local, "correction_truncated", False)

    def _fit_correction(self, model, prompt, original_prompt, bad_response, expected, task,
                        max_tokens) -> str:
        """The correction prompt, with the echoed answer cut so its budget fits.

        Only under a context cap. The unreadable answer the prompt quotes back
        can be thousands of tokens -- an enumeration that ran to its limit -- and
        quoting all of it would leave a 4k-context model no room to answer the
        correction at all. Its beginning is kept, as long a stretch as still
        leaves the full correction budget, and the note says it was cut.
        Raises TokenizerUnavailable if the prompt cannot be measured.
        """

        def fits(text):
            used = self.prompt_tokens(model, self.messages(text, task))
            return used + max_tokens + CONTEXT_MARGIN <= self.max_context

        if fits(prompt):
            return prompt

        def shortened(keep):
            return (
                f"{original_prompt}\n\n"
                f"[Note: your previous response could not be parsed. Its first {keep} of "
                f"{len(bad_response)} characters: {bad_response[:keep]!r}]\n"
                f"Respond ONLY with valid JSON in exactly this format: {expected}"
            )

        low, high = 0, len(bad_response)
        while low < high:  # the longest beginning that still fits
            middle = (low + high + 1) // 2
            if fits(shortened(middle)):
                low = middle
            else:
                high = middle - 1
        prompt = shortened(low)
        # Counted once more, so the request below reads the count from the cache.
        self.prompt_tokens(model, self.messages(prompt, task))
        self._local.correction_truncated = True
        return prompt

    def call_model(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        json_mode: bool = False,
        task: str | None = None,
    ) -> str:
        """Call the model and return the response text. Raises on error."""
        messages = self.messages(prompt, task)
        if self.reasoning_headroom:
            max_tokens += self.reasoning_headroom
        if self.max_context is not None:
            max_tokens = self.fit_max_tokens(model, messages, max_tokens)
        self._local.max_tokens = max_tokens

        kwargs = dict(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=messages,
        )
        if json_mode and self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        reasoning = {}
        if self.reasoning_enabled is not None:
            reasoning["enabled"] = self.reasoning_enabled
        if self.reasoning_effort is not None:
            reasoning["effort"] = self.reasoning_effort
        if reasoning:
            kwargs["extra_body"] = {"reasoning": reasoning}

        response = self._client.chat.completions.create(**kwargs)
        raw_log = os.environ.get("CHEMBENCH_RAW_LOG")
        if raw_log:
            record = {"task": task, "prompt_sha1": hashlib.sha1(prompt.encode()).hexdigest(),
                      "request": kwargs, "response": response.model_dump()}
            with RAW_LOG_LOCK, open(raw_log, "a") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        if not getattr(response, "choices", None):
            raise EmptyResponseError(f"model {model!r} returned no choices")
        message = response.choices[0].message
        content = message.content

        # Some reasoning models put the answer in reasoning_content / reasoning and
        # leave content empty. Take only the JSON object such a field ends with:
        # a model whose budget ran out mid-deliberation leaves prose there, and
        # handing prose to the parser is worse than returning nothing, because the
        # format example the prompt supplies is quoted inside most reasoning and
        # would then be read as the model's own answer at full confidence.
        if not content:
            thinking = getattr(message, "reasoning_content", None) or getattr(
                message, "reasoning", None
            )
            if isinstance(thinking, str):
                content = final_json_payload(thinking)

        if not content:
            print(f"\n    [debug] no answer in content or reasoning for task {task!r}")

        return content.strip() if content else ""

    def call_with_retry(
        self,
        model,
        prompt,
        max_tokens=512,
        temperature=0.0,
        retries=3,
        backoff=5.0,
        json_mode=False,
        task=None,
    ) -> str | None:
        for attempt in range(retries):
            try:
                return self.call_model(
                    model,
                    prompt,
                    max_tokens,
                    temperature=temperature,
                    json_mode=json_mode,
                    task=task,
                )
            except Exception as e:
                if not is_retryable(e):
                    # Returning None, like an exhausted retry: main() still writes
                    # the error row, so neither the result schema nor the cache
                    # changes.
                    print(f"    [failed, not retryable] {type(e).__name__}: {e}")
                    return None
                if attempt < retries - 1:
                    wait = backoff * (attempt + 1)
                    print(f"    [retry {attempt + 1}/{retries}] {e} — waiting {wait}s")
                    time.sleep(wait)
                else:
                    print(f"    [failed] {e}")
                    return None

    def correction_request(
        self,
        model,
        original_prompt: str,
        bad_response: str,
        task: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str | None:
        """Second call when the first response could not be parsed.

        Shows the model its bad response and asks it to re-answer in the format
        the task expects. ``max_tokens`` differs per sub-benchmark -- tautomer
        enumeration needs room to list structures -- and is part of the cache
        key, so each runner passes its own rather than inheriting a default.
        """
        expected = self.correction_formats.get(task, "valid JSON")
        prompt = (
            f"{original_prompt}\n\n"
            f"[Note: your previous response could not be parsed: {bad_response!r}]\n"
            f"Respond ONLY with valid JSON in exactly this format: {expected}"
        )
        self._local.correction_truncated = False
        if self.max_context is not None:
            prompt = self._fit_correction(model, prompt, original_prompt, bad_response,
                                          expected, task, max_tokens)
        return self.call_with_retry(
            model,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            json_mode=True,
            task=task,
        )
