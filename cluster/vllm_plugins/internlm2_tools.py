"""vLLM tool parser for InternLM2-Chat-7B's tool calls, loaded with

    --tool-parser-plugin cluster/vllm_plugins/internlm2_tools.py --tool-call-parser internlm2_lenient

The format is vLLM's own internlm parser's: a call is
<|action_start|><|plugin|>{"name": ..., "parameters": {...}}<|action_end|>,
whatever precedes the first one is the turn's text. vLLM 0.29's parser
(Internlm2ToolParser.extract_tool_calls) raises on a call whose JSON does not
parse, and on a turn with more than one call (it unpacks the split into two);
the server then answers the request with a 400 instead of the model's turn.
InternLM2-Chat-7B's tool runs lost about 40% of their bare and rdkit questions
to that (job 4469153, 2026-10-29).

This parser reads every call of a turn, and returns a turn any of whose calls
does not parse as plain text, as vLLM's hermes parser does: a malformed call is
then the model's failed attempt, which the runner reads as an unreadable answer
and corrects as any other. A turn whose calls all parse comes out exactly as
from vLLM's parser. Streaming is inherited unchanged: the harness does not
stream.
"""

import json

try:
    from vllm.entrypoints.generate.base.protocol import (
        ExtractedToolCallInformation,
        FunctionCall,
        ToolCall,
    )
    from vllm.tool_parsers.abstract_tool_parser import ToolParserManager
    from vllm.tool_parsers.internlm2_tool_parser import Internlm2ToolParser
except ImportError as error:  # a vLLM whose tool-parser API moved: fail at startup, loudly
    raise ImportError(
        "internlm2_lenient tool parser: this vLLM has no Internlm2ToolParser or "
        "ExtractedToolCallInformation where 0.29 has them; see cluster/trend_models.yaml "
        "(internlm2_chat_7b)"
    ) from error

CALL_START = "<|action_start|><|plugin|>"
CALL_END = "<|action_end|>"


def read_calls(model_output: str) -> tuple[str, list[tuple[str, str]]] | None:
    """The turn's text and its (name, JSON arguments) calls; None if any call does not parse."""
    text, *actions = model_output.split(CALL_START)
    calls = []
    for action in actions:
        body = action.split(CALL_END)[0]
        start = body.find("{")
        if start < 0:
            return None
        try:
            call = json.loads(body[start:])
            name = call["name"]
            arguments = call.get("parameters", call.get("arguments", {}))
        except (ValueError, KeyError, TypeError, AttributeError):
            return None
        if not isinstance(name, str):
            return None
        calls.append((name, json.dumps(arguments, ensure_ascii=False)))
    return text, calls


@ToolParserManager.register_module("internlm2_lenient")
class LenientInternlm2ToolParser(Internlm2ToolParser):
    """vLLM's internlm parser, which a malformed or second call no longer makes raise."""

    def extract_tool_calls(self, model_output, request):
        read = read_calls(model_output) if CALL_START in model_output else None
        if read is None:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        text, calls = read
        return ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=[ToolCall(function=FunctionCall(name=name, arguments=arguments))
                        for name, arguments in calls],
            content=text if len(text) > 0 else None,
        )
