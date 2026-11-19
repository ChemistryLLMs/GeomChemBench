"""vLLM tool parser for Intern-S1-mini's tool calls, loaded with

    --tool-parser-plugin cluster/vllm_plugins/intern_s1_tools.py --tool-call-parser intern_s1_lenient

Intern-S1-mini writes InternLM's call format, as its chat template asks:
<|action_start|><|plugin|>{"name": ..., "parameters": {...}}<|action_end|>.
Its tokenizer is a slow one, though, and vLLM's slow detokenizer joins two
special tokens with a space unless the request sets
spaces_between_special_tokens to false (skip_special_tokens, which the
internlm parser turns off, would otherwise do it): the server returned
" <|action_start|> <|plugin|> \n{...} <|action_end|>", which vLLM's internlm
parser, looking for the two tags together, does not read -- and both smoke
tests recorded the model as making no tool call (jobs 4468678 and 4472035,
2026-10-29/30). vLLM's own Kimi-K3 parser turns the spaces off for the same
reason; this one does so on every request that offers the tool.

The calls are then read as cluster/vllm_plugins/internlm2_tools.py reads
InternLM2's: every call of a turn, and a turn any of whose calls does not parse
returned as plain text (vLLM's parser raises there, and the server answers with
a 400). That reading is repeated here rather than imported, so that this
file, whose content the tool runs' cache key hashes, is all of the parser.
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
        "intern_s1_lenient tool parser: this vLLM has no Internlm2ToolParser or "
        "ExtractedToolCallInformation where 0.29 has them; see cluster/trend_models.yaml "
        "(intern_s1_mini)"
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


@ToolParserManager.register_module("intern_s1_lenient")
class LenientInternS1ToolParser(Internlm2ToolParser):
    """vLLM's internlm parser, on text with the tags together and without raising."""

    def adjust_request(self, request):
        request = super().adjust_request(request)
        if request.tools and request.tool_choice != "none" \
                and hasattr(request, "spaces_between_special_tokens"):
            request.spaces_between_special_tokens = False
        return request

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
