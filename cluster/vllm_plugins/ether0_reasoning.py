"""vLLM reasoning parser for futurehouse/ether0, loaded with

    --reasoning-parser-plugin cluster/vllm_plugins/ether0_reasoning.py --reasoning-parser ether0

ether0 thinks before every answer, between two tokens of its own --
<|think_start|> and <|think_end|> (ids 131072/131073, added but not special,
so they stay in the decoded text) -- and then writes the answer, normally
between <|answer_start|> and <|answer_end|>. None of the parsers vLLM ships
looks for these tokens (deepseek_r1 and qwen3 use <think>, mistral [THINK]).

With this parser the thinking goes to the message's reasoning field, and a
JSON response format -- which every benchmark request carries -- constrains
only what follows <|think_end|>, as it does for gpt-oss-120b with
openai_gptoss. Without it the JSON grammar would start at the first token and
forbid the thinking altogether.

Everything is inherited from vLLM's BaseThinkingReasoningParser, the class its
own <think> parsers are built on: the reasoning is what lies between the two
tokens (from the start, if the start token is missing), the content is what
follows the end token, and reasoning has ended once the end token's id has been
generated -- the point from which structured output applies. The job's smoke
check (cluster/trend_config.py reasoning-smoke) stops the run unless the
reasoning comes back separated and the content parses as JSON.
"""

try:
    from vllm.reasoning import ReasoningParserManager
    from vllm.reasoning.basic_parsers import BaseThinkingReasoningParser
except ImportError as error:  # a vLLM whose reasoning API moved: fail at startup, loudly
    raise ImportError(
        "ether0 reasoning parser: this vLLM has no vllm.reasoning.basic_parsers."
        "BaseThinkingReasoningParser; see cluster/trend_models.yaml (ether0) for the "
        "fallback without a parser"
    ) from error


@ReasoningParserManager.register_module("ether0")
class Ether0ReasoningParser(BaseThinkingReasoningParser):
    """<|think_start|> ... <|think_end|>, then the answer."""

    @property
    def start_token(self) -> str:
        return "<|think_start|>"

    @property
    def end_token(self) -> str:
        return "<|think_end|>"
