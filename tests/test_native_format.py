"""Tests for scripts/native_format.py: the native prompts and the answer-tag parser."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "Branches", ROOT / "scripts", ROOT / "cluster"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import native_format as nf  # noqa: E402

FIRST = {sample["task"]: sample for branch in nf.BRANCHES for sample in nf.load_samples(branch, 1)}


@pytest.mark.parametrize("model", sorted(nf.MODELS))
@pytest.mark.parametrize("task", sorted(nf.TASK_BRANCH))
def test_prompt_has_no_json_and_asks_for_the_tags(model, task):
    sample = FIRST[task]
    text = nf.native_question(sample, model)
    open_tag, close_tag = nf.MODELS[model]["answer"]
    assert "JSON" not in text and "{" not in text and "chain-of-thought" not in text
    assert text.endswith(f"between {open_tag} and {close_tag}.")
    # every worked example now answers in the tags, and the question is unchanged
    examples = sample["input"].split(nf.EXAMPLES_END)[0].count(nf.ARROW)
    assert text.count(f"{nf.ARROW}{open_tag}") == examples
    question = sample["input"].split(nf.EXAMPLES_END)[1][: -len(nf.JSON_TAIL[task])]
    assert question in text


def test_messages_per_model():
    sample = FIRST["chirality_rs"]
    assert [m["role"] for m in nf.messages(sample, "ether0")] == ["user"]
    chemdfm = nf.messages(sample, "chemdfm_r_14b")
    assert chemdfm[0] == {"role": "system", "content": nf.CHEMDFM_R_SYSTEM}
    assert "<answer> </answer>" in nf.CHEMDFM_R_SYSTEM


def parsed(task, text, model="chemdfm_r_14b", finish="stop"):
    return nf.parse(FIRST[task], model, {"text": text, "finish_reason": finish})


def test_ether0_format():
    out = parsed("chirality_rs", "<|think_start|>The centre is R.<|think_end|><|answer_start|>A<|answer_end|>", "ether0")
    assert out["parsed"] == "A" and out["reasoning"] == "The centre is R." and out["parse_source"] == "tag"


def test_last_tag_wins_and_tag_in_reasoning_is_marked():
    out = parsed("chirality_rs", "<think>maybe <answer>B</answer></think>\n<answer>A</answer>")
    assert out["parsed"] == "A" and out["parse_source"] == "tag"
    out = parsed("chirality_rs", "<think>so <answer>B</answer> is it</think>\nDone.")
    assert out["parsed"] == "B" and out["parse_source"] == "tag_in_reasoning"


def test_no_tag_and_cut_answers_are_unreadable():
    out = parsed("chirality_rs", "<think>long reasoning ... the answer is A", finish="length")
    assert out["parsed"] is None and "cut at max_tokens" in out["parse_detail"]
    out = parsed("chirality_rs", "<think>x</think><answer>A", finish="length")
    assert out["parsed"] is None
    out = parsed("chirality_rs", "<think>x</think><answer>A", finish="stop")
    assert out["parsed"] == "A" and out["parse_source"] == "tag_unclosed"


@pytest.mark.parametrize("task, content, expected", [
    ("tautomer_detection", "Yes", "Yes"),
    ("tautomer_detection", "no.", "No"),
    ("tautomer_detection", "They are tautomers: yes", "Yes"),
    ("chirality_rs", "B", "B"),
    ("chirality_rs", "(C)", "C"),
    ("chirality_rs", "S", "B"),           # the option's text
    ("chirality_rs", "R", "A"),
    ("chirality_rs", "\\boxed{A}", "A"),
    ("chirality_enantiomer", "B) Diastereomers", "B"),
    ("chirality_enantiomer", "Diastereomer", "B"),
    ("charge_sign", "Negative", "B"),
    ("charge_comparison", "Atom 1", "A"),
    ("charge_acidic", "[2]", "B"),
    ("tautomer_multi_detection", "C=C1C(C)C(O)=NC2=CC=C(Br)C(Br)C12", "B"),  # the option's SMILES
    ("chirality_count", "12", "12"),
    ("chirality_count", "12 stereocenters", "12"),
    ("charge_ranking", "2, 3, 4, 1", ["2", "3", "4", "1"]),
    ("charge_ranking", "[2] > [3] > [4] > [1]", ["2", "3", "4", "1"]),
    ("chirality_convert", "O=C(O)COc1cccc2c1CC[C@H](CCCOC(c1ccccc1)c1ccccc1)C2", "O=C(O)COc1cccc2c1CC[C@H](CCCOC(c1ccccc1)c1ccccc1)C2"),
    ("tautomer_enumeration", "OC=C.CC=O", "OC=C.CC=O"),
    ("tautomer_enumeration", "OC=C, CC=O", "OC=C\nCC=O"),
])
def test_conversion(task, content, expected):
    out = parsed(task, f"<think>r</think><answer>{content}</answer>")
    assert out["parsed"] == expected


@pytest.mark.parametrize("task, content", [
    ("chirality_rs", "It depends"),
    ("charge_ranking", "2, 3"),
    ("chirality_count", "between 2 and 3"),
    ("tautomer_detection", ""),
])
def test_unusable_tag_content_is_unreadable(task, content):
    assert parsed(task, f"<think>r</think><answer>{content}</answer>")["parsed"] is None


def test_scored_by_the_runner():
    sample = FIRST["charge_ranking"]
    module = nf.runner("charges")
    value = parsed("charge_ranking", "<answer>2, 3, 4, 1</answer>")["parsed"]
    assert module.score(sample, value) == {"correct": True, "kendall_tau": 1.0}
    enum = FIRST["tautomer_enumeration"]
    gt = enum["raw_output"]
    value = parsed("tautomer_enumeration", f"<answer>{gt}</answer>")["parsed"]
    assert nf.runner("tautomers").score(enum, value)["jaccard"] == 1.0


@pytest.mark.parametrize("reasoning, expected", [
    ("... Therefore, the answer is **Yes**.", "Yes"),
    ("Comparing the options, the carboxylic acid's H is the most acidic. Therefore, the answer is **B**.", "B"),
    ("Final answer: 3\n", "3"),
    ("The first answer is A. On reflection the answer is C.", "C"),
    ("No conclusion here.", None),
    (None, None),
])
def test_stated_answer(reasoning, expected):
    assert nf.stated_answer(reasoning) == expected


def test_reasoning_fallback_only_replaces_unreadable_tags():
    sample = FIRST["tautomer_detection"]
    # ether0 put a SMILES in its tag but said Yes in the reasoning
    fields = {"parsed": None, "parse_source": None, "reasoning": "So the answer is **Yes**."}
    assert nf.reasoning_fallback(sample, fields, "stop") == ("Yes", "reasoning: yes/no")
    # a cut answer is not read from its unfinished reasoning
    assert nf.reasoning_fallback(sample, fields, "length")[0] is None
    # a readable tag is kept as it is
    readable = {"parsed": "No", "parse_source": "tag", "reasoning": "the answer is Yes"}
    assert nf.reasoning_fallback(sample, readable, "stop") == ("No", "tag")
