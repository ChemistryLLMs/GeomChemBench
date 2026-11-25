import importlib.util
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]

# The Branches modules import each other by bare name, exactly as the runners do
# after their own sys.path.insert. Without this, whether a module loads here
# depends on which earlier load_module call happened to register its dependency
# in sys.modules -- benchmark_client only resolved benchmark_parsing by that
# accident, and loading it first raised ModuleNotFoundError.
if str(ROOT / "Branches") not in sys.path:
    sys.path.insert(0, str(ROOT / "Branches"))


def load_module(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # Registered before exec, as importlib documents: @dataclass resolves its
    # own module through sys.modules, and a module missing from there fails to
    # define the class at all.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cache_helpers = load_module("benchmark_cache", "Branches/benchmark_cache.py")
load_compatible_cache = cache_helpers.load_compatible_cache
merge_current_results = cache_helpers.merge_current_results
rescore_cached_results = cache_helpers.rescore_cached_results
result_metadata = cache_helpers.result_metadata
validation = load_module("benchmark_validation", "Branches/benchmark_validation.py")
holdout = load_module("benchmark_holdout", "Branches/benchmark_holdout.py")
parsing = load_module("benchmark_parsing", "Branches/benchmark_parsing.py")
sampling = load_module("benchmark_sampling", "Branches/benchmark_sampling.py")
tier0 = load_module("tier0_baselines", "Branches/tier0_baselines.py")
runner_helpers = load_module("benchmark_runner", "Branches/benchmark_runner.py")
sweep = load_module("run_sweep", "scripts/run_sweep.py")

INFERENCE_CONFIG = {
    "base_url": "https://example.test/v1",
    "temperature": 0.0,
    "max_tokens": 512,
    "system_prompts": {"demo": "system-v1"},
}
EVALUATOR_VERSION = "test-evaluator-v1"


def sample(sample_id: str, prompt: str = "prompt") -> dict:
    return {
        "sample_id": sample_id,
        "task": "demo",
        "input": prompt,
        "raw_output": "A",
    }


def test_cache_rejects_stale_rows_retries_errors_and_deduplicates(tmp_path):
    samples = [sample("one"), sample("two")]
    compatible = {
        "sample_id": "one",
        "score": {"correct": False},
        "error": False,
        **result_metadata(samples[0], "model-a", INFERENCE_CONFIG, EVALUATOR_VERSION),
    }
    replacement = {**compatible, "score": {"correct": True}}
    compatible_two = {
        "sample_id": "two",
        "score": {"correct": True},
        "error": False,
        **result_metadata(samples[1], "model-a", INFERENCE_CONFIG, EVALUATOR_VERSION),
    }
    rows = [
        {"sample_id": "one", "error": False},  # legacy metadata
        {**compatible, "error": True},  # retry API failures
        compatible,
        replacement,  # last compatible duplicate wins
        {
            "sample_id": "two",
            "error": False,
            **result_metadata(
                sample("two", prompt="old prompt"),
                "model-a",
                INFERENCE_CONFIG,
                EVALUATOR_VERSION,
            ),
        },
        compatible_two,
        {**compatible_two, "error": True},  # latest compatible row forces retry
    ]
    cache_path = tmp_path / "results.jsonl"
    cache_path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    cached, done_ids, stats = load_compatible_cache(
        cache_path, samples, "model-a", INFERENCE_CONFIG
    )

    assert done_ids == {"one"}
    assert cached == [replacement]
    assert stats["loaded"] == 1
    assert stats["duplicates"] == 1
    assert stats["api_errors_to_retry"] == 2
    assert stats["legacy_or_stale"] == 2


def test_cache_fingerprint_includes_inference_parameters(tmp_path):
    selected = [sample("one")]
    row = {
        "sample_id": "one",
        "raw_response": '{"answer": "A"}',
        "error": False,
        **result_metadata(selected[0], "model-a", INFERENCE_CONFIG, EVALUATOR_VERSION),
    }
    cache_path = tmp_path / "results.jsonl"
    cache_path.write_text(json.dumps(row), encoding="utf-8")

    changed = {**INFERENCE_CONFIG, "temperature": 0.5}
    cached, done_ids, stats = load_compatible_cache(cache_path, selected, "model-a", changed)

    assert cached == []
    assert done_ids == set()
    assert stats["legacy_or_stale"] == 1


def test_cached_raw_response_is_rescored_with_current_evaluator():
    selected = [sample("one")]
    cached = [
        {
            "sample_id": "one",
            "task": "demo",
            "raw_response": '{"answer": "A"}',
            "parsed": None,
            "score": {"correct": False},
            "error": False,
            "evaluator_version": "old",
        }
    ]

    rescored = rescore_cached_results(
        cached,
        selected,
        # The rescorer passes the question text too, so an echoed prompt can
        # be recognised as an echo rather than read as an answer.
        lambda raw, task, prompt=None: (json.loads(raw)["answer"], "json"),
        lambda selected_sample, parsed: {"correct": parsed == selected_sample["raw_output"]},
        EVALUATOR_VERSION,
    )

    assert rescored[0]["parsed"] == "A"
    assert rescored[0]["score"] == {"correct": True}
    assert rescored[0]["parse_source"] == "json"
    assert rescored[0]["evaluator_version"] == EVALUATOR_VERSION


def test_merge_uses_new_result_and_current_sample_order():
    samples = [sample("one"), sample("two")]
    cached = [{"sample_id": "one", "value": "old"}]
    new = [
        {"sample_id": "two", "value": "second"},
        {"sample_id": "one", "value": "new"},
    ]

    assert merge_current_results(cached, new, samples) == [new[1], new[0]]


def test_tautomer_enumeration_reports_exact_match_and_distinct_overlap_metrics():
    runner = load_module("tautomer_runner", "Branches/tautomers/benchmark/run_benchmark.py")
    sample_data = {
        "task": "tautomer_enumeration",
        "raw_output": "CC=O.OC=C",
    }

    exact = runner.score(sample_data, "OC=C\nCC=O")
    partial = runner.score(sample_data, "CC=O")

    assert exact["correct"] is True
    assert exact["f1"] == 1.0
    assert exact["jaccard"] == 1.0
    assert partial["correct"] is False
    assert partial["f1"] != partial["jaccard"]


def test_tautomer_json_parser_handles_bracket_atoms_and_rejects_malformed_json():
    runner = load_module(
        "tautomer_runner_brackets", "Branches/tautomers/benchmark/run_benchmark.py"
    )
    raw = 'Result: {"smiles": ["C[N+](C)(C)C", "C[O-]"]}'

    assert runner.parse_answer(raw, "tautomer_enumeration") == "C[N+](C)(C)C\nC[O-]"
    assert runner.parse_answer('{"smiles": ["C[N+]"', "tautomer_enumeration") is None


def test_ideal_reference_json_parses_for_every_enumeration_sample():
    runner = load_module(
        "tautomer_runner_reference", "Branches/tautomers/benchmark/run_benchmark.py"
    )
    benchmark_path = ROOT / "Branches/tautomers/benchmark/benchmark.json"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    enumeration = [item for item in benchmark if item["task"] == "tautomer_enumeration"]

    for item in enumeration:
        ground_truth = item.get("ground_truth_smiles") or item["raw_output"].split(".")
        parsed = runner.parse_answer(json.dumps({"smiles": ground_truth}), item["task"])
        assert runner.score(item, parsed)["correct"] is True


def test_tautomer_mcq_answers_are_balanced_but_not_index_predictable(monkeypatch):
    """Balance must not come from a round-robin that leaks the key.

    ``raw_output == "ABCD"[(index - 1) % 4]`` held for all 5000 committed MCQ
    samples, so the published file carried its own answer key as a function of
    sample number.
    """
    builder = load_module("tautomer_builder", "Branches/tautomers/benchmark/build_benchmark.py")
    groups = {
        index: {"smiles": [f"query-{index}", f"answer-{index}"], "sources": "test"}
        for index in range(64)
    }
    monkeypatch.setattr(
        builder,
        "hard_negatives",
        lambda *args, **kwargs: (
            ["distractor-1", "distractor-2", "distractor-3"],
            "formula_matched",
        ),
    )

    built = builder.build_mcq(groups, {}, n_samples=64, seed=7)

    assert Counter(item["raw_output"] for item in built) == Counter(
        {"A": 16, "B": 16, "C": 16, "D": 16}
    )
    round_robin = ["ABCD"[index % 4] for index in range(len(built))]
    assert [item["raw_output"] for item in built] != round_robin


def test_large_tautomer_tasks_reuse_groups_without_repeating_queries(monkeypatch):
    builder = load_module(
        "tautomer_builder_large_tasks", "Branches/tautomers/benchmark/build_benchmark.py"
    )
    groups = {
        1: {"smiles": ["q1", "a1"], "sources": "test"},
        2: {"smiles": ["q2", "a2"], "sources": "test"},
    }
    monkeypatch.setattr(
        builder,
        "hard_negatives",
        lambda *args, **kwargs: (["d1", "d2", "d3"], "formula_matched"),
    )

    built = builder.build_mcq(groups, {}, n_samples=4, seed=7)

    assert len(built) == 4
    assert len({item["sample_id"] for item in built}) == 4
    assert len({(item["tautomer_group"], item["raw_input"]) for item in built}) == 4

    enumeration = builder.build_enumeration(
        {1: {"smiles": ["CC=O", "C=CO"], "sources": "test"}},
        n_samples=2,
        min_taut=2,
        max_taut=100,
        seed=7,
    )
    assert len(enumeration) == 2
    assert {item["raw_input"] for item in enumeration} == {"CC=O", "C=CO"}


def test_balanced_positions_keep_counts_and_drop_the_index_correlation():
    import random

    positions = sampling.balanced_positions(40, 4, random.Random(0))

    assert Counter(positions) == Counter({0: 10, 1: 10, 2: 10, 3: 10})
    assert positions != [index % 4 for index in range(40)]


def test_enumeration_ground_truth_is_complete_rdkit_set():
    builder = load_module(
        "tautomer_builder_enumeration", "Branches/tautomers/benchmark/build_benchmark.py"
    )
    groups = {1: {"smiles": ["CC=O", "C=CO"], "sources": "test"}}

    built = builder.build_enumeration(groups, n_samples=1, min_taut=2, max_taut=100, seed=1)

    assert len(built) == 1
    item = built[0]
    assert item["ground_truth_smiles"] == validation.enumerate_rdkit_tautomers(item["raw_input"])
    assert item["enumeration_engine"] == validation.TAUTOMER_ENUMERATOR_NAME


def test_load_groups_canonicalizes_and_removes_structural_duplicates(tmp_path):
    builder = load_module(
        "tautomer_builder_groups", "Branches/tautomers/benchmark/build_benchmark.py"
    )
    csv_path = tmp_path / "groups.csv"
    csv_path.write_text(
        "tautomer_group,smiles,sources\n"
        "1,CCO,test\n"
        "1,C(C)O,test\n"
        "1,CC=O,test\n"
        "2,CCO,test\n"
        "2,C(C)O,test\n",
        encoding="utf-8",
    )

    groups, formula_index = builder.load_groups(csv_path)

    assert groups[1]["smiles"] == ["CCO", "CC=O"]
    assert 2 not in groups
    # CCO and CC=O do not share a molecular formula, so this is not a tautomer
    # group and must never be offered as a formula-matched negative.
    assert formula_index == {}


def test_tautomer_validator_rejects_duplicate_structures():
    pair = ["CCO", "C(C)O"]
    sample_data = {
        "schema_version": validation.TAUTOMER_SCHEMA_VERSION,
        "sample_id": "duplicate.test.1",
        "task": "tautomer_detection",
        "pair_smiles": pair,
        "raw_input": json.dumps(pair),
        "raw_output": "No",
        "pair_kind": "formula_matched",
        "input": f"<SMILES_1> {pair[0]} </SMILES_1> <SMILES_2> {pair[1]} </SMILES_2>",
    }

    try:
        validation.validate_tautomer_benchmark([sample_data])
    except ValueError as error:
        assert "same molecular structure" in str(error)
    else:
        raise AssertionError("validator accepted a duplicate tautomer pair")


def test_charge_atom_maps_preserve_charge_calculation_indices():
    builder = load_module("charge_builder", "Branches/charges/benchmark/build_benchmark.py")
    mol, mol_h, charges = builder.compute_gasteiger("Nc1ccc(O)cc1")
    info = {
        "smiles": builder.Chem.MolToSmiles(mol),
        "mol": mol,
        "mol_h": mol_h,
        "charges": charges,
        "heavy_charges": builder.heavy_atom_charges(mol_h, charges),
        "sources": "test",
    }
    original_indices = [0, 1, 2, 3]

    mapped_smiles, map_to_index, _, mapped_charges = builder._build_mapped_mol(
        info, original_indices
    )
    reparsed = builder.Chem.MolFromSmiles(mapped_smiles)
    symbol_by_map = {
        atom.GetAtomMapNum(): atom.GetSymbol()
        for atom in reparsed.GetAtoms()
        if atom.GetAtomMapNum()
    }

    for map_number, original_index in map_to_index.items():
        assert symbol_by_map[map_number] == mol.GetAtomWithIdx(original_index).GetSymbol()
        assert mapped_charges[str(map_number)] == round(info["heavy_charges"][original_index], 8)


def test_gasteiger_rejects_any_nonfinite_charge(monkeypatch):
    builder = load_module(
        "charge_builder_nonfinite", "Branches/charges/benchmark/build_benchmark.py"
    )

    def set_nan(molecule):
        for atom in molecule.GetAtoms():
            atom.SetDoubleProp("_GasteigerCharge", math.nan)

    monkeypatch.setattr(builder.AllChem, "ComputeGasteigerCharges", set_nan)

    assert builder.compute_gasteiger("CCO") is None


def test_full_charge_ranking_rejects_small_adjacent_gaps():
    builder = load_module("charge_builder_gap", "Branches/charges/benchmark/build_benchmark.py")
    mol = builder.Chem.MolFromSmiles("CCCC")
    info = {
        "mol": mol,
        "heavy_charges": {0: -0.30, 1: -0.24, 2: -0.23, 3: 0.10},
    }

    assert builder.select_4_heavy_atoms(info) is not None
    assert builder.select_4_heavy_atoms(info, require_full_ranking=True) is None


def _acidic_info(builder, smiles: str) -> dict:
    mol, mol_h, charges = builder.compute_gasteiger(smiles)
    return {
        "smiles": builder.Chem.MolToSmiles(mol),
        "mol": mol,
        "mol_h": mol_h,
        "charges": charges,
        "heavy_charges": builder.heavy_atom_charges(mol_h, charges),
        "sources": "test",
    }


def test_acidic_offers_four_options_and_every_one_is_a_real_labelled_atom():
    """Four choices, all of them atoms the molecule actually has.

    Padding a shorter list with invented atoms would have been readable without
    any chemistry -- an option whose map number is absent from the SMILES is
    never the answer -- so it would have moved the printed chance level from
    43.3% to 25% while leaving the real one untouched.
    """
    builder = load_module("charge_builder_acidic", "Branches/charges/benchmark/build_benchmark.py")
    built = builder.build_charge_acidic([_acidic_info(builder, "NNC(=O)NO")], n_samples=1, seed=3)

    assert len(built) == 1
    item = built[0]
    assert item["n_options"] == 4
    assert set(item["h_charges"]) == {"1", "2", "3", "4"}
    assert set(item["donor_types"]) == {"1", "2", "3", "4"}
    for label in ("1", "2", "3", "4"):
        assert item["raw_input"].count(f":{label}]") == 1
    # The keyed letter is the atom carrying the highest H charge of the four.
    answer_map = str("ABCD".index(item["raw_output"]) + 1)
    assert item["h_charges"][answer_map] == max(item["h_charges"].values())


def test_acidic_skips_a_molecule_without_four_distinct_donors():
    """Carbamic acid has two donor atoms, so it can no longer pose the question."""
    builder = load_module("charge_builder_acidic", "Branches/charges/benchmark/build_benchmark.py")
    assert (
        builder.build_charge_acidic([_acidic_info(builder, "NC(=O)O")], n_samples=1, seed=3) == []
    )


def test_charge_validator_rejects_legacy_acidic_schema():
    legacy = {
        "sample_id": "charge_acidic.test.1",
        "task": "charge_acidic",
        "raw_input": "NC(=O)O",
        "raw_output": "A",
    }

    try:
        validation.validate_charge_benchmark([legacy])
    except ValueError as error:
        assert validation.CHARGE_SCHEMA_VERSION in str(error)
    else:
        raise AssertionError("validator accepted the legacy charge schema")


def test_charge_validator_rejects_nonfinite_values_and_ambiguous_ranking():
    base = {
        "schema_version": validation.CHARGE_SCHEMA_VERSION,
        "sample_id": "charge_ranking.test.bad",
        "task": "charge_ranking",
        "raw_input": "[CH3:1][CH2:2][CH2:3][CH3:4]",
        "raw_output": '["1", "2", "3", "4"]',
    }
    nonfinite = {**base, "atom_charges": {"1": -0.3, "2": math.nan, "3": 0.1, "4": 0.2}}
    ambiguous = {
        **base,
        "atom_charges": {"1": -0.30, "2": -0.29, "3": 0.10, "4": 0.20},
    }

    for item, expected in ((nonfinite, "finite"), (ambiguous, "less than")):
        try:
            validation.validate_charge_benchmark([item])
        except ValueError as error:
            assert expected in str(error)
        else:
            raise AssertionError("charge validator accepted invalid ranking metadata")


def test_validators_reject_duplicate_sample_ids():
    data = json.loads(
        (ROOT / "Branches/charges/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    duplicate = [data[0], dict(data[0])]

    try:
        validation.validate_charge_benchmark(duplicate)
    except ValueError as error:
        assert "duplicate sample_id" in str(error)
    else:
        raise AssertionError("validator accepted duplicate sample identifiers")


def test_chirality_validator_recomputes_rs_ground_truth():
    data = json.loads(
        (ROOT / "Branches/chirality/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    original = next(item for item in data if item["task"] == "chirality_rs")
    corrupted = dict(original)
    corrupted["raw_output"] = "B" if original["raw_output"] != "B" else "A"

    try:
        validation.validate_chirality_benchmark([corrupted])
    except ValueError as error:
        assert "answer" in str(error)
    else:
        raise AssertionError("validator accepted a flipped chirality answer")


def test_exact_sample_count_rejects_silent_underbuilds():
    try:
        validation.require_exact_sample_count([{"sample_id": "one"}], 2, "demo")
    except RuntimeError as error:
        assert "requested 2" in str(error)
        assert "built 1" in str(error)
    else:
        raise AssertionError("underfilled task was accepted")


def test_committed_benchmark_artifacts_pass_strict_validation():
    tautomer = json.loads(
        (ROOT / "Branches/tautomers/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    charge = json.loads(
        (ROOT / "Branches/charges/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    chirality = json.loads(
        (ROOT / "Branches/chirality/benchmark/benchmark.json").read_text(encoding="utf-8")
    )

    validation.validate_tautomer_benchmark(tautomer)
    validation.validate_charge_benchmark(charge)
    validation.validate_chirality_benchmark(chirality)


def test_sweep_failure_removes_stale_final_json(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    stale = results_dir / "model-a_2ppt.json"
    stale.write_text('{"old": true}', encoding="utf-8")
    monkeypatch.setattr(
        sweep.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=1)
    )

    ok = sweep.run_one("demo", tmp_path, "model-a", limit=2, dry=False)

    assert ok is False
    assert not stale.exists()


def test_force_cache_cleanup_removes_json_and_jsonl(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    final = results_dir / "model-a_2ppt.json"
    cache = results_dir / "model-a_2ppt.jsonl"
    final.write_text("{}", encoding="utf-8")
    cache.write_text("{}", encoding="utf-8")

    sweep.clear_cache(tmp_path, "model-a", 2)

    assert not final.exists()
    assert not cache.exists()


def test_summary_loader_rejects_legacy_or_incomplete_results(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    result_path = results_dir / "model-a_2ppt.json"
    result_path.write_text(
        json.dumps({"model": "model-a", "summary": {"demo": {"accuracy": 1.0}}}),
        encoding="utf-8",
    )
    (tmp_path / "benchmark.json").write_text(
        json.dumps([{"task": "demo"}, {"task": "demo"}]), encoding="utf-8"
    )
    monkeypatch.setattr(sweep, "BENCHMARKS", {"demo": tmp_path})
    monkeypatch.setattr(sweep, "_ARTIFACT_INDEX", {})

    assert sweep.load_summary("demo", "model-a", 2) == {}

    complete = {
        "model": "model-a",
        "results": [
            {"sample_id": "one", "task": "demo", "score": {"correct": True}},
            {"sample_id": "two", "task": "demo", "score": {"correct": True}},
        ],
        "summary": {
            "demo": {"accuracy": 1.0},
            "coverage": {"requested": 2, "scored": 2, "api_errors": 0},
        },
    }
    result_path.write_text(json.dumps(complete), encoding="utf-8")
    assert sweep.load_summary("demo", "model-a", 2) == complete["summary"]


def test_sweep_main_returns_nonzero_when_any_runner_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "BENCHMARKS", {"demo": tmp_path})
    monkeypatch.setattr(sweep, "run_one", lambda *args, **kwargs: False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_sweep.py", "--models", "model-a", "--bench", "demo", "--limit", "2"],
    )

    assert sweep.main() == 1


def test_dry_force_does_not_delete_or_create_files(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    final = results_dir / "model-a_2ppt.json"
    cache = results_dir / "model-a_2ppt.jsonl"
    final.write_text("{}", encoding="utf-8")
    cache.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sweep, "BENCHMARKS", {"demo": tmp_path})
    monkeypatch.setattr(sweep, "build_table", lambda *args: [])
    monkeypatch.setattr(sweep, "print_table", lambda *args: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_sweep.py",
            "--models",
            "model-a",
            "--bench",
            "demo",
            "--limit",
            "2",
            "--dry",
            "--force",
        ],
    )

    assert sweep.main() == 0
    assert final.read_text(encoding="utf-8") == "{}"
    assert cache.read_text(encoding="utf-8") == "{}"


def test_find_taut_processes_all_rows_and_refuses_implicit_overwrite(tmp_path):
    finder = load_module("find_taut_safe", "Branches/tautomers/raw_data/find_taut.py")
    source = tmp_path / "source.csv"
    output = tmp_path / "output.csv"
    source.write_text("CC=O\nC=CO\nCCC\n" * 40, encoding="utf-8")

    result, _ = finder.find_tautomers(source, output)

    assert len(result) == 120
    try:
        finder.find_tautomers(source, output)
    except FileExistsError:
        pass
    else:
        raise AssertionError("find_tautomers overwrote an existing dataset implicitly")


def test_structured_chirality_pair_preserves_salt_components():
    baseline = load_module("ml_baseline_pairs", "ml_baseline/run_ml.py")
    pair = ["C[C@H](O)Cl.[Na+]", "C[C@@H](O)Cl.[Na+]"]
    item = {"pair_smiles": pair}

    assert baseline.structured_pair(item) == tuple(pair)
    assert baseline.structured_pair({"raw_input": ".".join(pair)}) is None


def _ecfp4(smiles: str):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def test_tautomer_negatives_share_the_query_molecular_formula():
    """Tautomers are isomers, so a formula mismatch answers the question for free.

    Before this constraint, "same molecular formula -> Yes" alone scored 88.9%
    on detection and 76.2% on the MCQ task, neither of which needs chemistry.
    """
    data = json.loads(
        (ROOT / "Branches/tautomers/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    detection = [item for item in data if item["task"] == "tautomer_detection"]
    negatives = [item for item in detection if item["raw_output"] == "No"]
    matched = sum(1 for item in negatives if item["pair_kind"] == "formula_matched")

    assert matched / len(negatives) > 0.9
    for item in negatives[:200]:
        if item["pair_kind"] != "formula_matched":
            continue
        first, second = item["pair_smiles"]
        assert validation.molecular_formula(first) == validation.molecular_formula(second)


def test_tautomer_mcq_distractors_are_structurally_close_to_the_query():
    """Committed distractors must stay far from random-sampling similarity.

    A silent fallback to random distractors would not change sample counts,
    schema, or MCQ balance, so validate_tautomer_benchmark would not catch it.
    """
    from rdkit import DataStructs

    data = json.loads(
        (ROOT / "Branches/tautomers/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    mcq = [item for item in data if item["task"] == "tautomer_multi_detection"]
    stride = max(1, len(mcq) // 40)
    sample_indices = list(range(0, len(mcq), stride))[:40]

    distractor_sims = []
    random_sims = []
    for idx in sample_indices:
        item = mcq[idx]
        query_fp = _ecfp4(item["raw_input"])
        distractors = [smi for label, smi in item["choices"].items() if label != item["raw_output"]]
        distractor_sims.extend(
            DataStructs.TanimotoSimilarity(query_fp, _ecfp4(smi)) for smi in distractors
        )
        random_other = mcq[(idx + len(mcq) // 2) % len(mcq)]["raw_input"]
        random_sims.append(DataStructs.TanimotoSimilarity(query_fp, _ecfp4(random_other)))

    mean_distractor = sum(distractor_sims) / len(distractor_sims)
    mean_random = sum(random_sims) / len(random_sims)

    assert mean_distractor > 3 * mean_random
    assert mean_distractor > 0.3


def test_chirality_structurally_different_pairs_are_closer_than_random_pairs():
    """Same regression guard, for the chirality 'C' (hard-negative) class."""
    from rdkit import DataStructs

    data = json.loads(
        (ROOT / "Branches/chirality/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    hard_negatives = [
        item
        for item in data
        if item["task"] == "chirality_enantiomer" and item["raw_output"] == "C"
    ]
    stride = max(1, len(hard_negatives) // 40)
    sample_items = hard_negatives[::stride][:40]

    pair_sims = [
        DataStructs.TanimotoSimilarity(_ecfp4(a), _ecfp4(b))
        for a, b in (item["pair_smiles"] for item in sample_items)
    ]
    half = len(sample_items) // 2
    random_sims = [
        DataStructs.TanimotoSimilarity(
            _ecfp4(sample_items[i]["pair_smiles"][0]),
            _ecfp4(sample_items[(i + half) % len(sample_items)]["pair_smiles"][1]),
        )
        for i in range(len(sample_items))
    ]

    mean_pair = sum(pair_sims) / len(pair_sims)
    mean_random = sum(random_sims) / len(random_sims)

    assert mean_pair > 2 * mean_random
    assert mean_pair > 0.2


def test_chirality_enantiomer_classes_are_not_separable_by_stereocentre_count():
    """Class B needs two centres; class A must not be sourced more widely.

    Sourcing A from the whole pool let a topology-only rule exclude B whenever
    a molecule had exactly one centre, lifting the shortcut to 82.9% against a
    genuine ceiling of 66.7%.
    """
    from rdkit import Chem

    data = json.loads(
        (ROOT / "Branches/chirality/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    pairs = [item for item in data if item["task"] == "chirality_enantiomer"]
    stride = max(1, len(pairs) // 300)
    single_centre_labels = set()
    for item in pairs[::stride]:
        mol = Chem.MolFromSmiles(item["pair_smiles"][0])
        centres = Chem.FindMolChiralCenters(
            mol, includeUnassigned=True, force=True, useLegacyImplementation=True
        )
        if len(centres) <= 1:
            single_centre_labels.add(item["raw_output"])

    assert single_centre_labels <= {"C"}


def test_parser_ignores_an_echoed_option_list():
    """Restating the choices is not an answer.

    The old "last A-D letter anywhere" fallback scored an echoed option list as
    a real answer, biasing results toward the last listed option and driving the
    parse-failure counter to zero.
    """
    echoed = "The question is:\nA) Positive\nB) Negative\nPlease clarify."

    value, source = parsing.parse_choice(echoed, {"A", "B"})
    assert value is None
    assert source is None

    value, source = parsing.parse_choice('{"answer": "A"}', {"A", "B"})
    assert (value, source) == ("A", parsing.SOURCE_JSON)

    value, source = parsing.parse_choice("after some reasoning the answer is B", {"A", "B"})
    assert (value, source) == ("B", parsing.SOURCE_FALLBACK)


def test_parser_keeps_a_terse_single_line_answer():
    """One lettered line is an answer; two or more are an echoed list.

    Blanking every ``^[A-Z][).:]`` line turned ``B) Negative`` — terse but
    unambiguous — into a parse failure scored as incorrect, which hides a
    correct answer instead of reporting it.
    """
    for terse in ("B) Negative", "B. Negative", "B: Negative"):
        assert parsing.parse_choice(terse, {"A", "B"}) == ("B", parsing.SOURCE_FALLBACK)

    # Two distinct option letters make it a list again, so nothing is recovered.
    assert parsing.parse_choice("A) Positive\nB) Negative", {"A", "B"}) == (None, None)


def test_parser_reads_answers_out_of_nested_json():
    nested = 'prose {"result": {"answer": "C"}} trailing'

    assert parsing.extract_json_field(nested, "answer") == "C"
    assert parsing.parse_choice(nested, set("ABCD"))[0] == "C"


def test_validation_stamp_is_reused_until_the_artifact_changes(tmp_path):
    calls = []

    def validator(samples):
        calls.append(len(samples))

    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps([{"sample_id": "one"}]), encoding="utf-8")
    samples = json.loads(path.read_text(encoding="utf-8"))

    assert validation.validate_cached(path, samples, validator) is True
    assert validation.validate_cached(path, samples, validator) is False
    assert calls == [1]

    path.write_text(json.dumps([{"sample_id": "one"}, {"sample_id": "two"}]), encoding="utf-8")
    changed = json.loads(path.read_text(encoding="utf-8"))
    assert validation.validate_cached(path, changed, validator) is True
    assert calls == [1, 2]


def test_generate_chiral_data_refuses_to_clobber_a_committed_pool(tmp_path, monkeypatch):
    """The pool feeds every artifact; silently regenerating it breaks reproducibility."""
    generator = load_module(
        "generate_chiral_data", "Branches/chirality/raw_data/generate_chiral_data.py"
    )
    source = tmp_path / "input.smi"
    source.write_text("CCO\n", encoding="utf-8")
    existing = tmp_path / "chiral.csv"
    existing.write_text("smiles\n", encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_chiral_data.py",
            "--input",
            str(source),
            "--output",
            str(existing),
            "--achiral_output",
            str(tmp_path / "achiral.csv"),
        ],
    )
    try:
        generator.main()
    except SystemExit as error:
        assert error.code == 1
    else:
        raise AssertionError("generator overwrote an existing pool")
    assert existing.read_text(encoding="utf-8") == "smiles\n"


def test_generate_chiral_data_reads_one_column_smi_by_default(tmp_path):
    generator = load_module(
        "generate_chiral_data_single_column", "Branches/chirality/raw_data/generate_chiral_data.py"
    )
    source = tmp_path / "input.smi"
    source.write_text("CCO\nCCN\n", encoding="utf-8")

    assert list(generator.iter_smiles(source, smiles_col=None, limit=None)) == ["CCO", "CCN"]


def test_tier0_measures_every_task_it_defines():
    """evaluate() skips a missing artifact, so a green run can mean 3 of 11.

    Asserting only that the report is non-empty made the guard shrink silently
    to whatever happened to be on disk.
    """
    report = tier0.evaluate()

    assert {entry["task"] for entry in report} == set(tier0.RULES)


def test_no_task_is_solvable_by_a_rule_that_does_no_chemistry():
    """Tier-0 guard: a task whose label is recoverable from a surface feature.

    Schema validation cannot see this class of failure — the artifact stays
    well-formed while the task stops measuring what it claims.
    """
    report = tier0.evaluate()
    assert report, "no benchmark artifacts found"

    over = [entry for entry in report if entry.get("over_limit")]
    assert not over, "shortcut exceeds its limit: " + ", ".join(
        f"{entry['task']}={entry['shortcut_score']:.3f} (limit {entry['limit']}, {entry['rule']})"
        for entry in over
    )


def test_tautomer_few_shot_examples_are_chemically_valid():
    """The worked examples are prepended to every prompt, so they must hold up.

    Two defects of this kind shipped in 10,000 prompts: a "No" pair written as
    two spellings of one molecule (``CCO`` / ``OCC``, both canonicalizing to
    ``CCO``), which teaches "identical -> No" rather than "isomer but not a
    tautomer -> No"; and an MCQ distractor (``C=CO``) that canonicalizes to the
    query ``OC=C`` — the exact condition validate_tautomer_benchmark rejects in
    a real sample.
    """
    builder = load_module("tautomer_few_shot", "Branches/tautomers/benchmark/build_benchmark.py")

    def tautomers_of(smiles):
        enumerated = validation.enumerate_rdkit_tautomers(smiles)
        assert enumerated is not None, f"enumeration did not complete for {smiles}"
        return set(enumerated)

    pairs = re.findall(
        r"<SMILES_1> (\S+) </SMILES_1> <SMILES_2> (\S+) </SMILES_2> → \{\"answer\": \"(Yes|No)\"\}",
        builder.FEW_SHOT_BINARY,
    )
    assert len(pairs) == 2, "expected one worked Yes example and one No example"
    for first, second, label in pairs:
        canonical_first = validation.canonical_smiles(first)
        canonical_second = validation.canonical_smiles(second)
        assert canonical_first and canonical_second, f"invalid SMILES in {first}/{second}"
        assert canonical_first != canonical_second, (
            f"{first}/{second} are the same molecule, so the example does not "
            f"demonstrate a {label!r} answer"
        )
        # Both classes share a formula: that is the point the example must make.
        assert validation.molecular_formula(first) == validation.molecular_formula(second)
        related = canonical_second in tautomers_of(first)
        assert related is (label == "Yes"), f"{first}/{second} contradicts its {label!r} key"

    query = re.search(r"is a tautomer of <SMILES> (\S+) </SMILES>", builder.FEW_SHOT_MCQ).group(1)
    options = dict(re.findall(r"^  ([A-D])\) (\S+)$", builder.FEW_SHOT_MCQ, re.MULTILINE))
    keyed = re.search(r'\{"answer": "([A-D])"\}', builder.FEW_SHOT_MCQ).group(1)
    assert len(options) == 4 and keyed in options

    canonical_query = validation.canonical_smiles(query)
    query_tautomers = tautomers_of(query)
    canonical_options = {
        label: validation.canonical_smiles(smiles) for label, smiles in options.items()
    }
    assert all(canonical_options.values()), "invalid SMILES among the worked choices"
    assert len(set(canonical_options.values())) == 4, "the worked choices are not distinct"

    for label, canonical in canonical_options.items():
        assert canonical != canonical_query, f"choice {label} is the query molecule itself"
        assert validation.molecular_formula(options[label]) == validation.molecular_formula(query)
        assert (canonical in query_tautomers) is (label == keyed), (
            f"choice {label} contradicts the worked answer {keyed!r}"
        )


def _synthetic_rs_pool(n_r: int, n_s: int) -> list[dict]:
    """A pool whose only relevant property is its R/S composition."""
    return [
        {
            "smiles": f"{config}{index}",
            "n_centers": 1,
            "rs_config": [{"atom_idx": 0, "config": config}],
            "sources": "synthetic",
        }
        for config, count in (("R", n_r), ("S", n_s))
        for index in range(count)
    ]


def test_chirality_rs_classes_stay_balanced_instead_of_absorbing_a_shortfall():
    """A thin R/S pool must fail, not quietly turn the task into "answer No".

    Deriving the "No" quota as the remainder kept the total on target while the
    label mix collapsed: 300k questions against 69k single-centre molecules came
    out 77% "No", a distribution a constant answer beats.
    """
    builder = load_module("chirality_builder_rs", "Branches/chirality/benchmark/build_benchmark.py")
    achiral = [f"achiral{index}" for index in range(1000)]

    balanced = builder.build_rs(_synthetic_rs_pool(200, 200), 300, seed=1, achiral_smiles=achiral)
    assert len(balanced) == 300
    assert Counter(item["raw_output"] for item in balanced) == {"A": 100, "B": 100, "C": 100}

    try:
        builder.build_rs(_synthetic_rs_pool(50, 200), 300, seed=1, achiral_smiles=achiral)
    except RuntimeError as error:
        assert "'R'" in str(error)
        assert "50" in str(error)
    else:
        raise AssertionError("an R/S shortfall was absorbed by the 'No' class")

    try:
        builder.build_rs(_synthetic_rs_pool(200, 200), 300, seed=1, achiral_smiles=achiral[:10])
    except RuntimeError as error:
        assert "'No'" in str(error)
    else:
        raise AssertionError("an undersized achiral pool was accepted")


def test_bench_filter_restricts_the_reported_columns():
    """--bench must not report the two sub-benchmarks it did not run.

    Their result files are still on disk from an earlier sweep, so an
    unfiltered table presents stale numbers as part of this run.
    """
    tautomer_only = sweep.columns_for(["tautomers"])

    assert {sweep.bench_of(column[0]) for column in tautomer_only} == {"tautomers"}
    assert len(tautomer_only) < len(sweep.COLUMNS)
    assert sweep.columns_for(list(sweep.BENCHMARKS)) == sweep.COLUMNS


def test_partial_sweep_writes_beside_the_full_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "ROOT", tmp_path)

    full = sweep.summary_path(100, list(sweep.BENCHMARKS))
    partial = sweep.summary_path(100, ["tautomers"])

    assert full.name == "results_summary_100ppt.json"
    assert partial != full


def test_unreadable_results_leave_the_previous_summary_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    columns = sweep.columns_for(["tautomers"])
    previous = sweep.summary_path(100, ["tautomers"])
    previous.parent.mkdir(parents=True, exist_ok=True)
    previous.write_text('[{"model": "trusted"}]', encoding="utf-8")

    empty = [{"model": "model-a", **{column[2]: (None, column[3]) for column in columns}}]
    sweep.save_summary_json(empty, 100, ["tautomers"], columns)
    assert json.loads(previous.read_text(encoding="utf-8")) == [{"model": "trusted"}]

    measured = [{"model": "model-a", **{column[2]: (0.5, column[3]) for column in columns}}]
    sweep.save_summary_json(measured, 100, ["tautomers"], columns)
    assert json.loads(previous.read_text(encoding="utf-8"))[0]["model"] == "model-a"


def test_summary_loader_rejects_a_result_file_from_another_model(tmp_path, monkeypatch):
    """A renamed or mis-copied JSON must not be reported under this model.

    The filename carries the config key while the payload carries the API slug,
    so the two are tied together through conf/model/<key>.yaml.
    """
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    config_dir = tmp_path / "conf" / "model"
    config_dir.mkdir(parents=True)
    (config_dir / "model-a.yaml").write_text("name: vendor/model-a\n", encoding="utf-8")
    (tmp_path / "benchmark.json").write_text(json.dumps([{"task": "demo"}]), encoding="utf-8")
    payload = {
        "model": "vendor/model-b",
        "results": [{"sample_id": "one", "task": "demo", "score": {"correct": True}}],
        "summary": {
            "demo": {"accuracy": 1.0},
            "coverage": {"requested": 1, "scored": 1, "api_errors": 0},
        },
    }
    (results_dir / "model-a_2ppt.json").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(sweep, "BENCHMARKS", {"demo": tmp_path})
    monkeypatch.setattr(sweep, "_ARTIFACT_INDEX", {})

    assert sweep.load_summary("demo", "model-a", 2) == {}

    payload["model"] = "vendor/model-a"
    (results_dir / "model-a_2ppt.json").write_text(json.dumps(payload), encoding="utf-8")
    assert sweep.load_summary("demo", "model-a", 2) == payload["summary"]


def test_holdout_key_sees_through_stereo_atom_maps_and_spelling():
    """One structure, four spellings, one key.

    A molecule must not re-enter a training shard as a differently written,
    differently labelled, or differently configured copy of itself.
    """
    keys = {
        holdout.skeleton_key(smiles)
        for smiles in (
            "C[C@@H](N)C(=O)O",
            "C[C@H](N)C(=O)O",
            "CC(N)C(=O)O",
            "[CH3:1][CH:2]([NH2:3])[C:4](=O)O",
        )
    }

    assert len(keys) == 1 and None not in keys
    assert holdout.skeleton_key("not a molecule") is None
    assert holdout.skeleton_key(None) is None


def test_holdout_collects_every_structure_a_sample_shows():
    pair_sample = {
        "task": "chirality_enantiomer",
        "pair_smiles": ["CCO", "CCC"],
        "raw_input": json.dumps(["CCO", "CCC"]),
    }
    mcq_sample = {
        "task": "tautomer_multi_detection",
        "raw_input": "CC=O",
        "choices": {"A": "C=CO", "B": "CCC", "C": "CCN", "D": "CCF"},
        "raw_output": "A",
    }
    convert_sample = {
        "task": "chirality_convert",
        "raw_input": "C[C@@H](N)C(=O)O",
        "raw_output": "C[C@H](N)C(=O)O",
    }

    assert holdout.sample_structures(pair_sample) == ["CCO", "CCC"]
    # Distractors count: they appear verbatim in the evaluation prompt.
    assert set(holdout.sample_structures(mcq_sample)) == {"CC=O", "C=CO", "CCC", "CCN", "CCF"}
    assert set(holdout.sample_structures(convert_sample)) == {
        "C[C@@H](N)C(=O)O",
        "C[C@H](N)C(=O)O",
    }


def test_holdout_reserves_whole_tautomer_groups():
    """Siblings answer for each other, so the group is the unit of the split."""
    groups = {
        1: {"smiles": ["CC=O", "C=CO"], "sources": "test"},
        2: {"smiles": ["CCCC=O", "CCC=CO"], "sources": "test"},
    }
    reserved = {holdout.skeleton_key("C=CO")}

    kept = holdout.drop_reserved_groups(groups, reserved)

    assert set(kept) == {2}


def test_holdout_that_removes_nothing_is_refused():
    """Silence here would ship a shard with a guarantee that never applied."""
    try:
        holdout.require_effective_holdout(1000, 1000, "some/path")
    except RuntimeError as error:
        assert "removed nothing" in str(error)
    else:
        raise AssertionError("an inert holdout was accepted")

    holdout.require_effective_holdout(1000, 999, "some/path")


def test_released_artifacts_are_detectable_as_their_own_holdout():
    """End-to-end on real data: every eval sample leaks against the eval set.

    If the key or the field harvest missed a task, its samples would look clean
    against a holdout built from themselves.
    """
    for name in ("tautomers", "chirality", "charges"):
        data = json.loads(
            (ROOT / f"Branches/{name}/benchmark/benchmark.json").read_text(encoding="utf-8")
        )
        by_task: dict[str, dict] = {}
        for item in data:
            by_task.setdefault(item["task"], item)
        probe = list(by_task.values())

        reserved = {
            key
            for item in probe
            for key in map(holdout.skeleton_key, holdout.sample_structures(item))
            if key
        }
        leaks = holdout.find_holdout_leaks(probe, reserved, limit=len(probe))

        assert len(leaks) == len(probe), f"{name}: {len(leaks)} of {len(probe)} tasks detected"


def test_chirality_count_hides_the_configuration_it_used_to_give_away():
    """Counting '@' answered 99.2% of this task while the tokens were shown.

    The displayed structure must therefore carry no configuration at all, and
    the key must be what RDKit perceives in that stereo-free graph.
    """
    builder = load_module(
        "chirality_builder_count", "Branches/chirality/benchmark/build_benchmark.py"
    )
    molecules = [
        {"smiles": smiles, "sources": "test"}
        for smiles in (
            "C[C@@H](N)C(=O)O",
            "C[C@@H](O)[C@H](N)C(=O)O",
            "CC(=O)O[C@@H]1CCCC[C@H]1O",
        )
    ]

    samples = builder.build_count(molecules, 3, seed=1)

    assert len(samples) == 3
    for sample in samples:
        shown = sample["raw_input"]
        assert "@" not in shown
        assert shown == builder.flat_smiles(shown)
        assert int(sample["raw_output"]) == builder.count_potential_centers(shown)
        assert int(sample["raw_output"]) > 0
        # Nothing in the record may re-supply the configuration.
        assert sample["n_centers"] == 0
        assert sample["rs_config"] == []
        assert sample["n_potential_centers"] == int(sample["raw_output"])
        assert "@" not in sample["input"]


def test_chirality_count_validator_rejects_a_configured_or_miscounted_input():
    data = json.loads(
        (ROOT / "Branches/chirality/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    original = next(item for item in data if item["task"] == "chirality_count")

    miscounted = dict(original)
    miscounted["raw_output"] = str(int(original["raw_output"]) + 1)
    try:
        validation.validate_chirality_benchmark([miscounted])
    except ValueError as error:
        assert "count answer" in str(error)
    else:
        raise AssertionError("validator accepted a wrong count")

    configured = dict(original)
    configured["raw_input"] = "C[C@@H](N)C(=O)O"
    try:
        validation.validate_chirality_benchmark([configured])
    except ValueError as error:
        assert "stereo-free" in str(error)
    else:
        raise AssertionError("validator accepted a count input carrying its answer")


def test_vector_db_hits_cannot_reintroduce_a_reserved_structure(monkeypatch):
    """The pgvector index is built from the unfiltered pool.

    Dropping reserved groups from ``groups`` therefore does not reach it: a
    nearest-neighbour hit can still be a molecule the evaluation set uses.
    """
    builder = load_module(
        "tautomer_builder_holdout", "Branches/tautomers/benchmark/build_benchmark.py"
    )
    query = "CC(C)=O"
    leaked = "C1COC1"  # oxetane: same formula as the query, not a tautomer of it
    groups = {1: {"smiles": [query, "CCC=O"], "sources": "test"}}
    assert leaked not in (validation.enumerate_rdkit_tautomers(query) or [])

    class FakeDB:
        def query_similar(self, smiles, own_group, n):
            return [{"smiles": leaked}]

    monkeypatch.setattr(builder, "_load_fp_db", lambda: FakeDB())
    rng = random.Random(0)

    # Without a holdout the database hit is used, which is what makes it a leak.
    unguarded, _ = builder.hard_negatives(
        query, 1, groups, {}, rng, n=1, use_vector_db=True, reserved=None
    )
    assert unguarded == [leaked]

    guarded, _ = builder.hard_negatives(
        query,
        1,
        groups,
        {},
        rng,
        n=1,
        use_vector_db=True,
        reserved={holdout.skeleton_key(leaked)},
    )
    assert guarded == []


def test_partial_result_file_is_not_accepted_as_a_full_run(tmp_path, monkeypatch):
    """Internal consistency is not completeness.

    A file holding one task, or one sample per task, agrees with its own
    coverage block exactly as a finished run does.
    """
    expected = {"demo_a": 2, "demo_b": 2}

    def payload(results):
        return {
            "model": "vendor/model-a",
            "results": results,
            "summary": {
                "coverage": {"requested": len(results), "scored": len(results), "api_errors": 0}
            },
        }

    full = [{"task": task} for task in ("demo_a", "demo_a", "demo_b", "demo_b")]
    assert sweep.validate_result_payload(payload(full), None, expected) == (True, "")

    one_task = [{"task": "demo_a"}, {"task": "demo_a"}]
    valid, reason = sweep.validate_result_payload(payload(one_task), None, expected)
    assert valid is False and "demo_b" in reason

    one_each = [{"task": "demo_a"}, {"task": "demo_b"}]
    valid, reason = sweep.validate_result_payload(payload(one_each), None, expected)
    assert valid is False and "incomplete per-task coverage" in reason

    stray = full + [{"task": "demo_c"}]
    valid, reason = sweep.validate_result_payload(payload(stray), None, {**expected, "demo_c": 0})
    assert valid is False and "demo_c" in reason


def test_expected_counts_are_capped_by_what_the_artifact_holds(tmp_path, monkeypatch):
    """--limit above the artifact size must not reject a complete run."""
    artifact = [{"task": "demo_a"}] * 3 + [{"task": "demo_b"}] * 5
    (tmp_path / "benchmark.json").write_text(json.dumps(artifact), encoding="utf-8")
    monkeypatch.setattr(sweep, "_ARTIFACT_INDEX", {})

    assert sweep.expected_result_counts(tmp_path, 2) == {"demo_a": 2, "demo_b": 2}
    assert sweep.expected_result_counts(tmp_path, 100) == {"demo_a": 3, "demo_b": 5}


def test_one_unreadable_result_file_does_not_abort_the_summary(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "model-a_2ppt.json").write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(sweep, "BENCHMARKS", {"demo": tmp_path})
    monkeypatch.setattr(sweep, "_ARTIFACT_INDEX", {})

    assert sweep.load_summary("demo", "model-a", 2) == {}


def test_binary_tautomer_task_reuses_groups_when_asked_for_more_than_it_has(tmp_path):
    """A training shard asks for more pairs than there are groups.

    build_mcq and build_enumeration got a re-entry loop; build_binary did not,
    so n_binary=272000 against ~130k surviving groups failed the exact-count
    guard after the pgvector work was already done.
    """
    builder = load_module(
        "tautomer_builder_binary", "Branches/tautomers/benchmark/build_benchmark.py"
    )
    # A slice of the real file: a synthetic fixture cannot supply enough
    # same-formula, non-tautomeric partners for the negative half, and reading
    # all 148k groups would dominate the suite's runtime.
    source = ROOT / "Branches/tautomers/raw_data/tautomers_merged.csv"
    subset_csv = tmp_path / "tautomers_subset.csv"
    with source.open(encoding="utf-8") as full, subset_csv.open("w", encoding="utf-8") as slice_:
        for index, line in enumerate(full):
            if index > 4000:
                break
            slice_.write(line)
    groups, formula_index = builder.load_groups(subset_csv)
    subset = groups
    target = 3 * len(subset)

    samples = builder.build_binary(subset, formula_index, target, seed=1, use_vector_db=False)

    assert len(samples) == target, "one pair per group is not enough for a training shard"
    assert len({sample["sample_id"] for sample in samples}) == target
    pairs = [tuple(sorted(sample["pair_smiles"])) for sample in samples]
    assert len(set(pairs)) == len(pairs), "the same pair must not be asked twice"


def test_hard_negatives_reject_a_tautomer_of_the_query():
    """Curated groups and the RDKit enumerator disagree at the margin.

    "Different curated group" therefore does not mean "not a tautomer", and the
    same artifact's enumeration task would call such a pair tautomers.
    """
    builder = load_module(
        "tautomer_builder_negatives", "Branches/tautomers/benchmark/build_benchmark.py"
    )
    query = "CC(C)=O"
    sibling = "C=C(C)O"  # an RDKit tautomer of the query, filed as another group
    groups = {
        1: {"smiles": [query, "CCC=O"], "sources": "test"},
        2: {"smiles": [sibling], "sources": "test"},
    }
    assert sibling in (validation.enumerate_rdkit_tautomers(query) or [])

    picked, _ = builder.hard_negatives(
        query, 1, groups, {"C3H6O": [1, 2]}, random.Random(0), n=1, use_vector_db=False
    )

    assert picked == []


def test_enumeration_ground_truth_cannot_hold_a_reserved_structure():
    """The answer set is enumerated, not taken from the group.

    Dropping reserved groups therefore does not keep evaluation structures out
    of it: a sibling of a reserved molecule can enumerate straight onto it.
    """
    builder = load_module(
        "tautomer_builder_enum", "Branches/tautomers/benchmark/build_benchmark.py"
    )
    groups = {1: {"smiles": ["CC(C)=O", "CC(O)=C"], "sources": "test"}}

    unguarded = builder.build_enumeration(groups, 1, 2, 100, seed=1)
    assert len(unguarded) == 1
    reserved = {holdout.skeleton_key(unguarded[0]["ground_truth_smiles"][0])}

    guarded = builder.build_enumeration(groups, 1, 2, 100, seed=1, reserved=reserved)
    assert guarded == []


def test_validation_stamp_is_invalidated_by_an_rdkit_upgrade(tmp_path):
    """The tautomer validator's verdict depends on the installed RDKit.

    A stamp that ignored it would skip the check that exists to catch the
    upgrade.
    """
    artifact = tmp_path / "benchmark.json"
    artifact.write_text("[]", encoding="utf-8")
    calls = []

    validation.validate_cached(artifact, [], lambda samples: calls.append(1))
    assert len(calls) == 1

    stamp_path = artifact.with_suffix(artifact.suffix + ".validated")
    stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    assert stamp["rdkit"]

    validation.validate_cached(artifact, [], lambda samples: calls.append(1))
    assert len(calls) == 1, "an unchanged artifact must not be revalidated"

    stamp["rdkit"] = "1900.01.1"
    stamp_path.write_text(json.dumps(stamp), encoding="utf-8")
    validation.validate_cached(artifact, [], lambda samples: calls.append(1))
    assert len(calls) == 2, "a different RDKit must force revalidation"


def test_unreadable_artifact_does_not_downgrade_the_completeness_check(tmp_path, monkeypatch):
    """Without the artifact there is no external anchor, so refuse."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "model-a_2ppt.json").write_text(
        json.dumps(
            {
                "model": "vendor/model-a",
                "results": [{"task": "demo_a"}],
                "summary": {
                    "demo_a": {"accuracy": 1.0},
                    "coverage": {"requested": 1, "scored": 1, "api_errors": 0},
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sweep, "BENCHMARKS", {"demo": tmp_path})
    monkeypatch.setattr(sweep, "_ARTIFACT_INDEX", {})

    assert sweep.expected_result_counts(tmp_path, 2) is None
    assert sweep.load_summary("demo", "model-a", 2) == {}


def test_curated_and_enumerated_tautomers_stay_two_documented_definitions():
    """The recognition tasks and the enumeration task use different keys.

    Measured on the released artifact, the enumerator connects the two molecules
    of 92.8% of the positive detection pairs, counting either direction; the
    rest are transformations the curated Ambit-Tautomer sets contain and the
    rule set does not, plus pairs whose enumeration truncates. The figure is
    quoted in the manuscript, so a collapse of the overlap must be caught rather
    than silently change what the paper claims.
    """

    data = json.loads(
        (ROOT / "Branches/tautomers/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    positives = [
        item
        for item in data
        if item["task"] == "tautomer_detection" and item["raw_output"] == "Yes"
    ]
    stride = max(1, len(positives) // 200)
    probe = positives[::stride][:200]

    # The manuscript's figure counts both directions over *all* pairs: the
    # relation is not symmetric and the order within a pair is randomised, so
    # measuring only the first molecule's enumeration, over only the pairs that
    # enumerate to completion, is a different number -- 81.9% one way, 85.0% on
    # that restricted denominator. Pinning either would keep a wrong sentence
    # green.
    connected = sum(validation._enumerator_connects(*item["pair_smiles"]) for item in probe)

    agreement = connected / len(probe)
    assert 0.88 <= agreement <= 0.97, f"documented as 92.8%, measured {agreement:.1%}"


def test_result_file_is_tied_to_the_benchmark_version_it_answered():
    """Right model, right task counts, wrong edition of the questions.

    Sample ids are positional and get reused when an artifact is regenerated,
    so a result file from an older benchmark with the same shape satisfies
    every other check. The fingerprint covers the question text.
    """
    bench_dir = ROOT / "Branches/charges/benchmark"
    fingerprints = sweep.benchmark_index(bench_dir)["fingerprints"]
    sample_id = "charge_sign.test.1"

    def payload(fingerprint):
        result = {"sample_id": sample_id, "task": "charge_sign"}
        if fingerprint is not None:
            result["sample_fingerprint"] = fingerprint
        return {
            "model": "openai/gpt-4o",
            "results": [result],
            "summary": {"coverage": {"requested": 1, "scored": 1, "api_errors": 0}},
        }

    counts = {"charge_sign": 1}
    assert sweep.validate_result_payload(
        payload(fingerprints[sample_id]), None, counts, fingerprints
    ) == (True, "")

    valid, reason = sweep.validate_result_payload(payload("0" * 64), None, counts, fingerprints)
    assert valid is False and "different version" in reason

    valid, reason = sweep.validate_result_payload(payload(None), None, counts, fingerprints)
    assert valid is False and "no sample_fingerprint" in reason


def test_tautomer_answer_must_follow_how_the_pair_was_built():
    """A formula-matched negative relabelled "Yes" used to validate cleanly.

    The formulas match by construction, so the only check that could catch it
    is the one tying the answer to pair_kind.
    """
    data = json.loads(
        (ROOT / "Branches/tautomers/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    negative = next(
        item
        for item in data
        if item["task"] == "tautomer_detection"
        and item["raw_output"] == "No"
        and item["pair_kind"] == "formula_matched"
    )
    positive = next(
        item
        for item in data
        if item["task"] == "tautomer_detection" and item["raw_output"] == "Yes"
    )

    for original, flipped in ((negative, "Yes"), (positive, "No")):
        corrupted = dict(original)
        corrupted["raw_output"] = flipped
        try:
            validation.validate_tautomer_benchmark([corrupted])
        except ValueError as error:
            assert "pair_kind" in str(error)
        else:
            raise AssertionError(f"validator accepted a {original['pair_kind']} pair as {flipped}")


def test_charge_sign_builds_an_odd_target(tmp_path):
    """Candidates are gathered in balanced pairs, so an odd target used to
    build n-1 questions and fail the exact-count guard every time."""
    builder = load_module("charge_builder_odd", "Branches/charges/benchmark/build_benchmark.py")
    molecules = builder.load_all_molecules(
        ROOT / "Branches/chirality/raw_data/chiral_molecules.csv",
        ROOT / "Branches/chirality/raw_data/achiral_molecules.csv",
        limit=2000,
    )

    for target in (3, 4, 11):
        samples = builder.build_charge_sign(molecules, target, seed=1)
        assert len(samples) == target
        counts = Counter(sample["raw_output"] for sample in samples)
        assert abs(counts["A"] - counts["B"]) <= 1


def test_ml_baseline_folds_split_on_structure_not_on_row():
    """One molecule backs several questions; a plain fold reads the memorised
    label back as generalisation."""
    run_ml = load_module("ml_baseline_groups", "ml_baseline/run_ml.py")
    meta = [
        {"smiles1": "C[C@@H](N)C(=O)O", "smiles2": "CCO"},
        {"smiles1": "C[C@H](N)C(=O)O", "smiles2": "CCC"},  # same skeleton as the first
        {"smiles1": "c1ccccc1", "smiles2": "CCN"},
    ]

    groups = run_ml.structure_groups(meta)

    assert groups[0] == groups[1], "stereoisomers of one skeleton must share a fold"
    assert groups[2] != groups[0]

    # The charge tasks use the "smiles" key and label their atoms with map
    # numbers. Leaving the maps in gave every question about one molecule its
    # own group, so the grouping did nothing for three of the eight tasks.
    mapped = [
        {"smiles": "[CH3:1]C(N)C(=O)O"},
        {"smiles": "CC([NH2:1])C(=O)O"},
        {"smiles": "[cH:1]1ccccc1"},
    ]

    mapped_groups = run_ml.structure_groups(mapped)

    assert mapped_groups[0] == mapped_groups[1], "one molecule, two labelled atoms"
    assert mapped_groups[2] != mapped_groups[0]


def test_hard_negatives_reject_a_tautomer_reachable_only_in_reverse():
    """RDKit's enumerator is not symmetric, so the query's set is half the check.

    CC1=NC(=N)CC(c2cccnc2)=N1 enumerates to one form; its own tautomer
    C=C1NC(=N)C=C(c2cccnc2)N1 enumerates to nine, including the first.
    """
    builder = load_module(
        "tautomer_builder_reverse", "Branches/tautomers/benchmark/build_benchmark.py"
    )
    query = "CC1=NC(=N)CC(c2cccnc2)=N1"
    reverse_only = "C=C1NC(=N)C=C(c2cccnc2)N1"

    forward = validation.enumerate_rdkit_tautomers(query) or []
    backward = validation.enumerate_rdkit_tautomers(reverse_only) or []
    assert reverse_only not in forward, "fixture must not be reachable forwards"
    assert query in backward, "fixture must be reachable backwards"

    groups = {
        1: {"smiles": [query, "CCC=O"], "sources": "test"},
        2: {"smiles": [reverse_only], "sources": "test"},
    }
    formula = builder.molecular_formula(query)

    picked, _ = builder.hard_negatives(
        query, 1, groups, {formula: [1, 2]}, random.Random(0), n=1, use_vector_db=False
    )

    assert picked == []


def test_chirality_count_excludes_centres_that_are_not_tetrahedral():
    """The question asks for atoms carrying four different substituents.

    RDKit also perceives stereogenic sulfoxide sulfur, phosphorus and bridgehead
    nitrogen -- three substituents and a lone pair -- and counting those scored
    a model wrong for answering what was asked.
    """
    builder = load_module(
        "chirality_builder_tetrahedral", "Branches/chirality/benchmark/build_benchmark.py"
    )

    assert builder.count_potential_centers("[O-][S+](Cc1ccccc1)c1nc(O)n[nH]1") is None
    assert builder.count_potential_centers("CC(N)C(=O)O") == 1

    samples = builder.build_count(
        [
            {"smiles": "[O-][S+](Cc1ccccc1)c1nc(O)n[nH]1", "sources": "test"},
            {"smiles": "CC(N)C(=O)O", "sources": "test"},
        ],
        1,
        seed=1,
    )
    assert [sample["raw_input"] for sample in samples] == ["CC(N)C(=O)O"]


def test_build_count_names_the_empty_pool_instead_of_dividing_by_zero():
    builder = load_module(
        "chirality_builder_empty", "Branches/chirality/benchmark/build_benchmark.py"
    )
    try:
        builder.build_count([{"smiles": "CCO", "sources": "test"}], 5, seed=1)
    except RuntimeError as error:
        assert "chirality_count" in str(error)
    else:
        raise AssertionError("an empty pool was accepted")


def test_result_ids_must_belong_to_this_benchmark():
    """Skipping ids the artifact does not know let a payload of invented ones
    pass with zero fingerprints actually compared."""
    bench_dir = ROOT / "Branches/charges/benchmark"
    fingerprints = sweep.benchmark_index(bench_dir)["fingerprints"]
    payload = {
        "model": "openai/gpt-4o",
        "results": [{"sample_id": "bogus.charge_sign.1", "task": "charge_sign"}],
        "summary": {"coverage": {"requested": 1, "scored": 1, "api_errors": 0}},
    }

    valid, reason = sweep.validate_result_payload(payload, None, {"charge_sign": 1}, fingerprints)

    assert valid is False and "not a sample of this benchmark" in reason


def test_reported_summary_must_agree_with_the_results_it_summarises():
    """The object validated was `results`; the table is built from `summary`."""
    payload = {
        "model": "vendor/model-a",
        "results": [
            {"sample_id": "one", "task": "demo", "score": {"correct": False}},
            {"sample_id": "two", "task": "demo", "score": {"correct": True}},
        ],
        "summary": {
            "demo": {"correct": 2, "total": 2, "accuracy": 1.0},
            "coverage": {"requested": 2, "scored": 2, "api_errors": 0},
        },
    }

    valid, reason = sweep.validate_result_payload(payload, None, {"demo": 2})
    assert valid is False and "correct" in reason

    payload["summary"]["demo"] = {"correct": 1, "total": 2, "accuracy": 0.5}
    assert sweep.validate_result_payload(payload, None, {"demo": 2}) == (True, "")


def test_tier0_sample_spans_the_whole_artifact():
    """An integer stride collapses to 1 -- and so to the head -- for any
    artifact shorter than twice the sample."""
    items = list(range(30_000))

    taken = tier0.even_sample(items, 20_000)

    assert len(taken) == 20_000
    assert taken[0] == 0
    assert taken[-1] > 29_000, "an even sample must reach the end of the artifact"
    assert tier0.even_sample(items, 50_000) == items
    assert tier0.even_sample([1, 2, 3], 3) == [1, 2, 3]


def test_reported_metrics_must_match_the_results_not_just_the_counts():
    """The table prints accuracy, avg_f1, avg_jaccard and mean_kendall_tau.

    Checking only correct/total left every printed number unverified: a payload
    with correct=0 and accuracy=0.99 validated cleanly.
    """
    results = [
        {"sample_id": "one", "task": "demo", "score": {"correct": False}},
        {"sample_id": "two", "task": "demo", "score": {"correct": True}},
    ]
    payload = {
        "model": "vendor/model-a",
        "results": results,
        "summary": {
            "demo": {"correct": 1, "total": 2, "accuracy": 0.99},
            "coverage": {"requested": 2, "scored": 2, "api_errors": 0},
        },
    }

    valid, reason = sweep.validate_result_payload(payload, None, {"demo": 2})
    assert valid is False and "accuracy" in reason

    payload["summary"]["demo"]["accuracy"] = 0.5
    assert sweep.validate_result_payload(payload, None, {"demo": 2}) == (True, "")

    enum_payload = {
        "model": "vendor/model-a",
        "results": [
            {"sample_id": "one", "task": "gen", "score": {"correct": False, "f1": 0.1}},
        ],
        "summary": {
            "gen": {"correct": 0, "total": 1, "avg_f1": 0.95},
            "coverage": {"requested": 1, "scored": 1, "api_errors": 0},
        },
    }
    valid, reason = sweep.validate_result_payload(enum_payload, None, {"gen": 1})
    assert valid is False and "avg_f1" in reason


def test_validator_rejects_a_negative_the_enumerator_reaches():
    """The manuscript asserts this of the released artifact, so something has
    to enforce it after a change to the builder."""
    data = json.loads(
        (ROOT / "Branches/tautomers/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    # Not every positive is enumerator-reachable -- 7% are not -- so taking the
    # first one would make this test flaky against a regenerated artifact.
    positive = next(
        item
        for item in data
        if item["task"] == "tautomer_detection"
        and item["raw_output"] == "Yes"
        and validation._enumerator_connects(*item["pair_smiles"])
    )
    negative = next(
        item for item in data if item["task"] == "tautomer_detection" and item["raw_output"] == "No"
    )

    # A real tautomer pair, relabelled as a negative and kept schema-clean.
    corrupted = dict(negative)
    corrupted["pair_smiles"] = positive["pair_smiles"]
    corrupted["raw_input"] = positive["raw_input"]
    corrupted["input"] = positive["input"]

    try:
        validation.validate_tautomer_benchmark([corrupted])
    except ValueError as error:
        assert "reachable by the tautomer enumerator" in str(error)
    else:
        raise AssertionError("validator accepted a negative the enumerator reaches")


def test_populate_refuses_to_clear_and_verify_in_one_run(monkeypatch):
    """--clear truncates and --verify would then have nothing to check, at the
    price of a 1.4M-fingerprint repopulate."""
    populate = load_module("vector_db_populate", "Branches/tautomers/vector_db/populate.py")
    monkeypatch.setattr(sys, "argv", ["populate.py", "--clear", "--verify"])

    def explode(*args, **kwargs):
        raise AssertionError("the database must not be touched")

    for name in ("setup_db", "clear_db", "count_rows", "verify"):
        monkeypatch.setattr(populate, name, explode)

    try:
        populate.main()
    except SystemExit as exit_code:
        assert exit_code.code == 2
    else:
        raise AssertionError("the combination was accepted")


def test_validator_rejects_an_mcq_distractor_the_enumerator_reaches():
    """A reachable distractor is a second correct answer to a single-answer
    question, and hard_negatives fills these from the same code path as the
    detection negatives."""
    data = json.loads(
        (ROOT / "Branches/tautomers/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    item = next(
        sample
        for sample in data
        if sample["task"] == "tautomer_multi_detection"
        and validation._enumerator_connects(
            sample["raw_input"], sample["choices"][sample["raw_output"]]
        )
    )

    corrupted = dict(item)
    corrupted["choices"] = dict(item["choices"])
    # A second molecule the enumerator also reaches, planted over a distractor.
    reachable = next(
        smiles
        for smiles in validation.enumerate_rdkit_tautomers(item["raw_input"])
        if smiles not in corrupted["choices"].values()
    )
    wrong_label = next(label for label in "ABCD" if label != item["raw_output"])
    corrupted["choices"][wrong_label] = reachable

    try:
        validation.validate_tautomer_benchmark([corrupted])
    except ValueError as error:
        assert "two correct answers" in str(error)
    else:
        raise AssertionError("validator accepted a question with two correct answers")


ML_TASK_IDS = "ABCDEFGH"


def _ml_summary():
    rows = json.loads((ROOT / "ml_baseline/results/summary.json").read_text(encoding="utf-8"))
    return {row["task_id"]: row for row in rows}


def _tier2_rows(text, pattern):
    """Parsed Tier-2 rows, keyed by task id, refusing a duplicated id.

    A stale copy of the table earlier in the file used to be shadowed by the
    correct one, so the guard read the right numbers off the wrong table.
    """
    rows = {}
    for match in re.findall(pattern, text, re.M):
        task_id = match[0]
        assert task_id not in rows, f"task {task_id} appears in two tables"
        rows[task_id] = match[1:]
    return rows


def test_enumeration_scoring_charges_for_unparsable_structures():
    """A structure RDKit cannot parse is a wrong answer, not a non-answer.

    Dropping it silently let a model list the whole correct set plus any amount
    of garbage and still score a perfect 1.0. On a live ten-sample run half the
    enumeration answers contained such structures, so the metric was inflated
    for five of ten items.
    """
    runner = load_module("tautomer_runner_invalid", "Branches/tautomers/benchmark/run_benchmark.py")
    data = json.loads(
        (ROOT / "Branches/tautomers/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    sample = next(item for item in data if item["task"] == "tautomer_enumeration")
    truth = sample["ground_truth_smiles"]

    exact = runner.score(sample, "\n".join(truth))
    assert exact["correct"] is True and exact["jaccard"] == 1.0
    assert exact["n_invalid"] == 0 and exact["n_pred"] == len(truth)

    padded = runner.score(sample, "\n".join(truth + ["not-a-molecule"]))
    assert padded["correct"] is False, "garbage alongside a perfect answer must cost something"
    assert padded["n_invalid"] == 1
    assert padded["n_pred"] == len(truth) + 1
    assert padded["precision"] < 1.0
    # jaccard/f1 are classical (valid SMILES only), so garbage that RDKit
    # rejects outright does not move them -- that cost shows up in `support`,
    # which folds n_invalid/n_duplicate back into the denominator.
    assert padded["jaccard"] == 1.0
    assert padded["support"]["jaccard_with_penalty"] < 1.0


def test_a_model_that_echoes_its_prompt_scores_nothing():
    """The prompt carries {"answer": "A"} inside its format instruction.

    A response that copies the question therefore handed the JSON reader a
    valid-looking answer, recorded at the highest confidence: replaying each
    task's own input scored between 27% and 52% across the fixed-option tasks,
    all labelled "json".
    """
    runners = {
        "chirality": load_module("echo_chirality", "Branches/chirality/benchmark/run_benchmark.py"),
        "charges": load_module("echo_charges", "Branches/charges/benchmark/run_benchmark.py"),
        "tautomers": load_module("echo_tautomers", "Branches/tautomers/benchmark/run_benchmark.py"),
    }
    generative = {"tautomer_enumeration", "chirality_convert", "charge_ranking"}

    checked = 0
    for name, runner in runners.items():
        data = json.loads(
            (ROOT / f"Branches/{name}/benchmark/benchmark.json").read_text(encoding="utf-8")
        )
        for sample in data[::311][:40]:
            if sample["task"] in generative:
                continue
            parsed, _source = runner.parse_answer_with_source(
                sample["input"], sample["task"], sample["input"]
            )
            if parsed is not None:
                assert not runner.score(sample, parsed).get("correct"), (
                    f"{sample['sample_id']}: echoing the prompt scored correct"
                )
            checked += 1
    assert checked >= 90, f"only {checked} samples exercised"


def test_enumeration_scoring_counts_everything_the_model_listed():
    """Duplicates and unparsable structures both cost, and the dot-joined form
    the artifact itself uses is read as a list rather than one molecule."""
    runner = load_module("tautomer_runner_listing", "Branches/tautomers/benchmark/run_benchmark.py")
    data = json.loads(
        (ROOT / "Branches/tautomers/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    sample = next(item for item in data if item["task"] == "tautomer_enumeration")
    truth = sample["ground_truth_smiles"]

    exact = runner.score(sample, "\n".join(truth))
    assert exact["correct"] and exact["n_pred"] == len(truth) and exact["n_invalid"] == 0

    # The benchmark stores its own answer dot-joined; reading that as one
    # multi-fragment molecule scored a perfect answer 0.0.
    assert runner.score(sample, ".".join(truth))["correct"]

    for label, listing in (
        ("a repeated structure", truth + [truth[0]]),
        ("an unparsable structure", truth + ["not-a-molecule"]),
    ):
        padded = runner.score(sample, "\n".join(listing))
        assert padded["correct"] is False, f"{label} alongside a perfect answer must cost"
        assert padded["n_pred"] == len(truth) + 1, label
        assert padded["precision"] == len(truth) / (len(truth) + 1), label
        # jaccard is classical (valid, distinct SMILES only): a duplicate or an
        # unparsable extra both collapse out of `pred_smiles`, so the set still
        # matches the ground truth exactly. The padded-denominator version
        # lives in `support`.
        assert padded["jaccard"] == 1.0, label
        assert padded["support"]["jaccard_with_penalty"] == len(truth) / (len(truth) + 1), label

    assert runner.score(sample, "\n".join([truth[0]] * 3))["n_pred"] == 3
    # An explicit empty answer is a wrong answer, not an unreadable one.
    parsed, source = runner.parse_answer_with_source(
        '{"smiles": []}', "tautomer_enumeration", sample["input"]
    )
    assert parsed is not None and source == "json"
    assert runner.score(sample, parsed)["jaccard"] == 0.0


def test_a_terse_option_line_is_an_answer_not_an_echo():
    """ "B) Negative" is both a valid answer and a line of the prompt.

    strip_option_lines deliberately preserves a single option line; the echo
    stripper must not undo that, or a correct answer becomes a parse failure
    and a paid correction round-trip.
    """
    runners = {
        "chirality": load_module(
            "terse_chirality", "Branches/chirality/benchmark/run_benchmark.py"
        ),
        "charges": load_module("terse_charges", "Branches/charges/benchmark/run_benchmark.py"),
        "tautomers": load_module(
            "terse_tautomers", "Branches/tautomers/benchmark/run_benchmark.py"
        ),
    }
    generative = {"tautomer_enumeration", "chirality_convert", "charge_ranking"}

    checked = 0
    for name, runner in runners.items():
        data = json.loads(
            (ROOT / f"Branches/{name}/benchmark/benchmark.json").read_text(encoding="utf-8")
        )
        seen = set()
        for sample in data:
            if sample["task"] in generative or sample["task"] in seen:
                continue
            seen.add(sample["task"])
            # The option line the key points at, exactly as the prompt writes
            # it -- and only where the prompt gives each option its own line.
            # The charge tasks put all four on one line, so echoing it is an
            # echo of the whole list, not a terse answer.
            line = next(
                (
                    text
                    for text in sample["input"].splitlines()
                    if text.strip().startswith(f"{sample['raw_output']})")
                    and len(re.findall(r"\b[A-D]\)", text)) == 1
                ),
                None,
            )
            if line is None:
                continue
            parsed, _source = runner.parse_answer_with_source(
                line.strip(), sample["task"], sample["input"]
            )
            assert parsed is not None, f"{sample['sample_id']}: terse answer read as an echo"
            assert runner.score(sample, parsed).get("correct"), sample["sample_id"]
            checked += 1
    assert checked >= 4, f"only {checked} tasks exercised"


def test_a_discussed_answer_does_not_override_the_declared_one():
    """{"answer": "B", "explanation": {"answer": "A"}} answers B.

    The brace scan finds the nested object as a payload of its own, so without
    knowing it sits inside another one the last hit -- the discussed answer --
    won, at the highest confidence.
    """
    assert parsing.extract_json_field('{"answer": "B", "note": {"answer": "A"}}', "answer") == "B"
    assert parsing.extract_json_field('{"note": {"answer": "A"}, "answer": "B"}', "answer") == "B"
    # Two objects side by side are a model correcting itself: the last wins.
    assert parsing.extract_json_field('{"answer": "A"} then {"answer": "B"}', "answer") == "B"
    # A single nested object is still read, which is why the walk exists.
    assert parsing.extract_json_field('{"result": {"answer": "C"}}', "answer") == "C"
    assert parsing.extract_json_field(
        '{"smiles": ["CCO"], "example": {"smiles": ["WRONG"]}}', "smiles"
    ) == ["CCO"]


def test_a_refusal_is_a_parse_failure_not_a_wrong_answer():
    """SMILES treats everything after a space as a title, so RDKit reads
    "I don't know" as iodine. Accepting it would hide refusals from the
    parse-failure count."""
    runner = load_module("refusal_chirality", "Branches/chirality/benchmark/run_benchmark.py")
    data = json.loads(
        (ROOT / "Branches/chirality/benchmark/benchmark.json").read_text(encoding="utf-8")
    )
    sample = next(item for item in data if item["task"] == "chirality_convert")

    for refusal in ("I don't know", "No, I cannot determine this.", "Unable to answer"):
        parsed, source = runner.parse_answer_with_source(
            refusal, "chirality_convert", sample["input"]
        )
        assert parsed is None and source is None, f"{refusal!r} parsed as {parsed!r}"

    # A well-formed answer that merely missed the JSON envelope still counts.
    truth = sample["raw_output"]
    for wrapper in (truth, f"<SMILES> {truth} </SMILES>"):
        parsed, source = runner.parse_answer_with_source(
            wrapper, "chirality_convert", sample["input"]
        )
        assert runner.score(sample, parsed).get("correct"), wrapper
        assert source == "fallback"


def test_model_definitions_agree_across_the_three_branches():
    """One registry, copied three times: the three branches each carry their own
    conf/model/*.yaml, and configured_model_slug reads the per-branch copy.

    A slug edited in only one branch puts two different models on a single
    summary row, and no existing check can see it: every branch agrees with
    itself, which is all the per-file validation ever asks.
    """
    branches = ["tautomers", "charges", "chirality"]
    definitions: dict[str, dict[str, tuple]] = {}
    for branch in branches:
        for path in sorted((ROOT / f"Branches/{branch}/benchmark/conf/model").glob("*.yaml")):
            config = OmegaConf.load(path)
            definitions.setdefault(path.stem, {})[branch] = (
                config.get("name"),
                config.get("name_safe"),
            )

    shared = {key: found for key, found in definitions.items() if len(found) > 1}
    assert shared, "no model key is configured in more than one branch"
    for key, found in sorted(shared.items()):
        assert len(set(found.values())) == 1, f"{key} differs between branches: {found}"


def test_a_mistyped_model_key_is_rejected_before_the_sweep_runs():
    """MODELS holds four of the six configured keys, so --models is the only way
    to reach the other two -- and a typo there produced a full sweep of empty
    columns before anyone saw it.
    """
    assert sweep.unconfigured_models(sweep.MODELS, list(sweep.BENCHMARKS)) == {}

    missing = sweep.unconfigured_models(["gpt4o", "gpt4p"], list(sweep.BENCHMARKS))
    assert sorted(missing) == ["gpt4p"]
    assert sorted(missing["gpt4p"]) == sorted(sweep.BENCHMARKS)


def _runner_module(branch):
    return load_module(f"runner_{branch}", f"Branches/{branch}/benchmark/run_benchmark.py")


# Pinned from the runners as they stood before the shared-client refactor. These
# are not arbitrary constants: inference_fingerprint hashes build_inference_config
# wholesale, so adding a key -- even one whose value is None -- makes every cached
# raw response look stale and sends the next run back to the paid API, where a
# model that is only nominally deterministic can answer differently.
# Probed with a REAL task of each sub-benchmark. _config_for_task reduces the
# prompt tables to table.get(task), so a made-up task collapses both to None and
# drops them from the hash -- the probe then cannot see a reworded system prompt,
# which is the single most likely thing a client refactor disturbs. The old
# fake-task probe gave charges and chirality the same hash; these three differ.
PINNED_PROBE_TASKS = {
    "tautomers": "tautomer_detection",
    "charges": "charge_sign",
    "chirality": "chirality_rs",
}

PINNED_INFERENCE_FINGERPRINTS = {
    "tautomers": "95bd576c1a017334f3ba277e5a1c82f12e63c1f4624c4b67dd89ca32fd25b19f",
    "charges": "6f97a0fc02cbd31d9a67879b8d8d54a217ec4b85bbe5a5a0d2f5c291a87df255",
    "chirality": "438d679bc93cb279824249d27bcea8408ea6870d04614917f6c9dba96ab92fca",
}

# One label per sub-benchmark, written into every result row to record which
# evaluator scored it. Collapsing them into one shared constant would silently
# relabel two of the three.
PINNED_EVALUATOR_VERSIONS = {
    "tautomers": "tautomer-evaluator-v5",
    "charges": "charge-evaluator-v4",
    "chirality": "chirality-evaluator-v4",
}


def test_an_ambient_proxy_is_dropped_unless_the_run_asks_to_keep_it():
    """A stale proxy in a shell profile must not silently capture every request.

    The inverse matters just as much: on a network that blocks OpenRouter, the
    proxy is the only route, and stripping it turned every sample into a 403 that
    looked like a permissions problem with the API key.
    """
    ambient = {"ALL_PROXY": "http://dead:1", "https_proxy": "http://dead:2", "KEEP": "x"}
    dropped = runner_helpers.drop_ambient_proxy(ambient)
    assert set(dropped) == {"ALL_PROXY", "https_proxy"}
    assert ambient == {"KEEP": "x"}

    asked = {"HTTPS_PROXY": "http://127.0.0.1:18080", "CHEMBENCH_KEEP_PROXY": "1"}
    assert runner_helpers.drop_ambient_proxy(asked) == []
    assert asked["HTTPS_PROXY"] == "http://127.0.0.1:18080"


def test_the_reasoning_knob_only_moves_the_cache_key_when_it_sends_something():
    """Turning reasoning off is a different request; leaving it alone is not.

    ``reasoning_enabled: null`` sends no parameter, so it has to hash exactly as a
    run made before the knob existed -- 11,653 already-paid responses sit behind
    that equality. Setting it either way is a genuinely different request and must
    invalidate them.
    """
    for branch in PINNED_INFERENCE_FINGERPRINTS:
        probe = {"sample_id": "probe.test.1", "task": PINNED_PROBE_TASKS[branch], "input": "q"}
        runner = _runner_module(branch)
        base = {"temperature": 0.0, "max_tokens": 512, "no_correction": False}

        def hash_for(**extra):
            config = runner.build_inference_config(
                OmegaConf.create({**base, **extra}), "https://example/v1"
            )
            return cache_helpers.inference_fingerprint(probe, "mdl", config)

        assert hash_for() == hash_for(reasoning_enabled=None) == PINNED_INFERENCE_FINGERPRINTS[branch]
        off, on = hash_for(reasoning_enabled=False), hash_for(reasoning_enabled=True)
        assert len({off, on, PINNED_INFERENCE_FINGERPRINTS[branch]}) == 3


def test_a_truncated_deliberation_is_not_read_as_an_answer():
    """The format example a chain of thought quotes back is not the model's answer.

    Every system prompt supplies one literally, so "contains JSON" is satisfied by
    any reasoning that merely restates the task. Accepting it scored a cut-off
    deliberation as a confident ``A``; only a payload the text *ends* with counts.
    """
    quoted = (
        'The user wants JSON only, in the form {"answer": "A"}. Let me work out '
        "which choice is the tautomer. Option A shifts a proton, wait, option D "
        "looks closer. Let me re-examine the bromine positions and the amide"
    )
    assert parsing.json_payloads(quoted)  # the weaker test this replaced
    assert parsing.final_json_payload(quoted) is None

    finished = 'Option B shifts the proton from N to C.\n{"answer": "B"}'
    assert parsing.final_json_payload(finished) == '{"answer": "B"}'
    assert parsing.final_json_payload("no json here at all") is None


def test_refactoring_a_runner_does_not_invalidate_its_inference_cache():
    """A shared runner module must not change what the cache key is computed over."""
    cfg = OmegaConf.create({"temperature": 0.0, "max_tokens": 512, "no_correction": False})
    for branch, expected in PINNED_INFERENCE_FINGERPRINTS.items():
        probe = {"sample_id": "probe.test.1", "task": PINNED_PROBE_TASKS[branch], "input": "q"}
        runner = _runner_module(branch)
        config = runner.build_inference_config(cfg, "https://example/v1")
        found = cache_helpers.inference_fingerprint(probe, "mdl", config)
        assert found == expected, (
            f"{branch}: inference fingerprint changed from {expected} to {found}; "
            "every cached response for this sub-benchmark would be re-fetched"
        )
    # Three different prompt tables must not hash alike; when they did, it was
    # because the probe task matched none of them.
    assert len(set(PINNED_INFERENCE_FINGERPRINTS.values())) == 3


def test_each_sub_benchmark_keeps_its_own_evaluator_version():
    for branch, expected in PINNED_EVALUATOR_VERSIONS.items():
        assert _runner_module(branch).EVALUATOR_VERSION == expected


def test_tautomer_enumeration_still_gets_the_larger_token_budget():
    """The per-task budget looks like an inconsistency between the runners, but
    dropping it would truncate enumeration answers at 512 tokens and move the
    published Jaccard and F1.
    """
    runner = _runner_module("tautomers")
    policy = runner.build_inference_config(
        OmegaConf.create({"temperature": 0.0, "max_tokens": 4096, "no_correction": False}),
        "u",
    )
    assert policy["task_max_tokens_policy"] == ("enumeration=4096,other=512 when max_tokens=4096")
    assert runner.task_max_tokens("tautomer_enumeration", 4096) == 4096
    assert runner.task_max_tokens("tautomer_detection", 4096) == 512
    assert runner.task_max_tokens("tautomer_enumeration", 1024) == 1024


loop_helpers = load_module("benchmark_loop", "Branches/benchmark_loop.py")


class _StubClient:
    """Answers from a script instead of the API, and records what it was asked."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.corrections = []

    def call_with_retry(self, model, prompt, **kwargs):
        self.calls.append(kwargs)
        return self.replies.pop(0)

    def correction_request(self, model, **kwargs):
        self.corrections.append(kwargs)
        return self.replies.pop(0)


def _loop_cfg(**overrides):
    base = {
        "model": {"name": "stub-model"},
        "max_tokens": 4096,
        "temperature": 0.0,
        "no_correction": False,
        "delay": 0,
    }
    base.update(overrides)
    return OmegaConf.create(base)


def test_shared_loop_writes_a_row_per_sample_and_flushes_as_it_goes(tmp_path):
    """An interrupted run must keep the responses it already paid for."""
    samples = [sample("one"), sample("two")]
    cache_path = tmp_path / "out.jsonl"
    rows = loop_helpers.run_samples(
        _loop_cfg(),
        _StubClient(['{"answer": "A"}', '{"answer": "B"}']),
        samples,
        cache_path,
        set(),
        parse_answer=lambda raw, task, prompt: (json.loads(raw)["answer"], "json"),
        score=lambda s, parsed: {"correct": parsed == s["raw_output"]},
        evaluator_version="stub-v1",
        inference_config=INFERENCE_CONFIG,
        correction_max_tokens=512,
        report=lambda *args: None,
    )
    assert [r["sample_id"] for r in rows] == ["one", "two"]
    assert [r["score"]["correct"] for r in rows] == [True, False]
    assert all(r["parse_source"] == "json" and not r["parse_failure"] for r in rows)
    on_disk = [json.loads(line) for line in cache_path.read_text().splitlines()]
    assert [r["sample_id"] for r in on_disk] == ["one", "two"]


def test_shared_loop_asks_again_when_the_answer_cannot_be_parsed(tmp_path):
    parsed_values = iter([None, "A"])
    client = _StubClient(["not json", '{"answer": "A"}'])
    rows = loop_helpers.run_samples(
        _loop_cfg(),
        client,
        [sample("one")],
        tmp_path / "out.jsonl",
        set(),
        parse_answer=lambda raw, task, prompt: (next(parsed_values), "json"),
        score=lambda s, parsed: {"correct": parsed == s["raw_output"]},
        evaluator_version="stub-v1",
        inference_config=INFERENCE_CONFIG,
        correction_max_tokens=2048,
        report=lambda *args: None,
    )
    assert len(client.corrections) == 1
    # The per-sub-benchmark budget reaches the correction call: it is declared in
    # the cache key, and a shared default silently replaced it with 512 once.
    assert client.corrections[0]["max_tokens"] == 2048
    assert rows[0]["correction"] is True
    assert rows[0]["raw_response"] == '{"answer": "A"}'


def test_shared_loop_records_an_api_failure_without_scoring_it(tmp_path):
    rows = loop_helpers.run_samples(
        _loop_cfg(),
        _StubClient([None]),
        [sample("one")],
        tmp_path / "out.jsonl",
        set(),
        parse_answer=lambda raw, task, prompt: ("A", "json"),
        score=lambda s, parsed: {"correct": True},
        evaluator_version="stub-v1",
        inference_config=INFERENCE_CONFIG,
        correction_max_tokens=512,
        report=lambda *args: None,
    )
    assert rows[0]["error"] is True
    assert rows[0]["score"] == {}
    assert runner_helpers.coverage(rows, 1)["api_errors"] == 1


def test_shared_loop_skips_samples_already_in_the_cache(tmp_path):
    client = _StubClient(['{"answer": "A"}'])
    rows = loop_helpers.run_samples(
        _loop_cfg(),
        client,
        [sample("one"), sample("two")],
        tmp_path / "out.jsonl",
        {"one"},
        parse_answer=lambda raw, task, prompt: ("A", "json"),
        score=lambda s, parsed: {"correct": True},
        evaluator_version="stub-v1",
        inference_config=INFERENCE_CONFIG,
        correction_max_tokens=512,
        report=lambda *args: None,
    )
    assert [r["sample_id"] for r in rows] == ["two"]
    assert len(client.calls) == 1


def test_shared_loop_gives_enumeration_its_own_token_budget(tmp_path):
    tautomers = _runner_module("tautomers")
    client = _StubClient(['{"answer": "A"}', '{"answer": "A"}'])
    enum_sample = dict(sample("one"), task="tautomer_enumeration")
    binary_sample = dict(sample("two"), task="tautomer_detection")
    loop_helpers.run_samples(
        _loop_cfg(),
        client,
        [enum_sample, binary_sample],
        tmp_path / "out.jsonl",
        set(),
        parse_answer=lambda raw, task, prompt: ("A", "json"),
        score=lambda s, parsed: {"correct": True},
        evaluator_version="stub-v1",
        inference_config=INFERENCE_CONFIG,
        correction_max_tokens=2048,
        report=lambda *args: None,
        max_tokens_for=tautomers.task_max_tokens,
    )
    assert [call["max_tokens"] for call in client.calls] == [4096, 512]



class _KeyedStubClient:
    """Answers by prompt, from any thread, after a random pause.

    The pause makes concurrent answers arrive out of order, which is the case
    the concurrent loop has to get right.
    """

    def __init__(self, replies, corrections):
        import threading

        self.replies = replies
        self.correction_replies = corrections
        self.lock = threading.Lock()
        self.calls = 0

    def call_with_retry(self, model, prompt, **kwargs):
        import random
        import time

        time.sleep(random.random() * 0.01)
        with self.lock:
            self.calls += 1
        return self.replies[prompt]

    def correction_request(self, model, *, original_prompt, **kwargs):
        return self.correction_replies[original_prompt]


def _run_keyed(tmp_path, concurrency):
    samples = [sample(f"s{i}", prompt=f"p{i}") for i in range(40)]
    replies = {f"p{i}": f'{{"answer": "{"AB"[i % 2]}"}}' for i in range(40)}
    replies["p7"] = None  # every attempt failed
    replies["p9"] = "not json"  # needs the correction round-trip
    corrections = {"p9": '{"answer": "A"}'}
    cache_path = tmp_path / f"out_{concurrency}.jsonl"

    def parse(raw, task, prompt):
        try:
            return json.loads(raw)["answer"], "json"
        except ValueError:
            return None, None

    rows = loop_helpers.run_samples(
        _loop_cfg(concurrency=concurrency),
        _KeyedStubClient(replies, corrections),
        samples,
        cache_path,
        {"s3"},
        parse_answer=parse,
        score=lambda s, parsed: {"correct": parsed == s["raw_output"]},
        evaluator_version="stub-v1",
        inference_config=INFERENCE_CONFIG,
        correction_max_tokens=512,
        report=lambda *args: None,
    )
    on_disk = [json.loads(line) for line in cache_path.read_text().splitlines()]
    return rows, on_disk


def test_concurrent_loop_records_exactly_what_the_sequential_one_does(tmp_path):
    """Threads may finish in any order; the rows and the cache must not differ."""
    sequential, seq_disk = _run_keyed(tmp_path, 1)
    concurrent, con_disk = _run_keyed(tmp_path, 8)

    def by_id(rows):
        return {row["sample_id"]: row for row in rows}

    assert by_id(concurrent) == by_id(sequential)
    assert by_id(con_disk) == by_id(seq_disk)
    assert len(con_disk) == len(concurrent) == 39  # s3 came from the cache
    assert by_id(concurrent)["s7"]["error"] is True
    assert by_id(concurrent)["s9"]["correction"] is True
    assert by_id(concurrent)["s9"]["score"] == {"correct": True}


def test_timeout_and_concurrency_leave_the_cache_key_alone():
    """Neither changes a response, so neither may invalidate a cached one."""
    for branch in PINNED_INFERENCE_FINGERPRINTS:
        probe = {"sample_id": "probe.test.1", "task": PINNED_PROBE_TASKS[branch], "input": "q"}
        runner = _runner_module(branch)
        base = {"temperature": 0.0, "max_tokens": 512, "no_correction": False}
        config = runner.build_inference_config(
            OmegaConf.create({**base, "timeout": 900, "concurrency": 32}), "https://example/v1"
        )
        assert (
            cache_helpers.inference_fingerprint(probe, "mdl", config)
            == PINNED_INFERENCE_FINGERPRINTS[branch]
        )


def test_every_runner_passes_the_configured_timeout_to_its_client():
    for branch in ("tautomers", "chirality", "charges"):
        source = (ROOT / f"Branches/{branch}/benchmark/run_benchmark.py").read_text()
        # request_timeout: conf/model's timeout where a model sets one, else the run's.
        assert "timeout=request_timeout(cfg)" in source
        config = OmegaConf.load(ROOT / f"Branches/{branch}/benchmark/conf/run.yaml")
        assert config.timeout == 60 and config.concurrency == 1


client_helpers = load_module("benchmark_client", "Branches/benchmark_client.py")


def _api_status_error(cls, status: int):
    import httpx

    request = httpx.Request("POST", "http://example.test")
    return cls("boom", response=httpx.Response(status, request=request), body=None)


def test_only_a_request_that_cannot_succeed_is_refused_a_retry():
    """A permanent failure is a short closed list; everything else is transient.

    Listing what *may* be retried was tried first and was worse: json.JSONDecodeError
    from a truncated response body was not on the list, so it became fatal on first
    occurrence -- and one error row makes the runner exit 2, which makes run_sweep
    delete the whole sub-benchmark output. It cost a 300-sample tautomer run.
    """
    import json as _json

    import openai

    for status in sorted(client_helpers.PERMANENT_STATUS_CODES):
        error = _api_status_error(openai.APIStatusError, status)
        assert not client_helpers.is_retryable(error), f"{status} should not be retried"

    transient = [
        _json.JSONDecodeError("Expecting value", "", 0),
        client_helpers.EmptyResponseError("no choices"),
        _api_status_error(openai.RateLimitError, 429),
        _api_status_error(openai.InternalServerError, 500),
        _api_status_error(openai.APIStatusError, 408),
        openai.APITimeoutError(request=__import__("httpx").Request("POST", "http://x")),
    ]
    for error in transient:
        assert client_helpers.is_retryable(error), f"{type(error).__name__} should be retried"


def test_an_api_error_row_sends_its_sample_back_to_the_model():
    """An error row must not be reused as an answer on the next run."""
    selected = [sample("one")]
    row = {
        "sample_id": "one",
        "raw_response": None,
        "error": True,
        **result_metadata(selected[0], "model-a", INFERENCE_CONFIG, EVALUATOR_VERSION),
    }
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        cache_path = Path(tmp) / "results.jsonl"
        cache_path.write_text(json.dumps(row), encoding="utf-8")
        cached, done_ids, stats = load_compatible_cache(
            cache_path, selected, "model-a", INFERENCE_CONFIG
        )
    assert cached == [] and done_ids == set()
    assert stats["api_errors_to_retry"] == 1


def test_one_function_decides_what_an_enantiomer_pair_is():
    """Builder and validator must not classify a pair differently.

    They did, twice. The validator compares skeletons with isomericSmiles=False,
    which also drops isotope labels; the builder's first repair used
    RemoveStereochemistry, which keeps them. A pair differing only in an [18F]
    was class C to one and class B to the other, and a finished 1.2M-sample
    build was rejected over it -- then rebuilt for 34 hours and rejected again.
    """
    relationship = validation.enantiomer_relationship

    # Same constitution, opposite configuration at the one centre.
    assert relationship("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O") == "A"
    # Different compounds.
    assert relationship("C[C@H](N)C(=O)O", "CCO") == "C"
    # One molecule twice is not a relationship, and is not an error here.
    assert relationship("C[C@H](N)C(=O)O", "C[C@H](N)C(=O)O") is None

    # The isotope case that cost two builds: identical skeletons once the label
    # is dropped, so the pair is B and never C.
    labelled = "O=c1[nH]c(=O)n([C@H]2C[C@H](O)[C@H](CO)O2)cc1CCC[18F]"
    unlabelled = "O=c1[nH]c(=O)n([C@H]2C[C@H](O)[C@H](CO)O2)cc1CCCF"
    assert relationship(labelled, unlabelled) == "B"

    # Which is exactly what the two comparisons disagree about, so a repair
    # that mirrors the wrong one is caught here rather than 34 hours later.
    from rdkit import Chem

    def flat_by_removal(smiles):
        mol = Chem.MolFromSmiles(smiles)
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToSmiles(mol)

    assert flat_by_removal(labelled) != flat_by_removal(unlabelled)


def test_the_fast_neighbour_search_returns_what_the_sorted_one_did():
    """The partial selection must pick the same molecule, not a similar one.

    find_similar_neg took the twenty nearest of the whole pool by sorting it,
    which is O(n log n) per question and was 83% of the function's time. The
    replacement partitions instead, and reproduces the sort's tie-break --
    similarity descending, index descending -- so the candidate set, and
    therefore rng.choice over it, is unchanged.
    """
    import random as _random

    from rdkit import Chem, DataStructs

    builder = load_module(
        "chirality_builder_search", "Branches/chirality/benchmark/build_benchmark.py"
    )
    pool = [
        "CCO",
        "CCCO",
        "CCCCO",
        "CC(C)O",
        "c1ccccc1",
        "c1ccccc1O",
        "c1ccccc1N",
        "CC(=O)O",
        "CCC(=O)O",
        "CCCC(=O)O",
        "C[C@H](N)C(=O)O",
        "C[C@@H](N)C(=O)O",
        "CCN",
        "CCCN",
        "CCCCN",
        "OCC(O)CO",
        "CC(O)C(O)C",
        "c1ccncc1",
        "c1ccsc1",
        "C1CCCCC1",
        "C1CCCC1",
        "CC(C)(C)O",
        "CCOCC",
        "CCSCC",
        "CC#N",
    ]
    molecules = [{"smiles": smiles} for smiles in pool]
    fps = [builder._FP_GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in pool]

    def sorted_implementation(query, exclude, top_k=5):
        qfp = builder._FP_GEN.GetFingerprint(Chem.MolFromSmiles(query))
        idxs, fp_list = [], []
        for index, fp in enumerate(fps):
            if fp is not None and molecules[index]["smiles"] not in exclude:
                idxs.append(index)
                fp_list.append(fp)
        sims = DataStructs.BulkTanimotoSimilarity(qfp, fp_list)
        ranked = sorted(zip(sims, idxs), reverse=True)
        candidates = [molecules[i]["smiles"] for sim, i in ranked[:top_k] if sim < 1.0 - 1e-9]
        if not candidates:
            candidates = [molecules[i]["smiles"] for i in idxs]
        return _random.Random(1).choice(candidates[:top_k])

    for index, query in enumerate(pool):
        exclude = {query, pool[(index + 3) % len(pool)]}
        expected = sorted_implementation(query, exclude)
        found = builder.find_similar_neg(query, exclude, molecules, fps, _random.Random(1), top_k=5)
        assert found == expected, f"{query}: {found!r} != {expected!r}"
