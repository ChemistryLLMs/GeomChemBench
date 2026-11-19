#!/usr/bin/env python3
"""Build an Excel token budget from ChemBench-Struct benchmark artifacts.

The workbook deliberately separates what is observed in the comparable
``*_100ppt.json`` runs from the forecast for the complete 55,000-sample
benchmark. Token counts use one model-independent reference tokenizer because
provider-native usage metadata was not saved in the result files.
"""

from __future__ import annotations

import ast
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import tiktoken
from openpyxl import Workbook, load_workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.table import Table, TableStyleInfo


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "token_budget_by_model.xlsx"

BRANCHES = {
    "tautomers": ROOT / "Branches/tautomers/benchmark",
    "chirality": ROOT / "Branches/chirality/benchmark",
    "charges": ROOT / "Branches/charges/benchmark",
}

BENCHMARK_LABELS = {
    "tautomers": "Tautomerism",
    "chirality": "Stereochemistry",
    "charges": "Partial charges",
}

# Existing, repository-local rates. They are intentionally not presented as
# current market prices; workbook comments and the methodology sheet say so.
LEGACY_RATES = {
    "qwen/qwen3-235b-a22b-2507": (0.0235, 0.0787),
    "deepseek/deepseek-chat-v3-0324": (0.0469, 0.165),
    "deepseek/deepseek-r1": (0.342, 1.7),
    "openai/gpt-4o": (0.556, 1.4),
    "meta-llama/llama-3.1-70b-instruct": (0.013, 0.016),
}

MODEL_ORDER = [
    "openai/gpt-4o",
    "qwen/qwen3-235b-a22b-2507",
    "deepseek/deepseek-chat-v3-0324",
    "deepseek/deepseek-v3.2",
    "deepseek/deepseek-r1",
    "meta-llama/llama-3.1-70b-instruct",
    "google/gemini-pro-1.5",
    "google/gemini-3.8-flash",
    "z-ai/glm-5",
    "x-ai/grok-4.6",
    "moonshotai/kimi-k2-0905",
]

DEFAULT_SYSTEM = (
    "You are a chemistry assistant. Always respond with valid JSON only. "
    "No reasoning, no explanation."
)
CHAT_OVERHEAD_TOKENS = 11
MAX_ATTEMPTS = 3


@dataclass
class TaskContext:
    branch: str
    system_prompt: str
    correction_format: str


def literal_assignment(path: Path, name: str):
    """Read a top-level literal assignment without importing the runner."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == name for target in targets):
                return ast.literal_eval(node.value)
    raise KeyError(f"{name} not found in {path}")


def load_task_contexts() -> dict[str, TaskContext]:
    contexts: dict[str, TaskContext] = {}
    for branch, directory in BRANCHES.items():
        runner = directory / "run_benchmark.py"
        systems = literal_assignment(runner, "SYSTEM_PROMPTS")
        corrections = literal_assignment(runner, "CORRECTION_FORMAT")
        for task, system_prompt in systems.items():
            contexts[task] = TaskContext(
                branch=branch,
                system_prompt=system_prompt or DEFAULT_SYSTEM,
                correction_format=corrections.get(task, "valid JSON"),
            )
    return contexts


def token_counter():
    encoding = tiktoken.get_encoding("o200k_base")

    def count(text) -> int:
        return len(encoding.encode(str(text or "")))

    return count


def chat_input_tokens(count, system_prompt: str, user_prompt: str) -> int:
    # 11 is a documented workbook assumption for two chat messages and
    # assistant priming. Provider-specific response-format overhead is unknown.
    return count(system_prompt) + count(user_prompt) + CHAT_OVERHEAD_TOKENS


def correction_prompt(original_prompt: str, bad_response_proxy: str, expected: str) -> str:
    return (
        f"{original_prompt}\n\n"
        f"[Note: your previous response could not be parsed: {bad_response_proxy!r}]\n"
        f"Respond ONLY with valid JSON in exactly this format: {expected}"
    )


def model_sort_key(model: str):
    try:
        return (0, MODEL_ORDER.index(model))
    except ValueError:
        return (1, model)


def load_sources(count):
    contexts = load_task_contexts()
    sample_lookup: dict[str, dict] = {}
    full_by_task: dict[str, list[dict]] = defaultdict(list)
    source_benchmark_files = []

    for branch, directory in BRANCHES.items():
        benchmark_path = directory / "benchmark.json"
        source_benchmark_files.append(str(benchmark_path.relative_to(ROOT)))
        with benchmark_path.open(encoding="utf-8") as handle:
            samples = json.load(handle)
        for sample in samples:
            sample_lookup[sample["sample_id"]] = sample
            full_by_task[sample["task"]].append(sample)

    result_sets = []
    result_files = []
    for branch, directory in BRANCHES.items():
        for path in sorted((directory / "results").glob("*_100ppt.json")):
            with path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
            result_sets.append((branch, path, payload))
            result_files.append(str(path.relative_to(ROOT)))

    observed = defaultdict(
        lambda: {
            "rows": 0,
            "successful": 0,
            "errors": 0,
            "corrections": 0,
            "initial_input": 0,
            "correction_input": 0,
            "error_retry_extra": 0,
            "recorded_output": 0,
            "hidden_output": 0,
            "nonempty_success": 0,
            "source_files": set(),
        }
    )
    model_slugs: dict[str, set[str]] = defaultdict(set)

    for branch, path, payload in result_sets:
        model = payload.get("model") or path.name.removesuffix("_100ppt.json")
        model_slugs[model].add(path.name.removesuffix("_100ppt.json"))
        seen_ids = set()
        for result in payload.get("results", []):
            sample_id = result.get("sample_id")
            if sample_id in seen_ids:
                continue
            seen_ids.add(sample_id)
            sample = sample_lookup.get(sample_id)
            if sample is None:
                raise KeyError(f"Result sample {sample_id!r} is missing from benchmark.json")
            task = result["task"]
            context = contexts[task]
            key = (model, branch, task)
            agg = observed[key]
            agg["rows"] += 1
            agg["source_files"].add(str(path.relative_to(ROOT)))

            base_input = chat_input_tokens(count, context.system_prompt, sample["input"])
            agg["initial_input"] += base_input

            is_error = bool(result.get("error"))
            if is_error:
                agg["errors"] += 1
                # A failed logical call can be sent up to three times. The base
                # estimate already includes the first call, hence two extras.
                agg["error_retry_extra"] += (MAX_ATTEMPTS - 1) * base_input
            else:
                agg["successful"] += 1

            raw_response = result.get("raw_response") or ""
            raw_tokens = count(raw_response)
            agg["recorded_output"] += raw_tokens
            if not is_error and raw_response:
                agg["nonempty_success"] += 1

            if result.get("correction"):
                agg["corrections"] += 1
                # The cache keeps only the corrected response, not the invalid
                # first response. Use the corrected response as a length proxy.
                proxy_prompt = correction_prompt(
                    sample["input"], raw_response, context.correction_format
                )
                agg["correction_input"] += chat_input_tokens(
                    count, context.system_prompt, proxy_prompt
                )
                agg["hidden_output"] += raw_tokens

    full_stats = {}
    for task, samples in full_by_task.items():
        context = contexts[task]
        full_stats[task] = {
            "branch": context.branch,
            "n": len(samples),
            "initial_input": sum(
                chat_input_tokens(count, context.system_prompt, sample["input"])
                for sample in samples
            ),
            "reference_output": sum(count(sample.get("output", "")) for sample in samples),
        }

    # Task-level observed fallback for models without a usable response.
    global_outputs = defaultdict(lambda: {"tokens": 0, "n": 0})
    for (_model, _branch, task), agg in observed.items():
        global_outputs[task]["tokens"] += agg["recorded_output"]
        global_outputs[task]["n"] += agg["nonempty_success"]

    return {
        "contexts": contexts,
        "observed": observed,
        "model_slugs": model_slugs,
        "models": sorted(model_slugs, key=model_sort_key),
        "full_stats": full_stats,
        "global_outputs": global_outputs,
        "benchmark_files": source_benchmark_files,
        "result_files": result_files,
    }


# ---- Workbook styling -----------------------------------------------------

NAVY = "17365D"
BLUE = "1F4E78"
TEAL = "00A6A6"
LIGHT_BLUE = "D9EAF7"
PALE_TEAL = "DDEBF7"
WHITE = "FFFFFF"
GRAY = "666666"
LIGHT_GRAY = "E7E6E6"
YELLOW = "FFF2CC"
RED = "F4CCCC"
GREEN = "008000"
INPUT_BLUE = "0000FF"
BLACK = "000000"
THIN_GRAY = Side(style="thin", color="B7B7B7")


def apply_base_style(ws):
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 90
    for row in ws.iter_rows():
        for cell in row:
            cell.font = Font(name="Arial", size=10, color=BLACK)
            cell.alignment = Alignment(vertical="top")


def add_title(ws, title: str, subtitle: str, end_col: int):
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=end_col)
    cell = ws.cell(1, 1, title)
    cell.font = Font(name="Arial", size=18, bold=True, color=WHITE)
    cell.fill = PatternFill("solid", fgColor=NAVY)
    cell.alignment = Alignment(vertical="center")
    ws.row_dimensions[1].height = 30

    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=end_col)
    cell = ws.cell(2, 1, subtitle)
    cell.font = Font(name="Arial", size=10, italic=True, color=GRAY)
    cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.row_dimensions[2].height = 32


def style_header(ws, row: int, end_col: int):
    for cell in ws[row][:end_col]:
        cell.font = Font(name="Arial", size=10, bold=True, color=WHITE)
        cell.fill = PatternFill("solid", fgColor=BLUE)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = Border(bottom=THIN_GRAY)
    ws.row_dimensions[row].height = 44


def add_table(ws, start_row: int, end_row: int, end_col: int, name: str):
    if end_row <= start_row:
        return
    ref = f"A{start_row}:{ws.cell(start_row, end_col).column_letter}{end_row}"
    table = Table(displayName=name, ref=ref)
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=True,
        showColumnStripes=False,
    )
    ws.add_table(table)


def set_widths(ws, widths: dict[str, float]):
    for column, width in widths.items():
        ws.column_dimensions[column].width = width


def style_data_area(ws, start_row: int, end_row: int, start_col: int, end_col: int):
    for row in ws.iter_rows(
        min_row=start_row, max_row=end_row, min_col=start_col, max_col=end_col
    ):
        for cell in row:
            cell.border = Border(bottom=Side(style="hair", color="D9D9D9"))
            if isinstance(cell.value, str) and cell.value.startswith("="):
                cell.font = Font(name="Arial", size=10, color=BLACK)


def build_observed_detail(wb: Workbook, data) -> list[dict]:
    ws = wb.create_sheet("Observed by task")
    headers = [
        "Model",
        "Block",
        "Task",
        "Result rows",
        "Successful",
        "API errors",
        "Corrections",
        "Logical calls",
        "Input: initial",
        "Input: corrections (estimate)",
        "Input: minimum",
        "Extra input at max retry",
        "Input: upper bound",
        "Output: recorded",
        "Hidden output before correction",
        "Output: estimated total",
        "Total tokens (minimum)",
        "Mean input / call",
        "Mean output / success",
        "Output source",
        "Results file",
    ]
    add_title(
        ws,
        "Observed tokens by task",
        "100 samples per task; o200k_base; initial calls + known corrections.",
        len(headers),
    )
    header_row = 4
    ws.append([])
    ws.append(headers)
    detail_rows = []
    row_num = header_row + 1
    for (model, branch, task), agg in sorted(
        data["observed"].items(), key=lambda item: (model_sort_key(item[0][0]), item[0][1], item[0][2])
    ):
        output_basis = (
            "Recorded raw_response; the invalid first response is estimated by the length of the final one"
            if agg["corrections"]
            else "Recorded raw_response"
        )
        values = [
            model,
            BENCHMARK_LABELS[branch],
            task,
            agg["rows"],
            agg["successful"],
            agg["errors"],
            agg["corrections"],
            f"=D{row_num}+G{row_num}",
            agg["initial_input"],
            agg["correction_input"],
            f"=I{row_num}+J{row_num}",
            agg["error_retry_extra"],
            f"=K{row_num}+L{row_num}",
            agg["recorded_output"],
            agg["hidden_output"],
            f"=N{row_num}+O{row_num}",
            f"=K{row_num}+P{row_num}",
            f'=IF(H{row_num}>0,K{row_num}/H{row_num},0)',
            f'=IF(E{row_num}>0,P{row_num}/E{row_num},0)',
            output_basis,
            "; ".join(sorted(agg["source_files"])),
        ]
        ws.append(values)
        detail_rows.append({"model": model, "branch": branch, "task": task, "agg": agg})
        for col in [4, 5, 6, 7, 9, 10, 12, 14, 15]:
            ws.cell(row_num, col).font = Font(name="Arial", size=10, color=INPUT_BLUE)
        if agg["errors"]:
            ws.cell(row_num, 6).fill = PatternFill("solid", fgColor=RED)
        if agg["corrections"]:
            ws.cell(row_num, 7).fill = PatternFill("solid", fgColor=YELLOW)
        row_num += 1

    style_header(ws, header_row, len(headers))
    style_data_area(ws, header_row + 1, row_num - 1, 1, len(headers))
    for row in range(header_row + 1, row_num):
        for col in range(4, 20):
            ws.cell(row, col).number_format = "#,##0"
        ws.cell(row, 18).number_format = "#,##0.0"
        ws.cell(row, 19).number_format = "#,##0.0"
    add_table(ws, header_row, row_num - 1, len(headers), "ObservedTaskTable")
    ws.freeze_panes = "D5"
    ws.auto_filter.ref = f"A{header_row}:U{row_num - 1}"
    set_widths(
        ws,
        {
            "A": 34,
            "B": 20,
            "C": 30,
            "D": 14,
            "E": 11,
            "F": 11,
            "G": 11,
            "H": 15,
            "I": 16,
            "J": 18,
            "K": 16,
            "L": 18,
            "M": 18,
            "N": 18,
            "O": 20,
            "P": 18,
            "Q": 19,
            "R": 17,
            "S": 17,
            "T": 48,
            "U": 58,
        },
    )
    apply_base_style(ws)
    # Re-apply title/header after base font initialization.
    add_title(
        ws,
        "Observed tokens by task",
        "100 samples per task; o200k_base; initial calls + known corrections.",
        len(headers),
    )
    style_header(ws, header_row, len(headers))
    for row in range(header_row + 1, row_num):
        for col in [4, 5, 6, 7, 9, 10, 12, 14, 15]:
            ws.cell(row, col).font = Font(name="Arial", size=10, color=INPUT_BLUE)
    return detail_rows


def build_observed_summary(wb: Workbook, data, detail_rows):
    ws = wb.create_sheet("Observed 100ppt", 0)
    headers = [
        "Model",
        "Tasks covered",
        "Result rows",
        "Successful",
        "API errors",
        "Corrections",
        "Logical calls",
        "Input: minimum",
        "Input: upper bound",
        "Output: recorded",
        "Hidden output (estimate)",
        "Output: total",
        "Total tokens",
        "Mean input / call",
        "Mean output / success",
        "Full benchmark coverage",
        "Comment",
    ]
    add_title(
        ws,
        "Token budget by model — observed runs",
        "Comparable *_100ppt.json files. The lower bound excludes unknown transport retries; the upper bound adds the maximum retries only for recorded errors.",
        len(headers),
    )
    ws.append([])
    ws.append(headers)
    header_row = 4
    first_detail = 5
    last_detail = 4 + len(detail_rows)
    row_num = 5
    full_samples = sum(stat["n"] for stat in data["full_stats"].values())

    for model in data["models"]:
        detail_model_rows = [row for row in detail_rows if row["model"] == model]
        tasks_covered = len(detail_model_rows)
        comment = []
        total_errors = sum(row["agg"]["errors"] for row in detail_model_rows)
        if total_errors:
            comment.append(f"API errors present: {total_errors}")
        if tasks_covered < len(data["full_stats"]):
            comment.append(f"Results available for {tasks_covered} of {len(data['full_stats'])} tasks")
        if not comment:
            comment.append("Complete 100ppt set with no API errors")

        criteria = f'"{model}"'
        values = [
            model,
            tasks_covered,
            f'=SUMIF(\'Observed by task\'!$A${first_detail}:$A${last_detail},{criteria},\'Observed by task\'!$D${first_detail}:$D${last_detail})',
            f'=SUMIF(\'Observed by task\'!$A${first_detail}:$A${last_detail},{criteria},\'Observed by task\'!$E${first_detail}:$E${last_detail})',
            f'=SUMIF(\'Observed by task\'!$A${first_detail}:$A${last_detail},{criteria},\'Observed by task\'!$F${first_detail}:$F${last_detail})',
            f'=SUMIF(\'Observed by task\'!$A${first_detail}:$A${last_detail},{criteria},\'Observed by task\'!$G${first_detail}:$G${last_detail})',
            f"=C{row_num}+F{row_num}",
            f'=SUMIF(\'Observed by task\'!$A${first_detail}:$A${last_detail},{criteria},\'Observed by task\'!$K${first_detail}:$K${last_detail})',
            f'=SUMIF(\'Observed by task\'!$A${first_detail}:$A${last_detail},{criteria},\'Observed by task\'!$M${first_detail}:$M${last_detail})',
            f'=SUMIF(\'Observed by task\'!$A${first_detail}:$A${last_detail},{criteria},\'Observed by task\'!$N${first_detail}:$N${last_detail})',
            f'=SUMIF(\'Observed by task\'!$A${first_detail}:$A${last_detail},{criteria},\'Observed by task\'!$O${first_detail}:$O${last_detail})',
            f"=J{row_num}+K{row_num}",
            f"=H{row_num}+L{row_num}",
            f'=IF(G{row_num}>0,H{row_num}/G{row_num},0)',
            f'=IF(D{row_num}>0,L{row_num}/D{row_num},0)',
            f"=C{row_num}/{full_samples}",
            "; ".join(comment),
        ]
        ws.append(values)
        ws.cell(row_num, 2).font = Font(name="Arial", size=10, color=INPUT_BLUE)
        for col in range(3, 17):
            ws.cell(row_num, col).font = Font(name="Arial", size=10, color=GREEN)
        if total_errors:
            ws.cell(row_num, 5).fill = PatternFill("solid", fgColor=RED)
        row_num += 1

    style_header(ws, header_row, len(headers))
    style_data_area(ws, header_row + 1, row_num - 1, 1, len(headers))
    for row in range(5, row_num):
        for col in range(2, 16):
            ws.cell(row, col).number_format = "#,##0"
        ws.cell(row, 14).number_format = "#,##0.0"
        ws.cell(row, 15).number_format = "#,##0.0"
        ws.cell(row, 16).number_format = "0.0%"
    add_table(ws, header_row, row_num - 1, len(headers), "ObservedSummaryTable")
    ws.freeze_panes = "B5"
    set_widths(
        ws,
        {
            "A": 35,
            "B": 13,
            "C": 16,
            "D": 12,
            "E": 12,
            "F": 12,
            "G": 16,
            "H": 17,
            "I": 19,
            "J": 18,
            "K": 20,
            "L": 16,
            "M": 17,
            "N": 18,
            "O": 18,
            "P": 18,
            "Q": 46,
        },
    )
    apply_base_style(ws)
    add_title(
        ws,
        "Token budget by model — observed runs",
        "Comparable *_100ppt.json files. The lower bound excludes unknown transport retries; the upper bound adds the maximum retries only for recorded errors.",
        len(headers),
    )
    style_header(ws, header_row, len(headers))
    for row in range(header_row + 1, row_num):
        ws.cell(row, 2).font = Font(name="Arial", size=10, color=INPUT_BLUE)
        for col in range(3, 17):
            if isinstance(ws.cell(row, col).value, str) and ws.cell(row, col).value.startswith("="):
                ws.cell(row, col).font = Font(name="Arial", size=10, color=GREEN)


def build_forecast_detail(wb: Workbook, data) -> list[dict]:
    ws = wb.create_sheet("Forecast by task")
    headers = [
        "Model",
        "Block",
        "Task",
        "Samples in full set",
        "Initial input (exact)",
        "Observations with a response",
        "Correction rate",
        "Corrections (forecast)",
        "Mean correction input",
        "Correction input (forecast)",
        "Total input",
        "Mean final output",
        "Source of the mean",
        "Final output (forecast)",
        "Mean hidden output / correction",
        "Hidden output (forecast)",
        "Total output",
        "Total tokens",
    ]
    add_title(
        ws,
        "Full benchmark forecast by task",
        "55,000 samples per model. Input is counted from the full benchmark.json files; output from the mean actual 100ppt responses, with a task-level fallback.",
        len(headers),
    )
    ws.append([])
    ws.append(headers)
    header_row = 4
    row_num = 5
    projection_rows = []
    tasks_sorted = sorted(
        data["full_stats"],
        key=lambda task: (list(BRANCHES).index(data["full_stats"][task]["branch"]), task),
    )

    for model in data["models"]:
        for task in tasks_sorted:
            full = data["full_stats"][task]
            branch = full["branch"]
            agg = data["observed"].get((model, branch, task))
            agg = agg or {
                "successful": 0,
                "corrections": 0,
                "correction_input": 0,
                "recorded_output": 0,
                "hidden_output": 0,
                "nonempty_success": 0,
            }

            successful = agg["successful"]
            corr_rate = agg["corrections"] / successful if successful else 0.0
            avg_corr_input = (
                agg["correction_input"] / agg["corrections"] if agg["corrections"] else 0.0
            )
            if agg["nonempty_success"]:
                avg_output = agg["recorded_output"] / agg["nonempty_success"]
                output_source = "Model mean over 100ppt"
            else:
                fallback = data["global_outputs"][task]
                if fallback["n"]:
                    avg_output = fallback["tokens"] / fallback["n"]
                    output_source = "Fallback: mean of other models on this task"
                else:
                    avg_output = full["reference_output"] / full["n"]
                    output_source = "Fallback: reference output from benchmark.json"
            avg_hidden = (
                agg["hidden_output"] / agg["corrections"]
                if agg["corrections"]
                else avg_output
            )

            values = [
                model,
                BENCHMARK_LABELS[branch],
                task,
                full["n"],
                full["initial_input"],
                successful,
                corr_rate,
                f"=ROUND(D{row_num}*G{row_num},0)",
                avg_corr_input,
                f"=H{row_num}*I{row_num}",
                f"=E{row_num}+J{row_num}",
                avg_output,
                output_source,
                f"=D{row_num}*L{row_num}",
                avg_hidden,
                f"=H{row_num}*O{row_num}",
                f"=N{row_num}+P{row_num}",
                f"=K{row_num}+Q{row_num}",
            ]
            ws.append(values)
            projection_rows.append({"model": model, "task": task, "source": output_source})
            for col in [4, 5, 6, 7, 9, 12, 15]:
                ws.cell(row_num, col).font = Font(name="Arial", size=10, color=INPUT_BLUE)
            if output_source.startswith("Fallback"):
                ws.cell(row_num, 13).fill = PatternFill("solid", fgColor=YELLOW)
            row_num += 1

    style_header(ws, header_row, len(headers))
    style_data_area(ws, header_row + 1, row_num - 1, 1, len(headers))
    for row in range(5, row_num):
        for col in range(4, 19):
            ws.cell(row, col).number_format = "#,##0.0"
        ws.cell(row, 7).number_format = "0.0%"
        for col in [4, 5, 6, 8, 10, 11, 14, 16, 17, 18]:
            ws.cell(row, col).number_format = "#,##0"
    add_table(ws, header_row, row_num - 1, len(headers), "ForecastTaskTable")
    ws.freeze_panes = "D5"
    set_widths(
        ws,
        {
            "A": 35,
            "B": 20,
            "C": 30,
            "D": 17,
            "E": 18,
            "F": 18,
            "G": 14,
            "H": 17,
            "I": 20,
            "J": 21,
            "K": 16,
            "L": 20,
            "M": 46,
            "N": 20,
            "O": 22,
            "P": 20,
            "Q": 16,
            "R": 16,
        },
    )
    apply_base_style(ws)
    add_title(
        ws,
        "Full benchmark forecast by task",
        "55,000 samples per model. Input is counted from the full benchmark.json files; output from the mean actual 100ppt responses, with a task-level fallback.",
        len(headers),
    )
    style_header(ws, header_row, len(headers))
    for row in range(header_row + 1, row_num):
        for col in [4, 5, 6, 7, 9, 12, 15]:
            ws.cell(row, col).font = Font(name="Arial", size=10, color=INPUT_BLUE)
    return projection_rows


def build_forecast_summary(wb: Workbook, data, projection_rows):
    ws = wb.create_sheet("Full forecast", 1)
    headers = [
        "Model",
        "Samples",
        "Initial input",
        "Corrections (forecast)",
        "Correction input",
        "Total input",
        "Final output",
        "Hidden correction output",
        "Total output",
        "Total tokens",
        "Input rate, $ / 1M",
        "Output rate, $ / 1M",
        "Input cost, $",
        "Output cost, $",
        "Total, $",
        "Fallback tasks",
        "Comment",
    ]
    add_title(
        ws,
        "Token forecast for the full ChemBench-Struct",
        "5,000 samples × 11 tasks = 55,000 requests per model. Prices are editable legacy values from scripts/estimate_tokens.py, not the provider's current price list.",
        len(headers),
    )
    ws.append([])
    ws.append(headers)
    header_row = 4
    first_detail = 5
    last_detail = 4 + len(projection_rows)
    full_samples = sum(stat["n"] for stat in data["full_stats"].values())
    row_num = 5
    for model in data["models"]:
        criteria = f'"{model}"'
        fallback_count = sum(
            1
            for item in projection_rows
            if item["model"] == model and item["source"].startswith("Fallback")
        )
        rate_in, rate_out = LEGACY_RATES.get(model, (None, None))
        comment = (
            "Legacy rates filled in; update them before budgeting"
            if rate_in is not None
            else "No price in the repository — fill in the yellow cells"
        )
        values = [
            model,
            full_samples,
            f'=SUMIF(\'Forecast by task\'!$A${first_detail}:$A${last_detail},{criteria},\'Forecast by task\'!$E${first_detail}:$E${last_detail})',
            f'=SUMIF(\'Forecast by task\'!$A${first_detail}:$A${last_detail},{criteria},\'Forecast by task\'!$H${first_detail}:$H${last_detail})',
            f'=SUMIF(\'Forecast by task\'!$A${first_detail}:$A${last_detail},{criteria},\'Forecast by task\'!$J${first_detail}:$J${last_detail})',
            f"=C{row_num}+E{row_num}",
            f'=SUMIF(\'Forecast by task\'!$A${first_detail}:$A${last_detail},{criteria},\'Forecast by task\'!$N${first_detail}:$N${last_detail})',
            f'=SUMIF(\'Forecast by task\'!$A${first_detail}:$A${last_detail},{criteria},\'Forecast by task\'!$P${first_detail}:$P${last_detail})',
            f"=G{row_num}+H{row_num}",
            f"=F{row_num}+I{row_num}",
            rate_in,
            rate_out,
            f'=IF(OR(K{row_num}="",K{row_num}=0),"",F{row_num}/1000000*K{row_num})',
            f'=IF(OR(L{row_num}="",L{row_num}=0),"",I{row_num}/1000000*L{row_num})',
            f'=IF(OR(M{row_num}="",N{row_num}=""),"",M{row_num}+N{row_num})',
            fallback_count,
            comment,
        ]
        ws.append(values)
        ws.cell(row_num, 2).font = Font(name="Arial", size=10, color=INPUT_BLUE)
        for col in range(3, 11):
            ws.cell(row_num, col).font = Font(name="Arial", size=10, color=GREEN)
        for col in [11, 12]:
            ws.cell(row_num, col).fill = PatternFill("solid", fgColor=YELLOW)
            ws.cell(row_num, col).font = Font(name="Arial", size=10, color=INPUT_BLUE)
            ws.cell(row_num, col).comment = Comment(
                "Editable rate. If filled in, its source is the existing "
                "scripts/estimate_tokens.py in the repository; the price has not been checked against current pricing.",
                "Codex",
            )
        if fallback_count:
            ws.cell(row_num, 16).fill = PatternFill("solid", fgColor=YELLOW)
        row_num += 1

    style_header(ws, header_row, len(headers))
    style_data_area(ws, header_row + 1, row_num - 1, 1, len(headers))
    for row in range(5, row_num):
        for col in range(2, 11):
            ws.cell(row, col).number_format = "#,##0"
        for col in [11, 12]:
            ws.cell(row, col).number_format = "$0.0000"
        for col in [13, 14, 15]:
            ws.cell(row, col).number_format = "$#,##0.00"
        ws.cell(row, 16).number_format = "0"
    add_table(ws, header_row, row_num - 1, len(headers), "ForecastSummaryTable")
    ws.freeze_panes = "B5"
    set_widths(
        ws,
        {
            "A": 35,
            "B": 13,
            "C": 18,
            "D": 18,
            "E": 18,
            "F": 16,
            "G": 18,
            "H": 22,
            "I": 16,
            "J": 16,
            "K": 18,
            "L": 19,
            "M": 18,
            "N": 19,
            "O": 14,
            "P": 14,
            "Q": 48,
        },
    )

    chart = BarChart()
    chart.type = "bar"
    chart.style = 10
    chart.grouping = "stacked"
    chart.overlap = 100
    chart.title = "Forecast input and output tokens"
    chart.y_axis.title = "Model"
    chart.x_axis.title = "Tokens"
    input_ref = Reference(ws, min_col=6, min_row=4, max_row=row_num - 1)
    output_ref = Reference(ws, min_col=9, min_row=4, max_row=row_num - 1)
    categories = Reference(ws, min_col=1, min_row=5, max_row=row_num - 1)
    chart.add_data(input_ref, titles_from_data=True, from_rows=False)
    chart.add_data(output_ref, titles_from_data=True, from_rows=False)
    chart.set_categories(categories)
    chart.height = 9
    chart.width = 21
    ws.add_chart(chart, "A19")

    apply_base_style(ws)
    add_title(
        ws,
        "Token forecast for the full ChemBench-Struct",
        "5,000 samples × 11 tasks = 55,000 requests per model. Prices are editable legacy values from scripts/estimate_tokens.py, not the provider's current price list.",
        len(headers),
    )
    style_header(ws, header_row, len(headers))
    for row in range(header_row + 1, row_num):
        ws.cell(row, 2).font = Font(name="Arial", size=10, color=INPUT_BLUE)
        for col in range(3, 11):
            if isinstance(ws.cell(row, col).value, str) and ws.cell(row, col).value.startswith("="):
                ws.cell(row, col).font = Font(name="Arial", size=10, color=GREEN)
        for col in [11, 12]:
            ws.cell(row, col).font = Font(name="Arial", size=10, color=INPUT_BLUE)


def build_methodology(wb: Workbook, data):
    ws = wb.create_sheet("Methodology")
    add_title(
        ws,
        "Methodology and assumptions",
        "All yellow cells are assumptions or editable rates; blue numbers are source data; green formulas are references to other sheets.",
        6,
    )
    rows = [
        ("Parameter", "Value", "Explanation / source"),
        (
            "Observation scope",
            "*_100ppt.json",
            "All final files with 100 samples per task in Branches/*/benchmark/results.",
        ),
        (
            "Full set",
            "55,000 samples",
            "11 tasks × 5,000 records in the current benchmark.json files.",
        ),
        (
            "Tokenizer",
            "tiktoken o200k_base",
            "A single reference so that models are comparable; this is an estimate, not provider-native usage.",
        ),
        (
            "Chat overhead",
            CHAT_OVERHEAD_TOKENS,
            "Estimate for system + user + assistant priming in one call. response_format overhead is not included.",
        ),
        (
            "Input tokens",
            "system + user + overhead",
            "The system prompt is read from run_benchmark.py, the user prompt from benchmark.json.",
        ),
        (
            "Known correction",
            "Second call",
            "correction=true adds a repeated system prompt and an extended user prompt.",
        ),
        (
            "Unknown first response",
            "Proxy = length of the final response",
            "In the result cache the invalid first response was replaced by the corrected one, so its length is unavailable.",
        ),
        (
            "API errors",
            f"1–{MAX_ATTEMPTS} attempts",
            "The minimum counts one logical call; the upper bound adds two resends only for error=true.",
        ),
        (
            "Successful transport retries",
            "Not counted",
            "The number of attempts is not saved; actual billed usage may be higher.",
        ),
        (
            "Reasoning tokens",
            "Not counted",
            "Only content is saved in the results. The provider's hidden reasoning/thinking tokens are not available.",
        ),
        (
            "Output forecast",
            "Model mean × 5,000",
            "If a model has no successful responses on a task, the mean of other models on the same task is used (fallback).",
        ),
        (
            "Correction forecast",
            "Observed rate × 5,000",
            "For tasks with no successful observations the correction rate is taken as zero.",
        ),
        (
            "API rates",
            "Legacy, editable",
            "Only five rates from the existing scripts/estimate_tokens.py; not checked against current pricing. Empty rates must be filled in by hand.",
        ),
        (
            "Build date",
            "2026-09-28",
            "Local date of the current session.",
        ),
    ]

    for row in rows:
        ws.append(row)
    header_row = 3
    # The first appended row lands on row 3 because rows 1–2 are occupied.
    style_header(ws, header_row, 3)
    for row in range(4, 3 + len(rows)):
        ws.cell(row, 2).fill = PatternFill("solid", fgColor=YELLOW)
        ws.cell(row, 2).font = Font(name="Arial", size=10, color=INPUT_BLUE)
        for col in range(1, 4):
            ws.cell(row, col).alignment = Alignment(vertical="top", wrap_text=True)
            ws.cell(row, col).border = Border(bottom=Side(style="hair", color="D9D9D9"))

    source_start = 3 + len(rows) + 2
    ws.cell(source_start, 1, "Benchmark files")
    ws.cell(source_start, 1).font = Font(name="Arial", size=12, bold=True, color=NAVY)
    row = source_start + 1
    for path in data["benchmark_files"]:
        ws.cell(row, 1, path)
        row += 1
    row += 1
    ws.cell(row, 1, "Result files")
    ws.cell(row, 1).font = Font(name="Arial", size=12, bold=True, color=NAVY)
    row += 1
    for path in data["result_files"]:
        ws.cell(row, 1, path)
        row += 1

    set_widths(ws, {"A": 36, "B": 32, "C": 100, "D": 3, "E": 3, "F": 3})
    ws.freeze_panes = "A4"
    apply_base_style(ws)
    add_title(
        ws,
        "Methodology and assumptions",
        "All yellow cells are assumptions or editable rates; blue numbers are source data; green formulas are references to other sheets.",
        6,
    )
    style_header(ws, header_row, 3)
    for row in range(4, 3 + len(rows)):
        ws.cell(row, 2).font = Font(name="Arial", size=10, color=INPUT_BLUE)


def calculate_full_run_rows(data) -> list[dict]:
    """Return model/task projections used by the compact visible summary."""
    rows = []
    tasks_sorted = sorted(
        data["full_stats"],
        key=lambda task: (list(BRANCHES).index(data["full_stats"][task]["branch"]), task),
    )
    for model in data["models"]:
        for task in tasks_sorted:
            full = data["full_stats"][task]
            branch = full["branch"]
            agg = data["observed"].get((model, branch, task)) or {
                "successful": 0,
                "corrections": 0,
                "correction_input": 0,
                "recorded_output": 0,
                "hidden_output": 0,
                "nonempty_success": 0,
            }

            successful = agg["successful"]
            corr_rate = agg["corrections"] / successful if successful else 0.0
            projected_corrections = int(full["n"] * corr_rate + 0.5)
            avg_corr_input = (
                agg["correction_input"] / agg["corrections"] if agg["corrections"] else 0.0
            )
            input_tokens = full["initial_input"] + projected_corrections * avg_corr_input

            if agg["nonempty_success"]:
                avg_output = agg["recorded_output"] / agg["nonempty_success"]
            else:
                fallback = data["global_outputs"][task]
                avg_output = (
                    fallback["tokens"] / fallback["n"]
                    if fallback["n"]
                    else full["reference_output"] / full["n"]
                )
            avg_hidden = (
                agg["hidden_output"] / agg["corrections"]
                if agg["corrections"]
                else avg_output
            )
            output_tokens = full["n"] * avg_output + projected_corrections * avg_hidden
            rows.append(
                {
                    "model": model,
                    "task": task,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                }
            )
    return rows


def build_compact_workbook(data) -> Workbook:
    """Create one visible sheet with only input, output and total tokens."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Token budget"
    calc = wb.create_sheet("Calculation")

    projection_rows = calculate_full_run_rows(data)
    calc.append(["Model", "Task", "Input tokens", "Output tokens"])
    for item in projection_rows:
        calc.append(
            [item["model"], item["task"], item["input_tokens"], item["output_tokens"]]
        )
    calc.sheet_state = "veryHidden"

    ws.merge_cells("A1:D1")
    ws["A1"] = "Tokens for a full ChemBench-Struct run"
    ws["A1"].font = Font(name="Arial", size=17, bold=True, color=WHITE)
    ws["A1"].fill = PatternFill("solid", fgColor=NAVY)
    ws["A1"].alignment = Alignment(vertical="center")
    ws.row_dimensions[1].height = 30

    headers = ["Model", "Input tokens", "Output tokens", "Total tokens"]
    for col, value in enumerate(headers, 1):
        ws.cell(3, col, value)
    style_header(ws, 3, 4)
    ws["B3"].comment = Comment(
        "Full-run estimate: 55,000 samples per model. System and user "
        "prompts are counted with o200k_base; forecast correction calls are added.",
        "Codex",
    )
    ws["C3"].comment = Comment(
        "Forecast from the model's mean recorded response in 100ppt. Where successful "
        "observations are missing, the mean of other models on the same task is used. The provider's hidden reasoning "
        "tokens are not included.",
        "Codex",
    )

    first_calc = 2
    last_calc = len(projection_rows) + 1
    first_row = 4
    for offset, model in enumerate(data["models"]):
        row = first_row + offset
        ws.cell(row, 1, model)
        ws.cell(
            row,
            2,
            f'=ROUND(SUMIF(\'Calculation\'!$A${first_calc}:$A${last_calc},A{row},\'Calculation\'!$C${first_calc}:$C${last_calc}),0)',
        )
        ws.cell(
            row,
            3,
            f'=ROUND(SUMIF(\'Calculation\'!$A${first_calc}:$A${last_calc},A{row},\'Calculation\'!$D${first_calc}:$D${last_calc}),0)',
        )
        ws.cell(row, 4, f"=B{row}+C{row}")
        ws.cell(row, 2).font = Font(name="Arial", size=10, color=GREEN)
        ws.cell(row, 3).font = Font(name="Arial", size=10, color=GREEN)
        ws.cell(row, 4).font = Font(name="Arial", size=10, color=BLACK)

    total_row = first_row + len(data["models"])
    ws.cell(total_row, 1, "TOTAL")
    ws.cell(total_row, 2, f"=SUM(B{first_row}:B{total_row - 1})")
    ws.cell(total_row, 3, f"=SUM(C{first_row}:C{total_row - 1})")
    ws.cell(total_row, 4, f"=SUM(D{first_row}:D{total_row - 1})")
    for cell in ws[total_row][:4]:
        cell.font = Font(name="Arial", size=11, bold=True, color=WHITE)
        cell.fill = PatternFill("solid", fgColor=TEAL)
        cell.border = Border(top=Side(style="medium", color=NAVY))

    for row in range(first_row, total_row + 1):
        for col in range(2, 5):
            ws.cell(row, col).number_format = "#,##0"
        for col in range(1, 5):
            ws.cell(row, col).border = Border(bottom=Side(style="hair", color="D9D9D9"))
            ws.cell(row, col).alignment = Alignment(vertical="center")
    for row in range(first_row, total_row):
        if row % 2 == 0:
            for col in range(1, 5):
                ws.cell(row, col).fill = PatternFill("solid", fgColor="F3F6F9")

    ws.freeze_panes = "B4"
    ws.auto_filter.ref = f"A3:D{total_row - 1}"
    set_widths(ws, {"A": 38, "B": 20, "C": 20, "D": 20})
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 100

    wb.calculation.fullCalcOnLoad = True
    wb.calculation.forceFullCalc = True
    wb.calculation.calcMode = "auto"
    return wb


def create_workbook(output_path: Path = OUTPUT):
    count = token_counter()
    data = load_sources(count)
    wb = build_compact_workbook(data)
    wb.save(output_path)
    return output_path


def verify_structure(output_path: Path):
    wb = load_workbook(output_path, data_only=False)
    expected = ["Token budget", "Calculation"]
    if wb.sheetnames != expected:
        raise AssertionError(f"Unexpected sheet order: {wb.sheetnames}")
    if wb["Calculation"].sheet_state != "veryHidden":
        raise AssertionError("Calculation sheet must stay hidden")
    formula_count = 0
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    formula_count += 1
    if formula_count < 30:
        raise AssertionError(f"Suspiciously few formulas: {formula_count}")
    return {"sheets": wb.sheetnames, "formulas": formula_count}


if __name__ == "__main__":
    path = create_workbook()
    verification = verify_structure(path)
    print(json.dumps({"output": str(path), **verification}, ensure_ascii=False, indent=2))
