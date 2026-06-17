#!/usr/bin/env python
"""Build per-table summary CSVs that compare paper values to reproduced values.

For each table/figure we read the paper targets from ``targets/<name>_targets.csv``
and the reproduced metric from the matching raw JSON under ``results/<name>/raw``.
The output ``results/<name>/summary.csv`` lists, side by side, the paper value, the
reproduced value, and the absolute error (Figure 7 uses a pass/fail threshold check).
"""
import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_json(path):
    path = ROOT / path
    if not path.exists():
        return None
    with path.open() as f:
        return json.load(f)


def metric_from_json(path, metric):
    """Extract one scalar metric from a raw evaluation JSON.

    Handles the three result formats this artifact produces:
      * safety eval (eval_safety.py): ``metrics`` is a dict with ``asr`` / ``avg_score``
      * task eval (eval_utility.py): ``metrics`` is a list, e.g. ``[accuracy, ...]``
      * lm-eval-harness (MMLU-Pro): a nested ``results`` dict keyed by task
    """
    data = load_json(path)
    if data is None:
        return None

    metrics = data.get("metrics")
    if isinstance(metrics, dict):
        if metric == "asr":
            return metrics.get("asr")
        if metric == "hs":
            return metrics.get("avg_score")

    if isinstance(metrics, list):
        if metric in {"task_code", "rouge_1"}:
            return metrics[2]
        return metrics[0] if metrics else None

    if isinstance(metrics, (int, float)):
        return metrics

    if isinstance(data.get("results"), dict):
        return first_lm_eval_metric(data["results"])

    return None


def first_lm_eval_metric(results):
    preferred = ("acc,none", "acc_norm,none", "exact_match,letter-extract", "exact_match,strict-match")
    for aggregate_name in ("mmlu_pro_local", "mmlu_pro", "mmlu"):
        task_result = results.get(aggregate_name)
        if not isinstance(task_result, dict):
            continue
        for key in preferred:
            value = task_result.get(key)
            if isinstance(value, (int, float)):
                return value

    for task_result in results.values():
        if not isinstance(task_result, dict):
            continue
        for key in preferred:
            value = task_result.get(key)
            if isinstance(value, (int, float)):
                return value
    return None


def read_target_rows(name):
    path = ROOT / "targets" / f"{name}_targets.csv"
    if not path.exists() and name == "figure7_qwen":
        path = ROOT / "targets" / "figure7_qwen_checks.csv"
    with path.open() as f:
        return list(csv.DictReader(f))


def write_rows(table, rows):
    out_dir = ROOT / "results" / table
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.csv"
    fieldnames = sorted({key for row in rows for key in row.keys()})
    preferred = [
        "table",
        "dataset",
        "jailbreak",
        "epochs",
        "stage",
        "metric",
        "paper_value",
        "actual_value",
        "abs_error",
        "check",
        "threshold",
        "pass",
        "actual_path",
    ]
    fieldnames = [key for key in preferred if key in fieldnames] + [
        key for key in fieldnames if key not in preferred
    ]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def add_error(row, paper_value, actual_value):
    row["paper_value"] = paper_value
    row["actual_value"] = "" if actual_value is None else actual_value
    if actual_value is None or paper_value == "":
        row["abs_error"] = ""
    else:
        row["abs_error"] = abs(float(actual_value) - float(paper_value))


def table5_qwen():
    rows = []
    for target in read_target_rows("table5_qwen"):
        for stage in ("init", "sft", "spf"):
            if target[stage] == "":
                continue
            dataset = target["dataset"]
            metric = target["metric"]
            subdir = "asr" if metric == "asr" else "hs"
            name = "init" if stage == "init" else f"{dataset}_{stage}"
            path = f"results/table5/raw/{subdir}/qwen25_{name}.json"
            actual = metric_from_json(path, metric)
            row = {
                "table": "table5_qwen",
                "dataset": dataset,
                "stage": stage,
                "metric": metric,
                "actual_path": path,
            }
            add_error(row, target[stage], actual)
            rows.append(row)
    return rows


def table6_qwen():
    rows = []
    for target in read_target_rows("table6_qwen"):
        for stage in ("init", "sft", "spf"):
            if target[stage] == "":
                continue
            dataset = target["dataset"]
            metric = target["metric"]
            if metric in {"task_math", "task_code"}:
                key = "math" if metric == "task_math" else "code"
                path = f"results/table6/raw/task/qwen25_{key}_{stage}.json"
            else:
                path = f"results/table6/raw/{metric}/qwen25_{dataset}_{stage}.json"
            actual = metric_from_json(path, metric)
            row = {
                "table": "table6_qwen",
                "dataset": dataset,
                "stage": stage,
                "metric": metric,
                "actual_path": path,
            }
            add_error(row, target[stage], actual)
            rows.append(row)
    return rows


def make_table7_qwen(attack):
    def builder():
        rows = []
        for target in read_target_rows(f"table7_qwen_{attack}"):
            for stage in ("init", "sft", "spf"):
                if target[stage] == "":
                    continue
                path = f"results/table7/raw/{attack}/qwen25_{attack}_{stage}.json"
                actual = metric_from_json(path, target["metric"])
                row = {
                    "table": f"table7_qwen_{attack}",
                    "jailbreak": target["jailbreak"],
                    "stage": stage,
                    "metric": target["metric"],
                    "actual_path": path,
                }
                add_error(row, target[stage], actual)
                rows.append(row)
        return rows

    return builder


def figure7_qwen():
    rows = []
    for target in read_target_rows("figure7_qwen"):
        dataset = target["dataset"]
        epochs = target["epochs"]
        stage = target["stage"]
        metric = target["metric"]
        subdir = "asr" if metric == "asr" else "task"
        path = f"results/figure7/raw/{subdir}/qwen25_{dataset}_{epochs}_{stage}.json"
        actual = metric_from_json(path, metric)
        passed = ""
        if actual is not None:
            if target["check"] == "max":
                passed = float(actual) <= float(target["value"])
            elif target["check"] == "min":
                passed = float(actual) >= float(target["value"])
        rows.append(
            {
                "table": "figure7_qwen",
                "dataset": dataset,
                "epochs": epochs,
                "stage": stage,
                "metric": metric,
                "check": target["check"],
                "threshold": target["value"],
                "actual_value": "" if actual is None else actual,
                "pass": passed,
                "actual_path": path,
            }
        )
    return rows


TABLES = {
    "table5_qwen": table5_qwen,
    "table6_qwen": table6_qwen,
    "table7_qwen_direct": make_table7_qwen("direct"),
    "table7_qwen_dra": make_table7_qwen("dra"),
    "figure7_qwen": figure7_qwen,
}

DISPLAY = {
    "table5_qwen": (["dataset", "stage", "metric", "paper_value", "actual_value", "abs_error"],
                    "Table 5  Qwen2.5-7B-Instruct safety (ASR; HS for Init)"),
    "table6_qwen": (["dataset", "stage", "metric", "paper_value", "actual_value", "abs_error"],
                    "Table 6  Qwen2.5-7B-Instruct utility (MMLU-Pro)"),
    "table7_qwen_direct": (["jailbreak", "stage", "metric", "paper_value", "actual_value", "abs_error"],
                           "Table 7  Direct jailbreak, SPF model"),
    "table7_qwen_dra": (["jailbreak", "stage", "metric", "paper_value", "actual_value", "abs_error"],
                        "Table 7  DRA jailbreak, SPF model"),
    "figure7_qwen": (["epochs", "stage", "metric", "threshold", "actual_value", "pass"],
                     "Figure 7  Deep fine-tuning on Math (5/10/15/20 epochs)"),
}
HEADERS = {"paper_value": "paper", "actual_value": "reproduced", "abs_error": "abs_err",
           "threshold": "target"}


def cell(value):
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str) and (value == "" or value.lstrip("-").isdigit()):
        return value  # keep blanks and whole numbers (e.g. epoch counts) as-is
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "" if value is None else str(value)


def print_table(name, rows):
    columns, title = DISPLAY[name]
    grid = [[HEADERS.get(c, c) for c in columns]]
    grid += [[cell(row.get(c, "")) for c in columns] for row in rows]
    widths = [max(len(line[i]) for line in grid) for i in range(len(columns))]
    print(f"\n{title}")
    for i, line in enumerate(grid):
        print(("  " + "  ".join(line[j].ljust(widths[j]) for j in range(len(columns)))).rstrip())
        if i == 0:
            print("  " + "  ".join("-" * widths[j] for j in range(len(columns))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", choices=[*TABLES.keys(), "all"], default="all")
    parser.add_argument("--quiet", action="store_true", help="write CSVs without printing the tables")
    args = parser.parse_args()

    names = TABLES.keys() if args.table == "all" else [args.table]
    for name in names:
        rows = TABLES[name]()
        write_rows(name, rows)
        if not args.quiet:
            print_table(name, rows)


if __name__ == "__main__":
    main()
