# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def read_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def adapter_path_for(tag: str, run_logs: Path) -> str:
    marker = run_logs / f"adapter_path_{tag}.txt"
    if marker.exists():
        return marker.read_text(encoding="utf-8").strip()
    return f"outputs/{tag}/final_adapter"


def candidate_record(tag: str, run_logs: Path, suffix: str) -> Dict[str, Any] | None:
    eval_tag = f"{tag}{suffix}"
    metrics_path = run_logs / f"metrics_{eval_tag}.json"
    quality_path = run_logs / f"quality_{eval_tag}.json"
    csv_path = run_logs / f"valid_{eval_tag}.csv"
    raw_path = run_logs / f"valid_{eval_tag}_raw.jsonl"
    if not metrics_path.exists():
        return None
    metrics = read_json(metrics_path)
    quality = read_json(quality_path) if quality_path.exists() else {}
    return {
        "tag": tag,
        "eval_tag": eval_tag,
        "metrics_path": str(metrics_path),
        "quality_path": str(quality_path) if quality_path.exists() else "",
        "valid_csv": str(csv_path),
        "raw_output": str(raw_path),
        "adapter_path": adapter_path_for(tag, run_logs),
        "accuracy": float(metrics.get("accuracy", 0.0)),
        "correct": int(metrics.get("correct", 0)),
        "total": int(metrics.get("total", 0)),
        "dirty_rate": float(quality.get("dirty_rate", 1.0)),
        "avg_response_len": float(quality.get("avg_response_len", 1e9)),
    }


def write_report(path: Path, selection: Dict[str, Any], candidates: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# OPD-v2 Answer-Only Summary",
        "",
        f"Selected tag: `{selection['selected_tag']}`",
        f"Selected adapter: `{selection['selected_adapter']}`",
        f"Reason: {selection['reason']}",
        "",
        "| tag | accuracy | dirty_rate | avg_len | adapter |",
        "|---|---:|---:|---:|---|",
    ]
    for row in sorted(candidates, key=lambda x: (-x["accuracy"], x["dirty_rate"], x["avg_response_len"])):
        lines.append(
            f"| `{row['tag']}` | {row['accuracy']:.6f} | {row['dirty_rate']:.4f} | "
            f"{row['avg_response_len']:.1f} | `{row['adapter_path']}` |"
        )
    lines.extend([
        "",
        f"Baseline threshold: {selection['baseline_min_accuracy']:.6f}",
        f"Best v2 accuracy: {selection['best_v2_accuracy']:.6f}",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def main() -> None:
    ap = argparse.ArgumentParser(description="Select the best OPD-v2 candidate by full-valid metrics.")
    ap.add_argument("--candidates", required=True, help="Comma-separated candidate tags.")
    ap.add_argument("--run_logs", default="run_logs")
    ap.add_argument("--suffix", default="_full")
    ap.add_argument("--baseline_metrics", default="run_logs/metrics_before_opd.json")
    ap.add_argument("--baseline_adapter", default="outputs/sft_answer/final_adapter")
    ap.add_argument("--baseline_min_accuracy", type=float, default=-1.0)
    ap.add_argument("--selection_json", default="run_logs/opd_v2_selection.json")
    ap.add_argument("--write_env", default="run_logs/opd_v2_selection.env")
    ap.add_argument("--report", default="report/OPD_v2_summary.md")
    ap.add_argument("--print_adapter_path", action="store_true")
    args = ap.parse_args()

    run_logs = Path(args.run_logs)
    tags = [x.strip() for x in args.candidates.split(",") if x.strip()]
    records = [candidate_record(tag, run_logs, args.suffix) for tag in tags]
    candidates = [x for x in records if x is not None]
    if not candidates:
        raise SystemExit("No candidate metrics found.")

    baseline_min = args.baseline_min_accuracy
    if baseline_min < 0 and Path(args.baseline_metrics).exists():
        baseline_min = float(read_json(args.baseline_metrics).get("accuracy", 0.0))
    if baseline_min < 0:
        baseline_min = 0.0

    best = sorted(candidates, key=lambda x: (-x["accuracy"], x["dirty_rate"], x["avg_response_len"]))[0]
    selected = best
    reason = "best_v2"
    selected_is_v2 = True
    if best["accuracy"] < baseline_min:
        selected = {
            "tag": "baseline_sft",
            "adapter_path": args.baseline_adapter,
            "accuracy": baseline_min,
            "dirty_rate": 0.0,
            "avg_response_len": 0.0,
        }
        reason = "baseline_fallback"
        selected_is_v2 = False

    selection = {
        "selected_tag": selected["tag"],
        "selected_adapter": selected["adapter_path"],
        "selected_is_v2": selected_is_v2,
        "reason": reason,
        "baseline_min_accuracy": baseline_min,
        "best_v2_tag": best["tag"],
        "best_v2_accuracy": best["accuracy"],
        "best_v2_dirty_rate": best["dirty_rate"],
        "candidates": candidates,
    }
    selection_path = Path(args.selection_json)
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(Path(args.report), selection, candidates)

    if args.write_env:
        env_path = Path(args.write_env)
        env_path.parent.mkdir(parents=True, exist_ok=True)
        env_path.write_text(
            "\n".join([
                f"BEST_TAG={shell_quote(selection['selected_tag'])}",
                f"BEST_ADAPTER={shell_quote(selection['selected_adapter'])}",
                f"SELECTED_IS_V2={'1' if selected_is_v2 else '0'}",
                f"BEST_V2_TAG={shell_quote(selection['best_v2_tag'])}",
                f"BEST_V2_ACCURACY={selection['best_v2_accuracy']}",
                f"BASELINE_MIN_ACCURACY={selection['baseline_min_accuracy']}",
            ]) + "\n",
            encoding="utf-8",
        )
    if args.print_adapter_path:
        print(selection["selected_adapter"])
    else:
        print(json.dumps(selection, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
