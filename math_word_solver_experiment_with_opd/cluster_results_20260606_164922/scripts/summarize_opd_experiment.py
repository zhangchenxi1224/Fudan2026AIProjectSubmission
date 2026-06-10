# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict


def read_json(path: str) -> Dict[str, Any]:
    if not path or not Path(path).exists():
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def count_rows(path: str) -> int:
    if not path or not Path(path).exists():
        return 0
    with Path(path).open("r", encoding="utf-8-sig") as f:
        rows = [line for line in f if line.strip()]
    if rows and rows[0].lower().replace(" ", "").startswith("id,ret"):
        return max(0, len(rows) - 1)
    return len(rows)


def fmt_float(x: Any) -> str:
    try:
        return f"{float(x):.4f}"
    except Exception:
        return "N/A"


def main():
    ap = argparse.ArgumentParser(description="Create a compact Markdown summary for OPD-style experiments.")
    ap.add_argument("--stats", default="run_logs/opd_iter1_stats.json")
    ap.add_argument("--before_metrics", default="run_logs/metrics_before_opd.json")
    ap.add_argument("--after_metrics", default="run_logs/metrics_opd_iter1.json")
    ap.add_argument("--before_valid_csv", default="run_logs/valid_before_opd.csv")
    ap.add_argument("--after_valid_csv", default="run_logs/valid_opd_iter1.csv")
    ap.add_argument("--output", default="report/OPD_summary.md")
    args = ap.parse_args()

    stats = read_json(args.stats)
    before = read_json(args.before_metrics)
    after = read_json(args.after_metrics)
    counters = stats.get("counters", {})
    sources = stats.get("source_counters", {})

    lines = []
    lines.append("# OPD-style On-Policy Preference Distillation 实验小结\n\n")
    lines.append("## 方法定义\n\n")
    lines.append(
        "本实验将 OPD 落地为：当前 0.5B 学生模型先在训练划分上进行 on-policy 多样本采样，"
        "再用训练集 gold answer 或 teacher correction 构造 chosen/rejected 偏好对，"
        "最后用 DPO 继续优化学生模型。teacher 如被启用，仅用于训练集纠错，不参与 test.json 推理。\n\n"
    )

    lines.append("## Rollout 与偏好数据统计\n\n")
    lines.append(f"- rollout 题目数：{counters.get('total_rollout_items', 0)}\n")
    lines.append(f"- rollout 总样本数：{counters.get('total_samples', 0)}\n")
    lines.append(f"- first-sample accuracy：{fmt_float(stats.get('first_sample_accuracy', 0))}\n")
    lines.append(f"- pass@k：{fmt_float(stats.get('pass_at_k', 0))}\n")
    lines.append(f"- 构造偏好对数量：{counters.get('pairs', 0)}\n")
    lines.append(f"- pair yield：{fmt_float(stats.get('pair_yield', 0))}\n")
    lines.append(f"- 跳过样本数：{counters.get('skipped', 0)}\n\n")

    lines.append("## Chosen / Rejected 来源\n\n")
    if sources:
        for key, val in sorted(sources.items()):
            lines.append(f"- {key}: {val}\n")
    else:
        lines.append("- 暂无来源统计，请先运行 run_opd 流程。\n")
    lines.append("\n")

    lines.append("## 验证集对比\n\n")
    lines.append("| 模型 | Valid rows | Correct | Accuracy |\n")
    lines.append("|---|---:|---:|---:|\n")
    lines.append(
        f"| OPD 前学生模型 | {before.get('total', count_rows(args.before_valid_csv))} | "
        f"{before.get('correct', 'N/A')} | {fmt_float(before.get('accuracy', 'nan'))} |\n"
    )
    lines.append(
        f"| OPD-DPO 后学生模型 | {after.get('total', count_rows(args.after_valid_csv))} | "
        f"{after.get('correct', 'N/A')} | {fmt_float(after.get('accuracy', 'nan'))} |\n\n"
    )

    before_acc = before.get("accuracy")
    after_acc = after.get("accuracy")
    if before_acc is not None and after_acc is not None:
        try:
            delta = float(after_acc) - float(before_acc)
            lines.append(f"Accuracy delta: {delta:+.4f}\n\n")
        except Exception:
            pass

    lines.append("## 报告分析建议\n\n")
    lines.append("1. 若 OPD 后准确率提升，说明学生自身错误轨迹提供了比静态扰动负例更贴近当前策略的偏好信号。\n")
    lines.append("2. 若 OPD 后准确率下降，优先检查 gold_fallback 比例、teacher correction 成功率、DPO beta 和 learning rate。\n")
    lines.append("3. 正式报告建议展示 3 到 5 个 OPD 前错误、OPD 后修正的样例，并记录 pair yield 与 rejected 来源比例。\n")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
