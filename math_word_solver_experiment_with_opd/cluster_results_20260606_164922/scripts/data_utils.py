# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

DEFAULT_SYSTEM = (
    "你是一个严谨的小学数学应用题自动解题器。"
    "请根据题意计算最终结果。除非特别要求解释，否则最终只输出答案数字，不输出单位。"
)


def load_json_auto(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list in {path}")
        return data
    rows = []
    for line_no, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSONL at {path}:{line_no}: {e}") from e
    return rows


def dump_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def dump_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def get_id(row: Dict[str, Any], fallback: int) -> str:
    for key in ("id", "ID", "qid", "idx"):
        if key in row and row[key] is not None:
            return str(row[key])
    return str(fallback)


def get_question(row: Dict[str, Any]) -> str:
    for key in ("question", "problem", "query", "text", "Q"):
        if key in row and row[key] is not None:
            q = str(row[key]).strip()
            # One official train row has the gold answer appended after the
            # question mark while its answer field is null. Remove that leaked
            # suffix when reading the question, and let get_answer recover it.
            if row.get("answer") is None:
                m = re.match(r"^(.*?[？?])\s*[-+]?\d", q)
                if m:
                    return m.group(1).strip()
            return q
    raise KeyError(f"Cannot find question field in keys={list(row.keys())}")


def get_answer(row: Dict[str, Any]) -> str:
    for key in ("answer", "ret", "label", "target", "A"):
        if key in row and row[key] is not None:
            return str(row[key]).strip()
    q = str(row.get("question") or row.get("problem") or row.get("query") or row.get("text") or "")
    m = re.search(r"[？?]\s*(-?\d+(?:\.\d+)?(?:/\d+)?%?)", q)
    if m:
        return m.group(1)
    raise KeyError(f"Cannot find answer field in keys={list(row.keys())}")


def get_instruction(row: Dict[str, Any]) -> str:
    for key in ("instruction", "system", "prompt"):
        if key in row and row[key] is not None and str(row[key]).strip():
            return str(row[key]).strip()
    return DEFAULT_SYSTEM


def make_messages(instruction: str, question: str):
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": question},
    ]
