# -*- coding: utf-8 -*-
"""Answer extraction and normalization for Chinese elementary math word-problem outputs.

The competition platform usually performs exact string matching, so `extract_final_answer`
returns a compact submission string. `is_equiv` is only for local validation and is
slightly more tolerant to formatting differences.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Optional, Tuple, Any

_CN_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000, "亿": 100000000}


def _cn_int_to_number(s: str) -> Optional[int]:
    if not s or any(ch not in _CN_DIGITS and ch not in _CN_UNITS for ch in s):
        return None
    total = 0
    section = 0
    number = 0
    for ch in s:
        if ch in _CN_DIGITS:
            number = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if unit < 10000:
                if number == 0:
                    number = 1
                section += number * unit
                number = 0
            else:
                section = (section + number) * unit
                total += section
                section = 0
                number = 0
    return total + section + number


def chinese_to_arabic(s: str) -> Optional[str]:
    """Convert common Chinese numerals such as '八十五', '三点五', '百分之二十'."""
    s = s.strip()
    if not s:
        return None
    if s.startswith("百分之"):
        inner = chinese_to_arabic(s[3:])
        return f"{inner}%" if inner is not None else None
    if "点" in s:
        left, right = s.split("点", 1)
        left_num = _cn_int_to_number(left) if left else 0
        if left_num is None:
            return None
        digits = []
        for ch in right:
            if ch not in _CN_DIGITS:
                return None
            digits.append(str(_CN_DIGITS[ch]))
        return f"{left_num}.{''.join(digits)}"
    n = _cn_int_to_number(s)
    return str(n) if n is not None else None


def _strip_units(text: str) -> str:
    # Keep %, /, decimal point, minus sign and Chinese numerals; remove typical units/phrases.
    text = text.strip()
    text = re.sub(r"[，,。．；;：:\s]+$", "", text)
    # common result prefixes/suffixes
    text = re.sub(r"^(约|大约|答|答案|最终答案|结果|所以|因此|为|是|=|：|:)+", "", text)
    text = re.sub(r"(个|只|件|名|人|本|支|辆|箱|盒|袋|筐|框|千克|公斤|克|吨|米|厘米|分米|千米|公里|元|角|分|小时|分钟|天|岁|页|棵|朵|条|台|套|枚|块|种|倍|平方厘米|平方米|立方米|毫升|升)$", "", text)
    return text.strip()


def clean_answer_for_submit(answer: Any) -> str:
    """Clean a gold/predicted answer into a compact string suited for CSV submission."""
    if answer is None:
        return ""
    s = str(answer).strip()
    s = s.replace("\u3000", " ").replace("−", "-").replace("—", "-")
    s = s.replace("﹪", "%").replace("％", "%")
    s = re.sub(r"[,，](?=\d{3}\b)", "", s)  # thousands comma
    s = _strip_units(s)
    # mixed fraction: 1又2/3 -> 1+2/3; keep the conventional Chinese string for submission.
    m = re.fullmatch(r"(-?\d+)\s*又\s*(\d+)\s*/\s*(\d+)%?", s)
    if m:
        return f"{m.group(1)}又{m.group(2)}/{m.group(3)}"
    # Chinese numeral only.
    cn = chinese_to_arabic(s)
    if cn is not None:
        return cn
    # Extract the leading numeric/fractional part when a unit or explanation remains.
    m = re.search(r"-?\d+\s*又\s*\d+\s*/\s*\d+%?|-?\d+\s*/\s*\d+%?|-?\d+(?:\.\d+)?%?", s)
    if m:
        out = m.group(0).replace(" ", "")
        # 3.0 -> 3, but preserve non-zero decimals.
        if re.fullmatch(r"-?\d+\.0+%?", out):
            if out.endswith("%"):
                return out[:-2] + "%"
            return out.split(".")[0]
        return out
    return s


def extract_final_answer(response: Any) -> str:
    """Extract the final numeric answer from an LLM response.

    Priority: XML/JSON-like final-answer markers -> Chinese final-answer phrases -> last numeric candidate.
    """
    if response is None:
        return ""
    text = str(response).strip()
    text = text.replace("\u3000", " ").replace("％", "%").replace("﹪", "%")
    # XML-style markers.
    tag_patterns = [
        r"<answer>\s*(.*?)\s*</answer>",
        r"<final>\s*(.*?)\s*</final>",
        r"\"final_answer\"\s*[:：]\s*\"?([^\"\n,，}]+)",
        r"\"answer\"\s*[:：]\s*\"?([^\"\n,，}]+)",
    ]
    for pat in tag_patterns:
        ms = re.findall(pat, text, flags=re.IGNORECASE | re.DOTALL)
        if ms:
            cand = clean_answer_for_submit(ms[-1])
            if cand:
                return cand
    # Answer phrases. Use the segment after the last phrase to avoid intermediate values.
    phrase = r"(?:最终答案|最后答案|答案|结果|故|所以|因此|应为|为|等于|=)\s*[:：是]?\s*([^。；;\n]+)"
    ms = re.findall(phrase, text)
    if ms:
        cand = clean_answer_for_submit(ms[-1])
        if cand:
            return cand
    # Chinese percent phrase or Chinese numerals.
    cn_candidates = re.findall(r"百分之[零〇一二两三四五六七八九十百千万亿点]+|[零〇一二两三四五六七八九十百千万亿点]{1,12}", text)
    # Numeric candidates.
    num_candidates = re.findall(r"-?\d+\s*又\s*\d+\s*/\s*\d+%?|-?\d+\s*/\s*\d+%?|-?\d+(?:\.\d+)?%?", text)
    candidates = []
    for c in num_candidates:
        candidates.append(c)
    for c in cn_candidates:
        ar = chinese_to_arabic(c)
        if ar is not None:
            candidates.append(ar)
    if not candidates:
        return clean_answer_for_submit(text)
    return clean_answer_for_submit(candidates[-1])


def _to_fraction(s: Any) -> Optional[Fraction]:
    s = clean_answer_for_submit(s)
    if not s:
        return None
    percent = s.endswith("%")
    if percent:
        s = s[:-1]
    try:
        if "又" in s:
            a, rest = s.split("又", 1)
            b, c = rest.split("/", 1)
            frac = Fraction(int(a), 1) + Fraction(int(b), int(c))
        elif "/" in s:
            b, c = s.split("/", 1)
            frac = Fraction(int(b), int(c))
        else:
            dec = Decimal(s)
            if not dec.is_finite():
                return None
            frac = Fraction(dec)
        if percent:
            frac /= 100
        return frac
    except (ValueError, InvalidOperation, ZeroDivisionError):
        return None


def canonical_string(s: Any) -> str:
    s = clean_answer_for_submit(s)
    frac = _to_fraction(s)
    if frac is None:
        return s
    if frac.denominator == 1:
        return str(frac.numerator)
    # Decimal strings often appear in model outputs; normalize 1/2 and 0.5 to same local-eval key.
    return f"{frac.numerator}/{frac.denominator}"


def is_equiv(pred: Any, gold: Any) -> bool:
    pred_clean = clean_answer_for_submit(pred)
    gold_clean = clean_answer_for_submit(gold)
    if pred_clean == gold_clean:
        return True
    pf, gf = _to_fraction(pred_clean), _to_fraction(gold_clean)
    if pf is not None and gf is not None:
        return pf == gf
    return canonical_string(pred_clean) == canonical_string(gold_clean)


if __name__ == "__main__":
    tests = [
        "最终答案：85 千克", "因此答案是 1又2/3", "<answer>3.0</answer>",
        "答案为百分之二十", "计算得 4*55-135=85，所以还剩85千克。"
    ]
    for t in tests:
        print(t, "=>", extract_final_answer(t), canonical_string(extract_final_answer(t)))
