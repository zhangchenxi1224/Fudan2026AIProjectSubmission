# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json, os, re, time
import random
from pathlib import Path
from typing import Dict, Any, Optional
import requests
from tqdm import tqdm

from data_utils import load_json_auto, get_id, get_question, get_instruction, get_answer
from answer_normalizer import clean_answer_for_submit, is_equiv, extract_final_answer

SYSTEM_PROMPT = """你是数据增强专家。请基于一个小学数学应用题生成一个同类型的新题。
硬性要求：
1. 只能改写训练题，不允许接触测试集。
2. 新题语义与原题同类型，但数字、对象名可变化。
3. 新题必须可由小学数学计算得到唯一数字答案。
4. 返回严格 JSON：new_question, solution, final_answer。不要 Markdown。"""

DEFAULT_TEACHER_BASE_URL = "https://aigw.sotatts.online/v1"
DEFAULT_TEACHER_MODEL = "gpt-5.4"


def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def call_api(base_url: str, api_key: str, model: str, messages, temperature: float, timeout: int, response_format_json: bool = False) -> str:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    payload = {"model": model, "messages": messages, "temperature": temperature}
    if response_format_json:
        payload["response_format"] = {"type": "json_object"}
    r = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def fmt_number(x) -> str:
    if isinstance(x, float):
        s = f"{x:.6f}".rstrip("0").rstrip(".")
        return s or "0"
    return str(x)


def make_synthetic_row(row: Dict[str, Any], source_index: int, aug_index: int, rng: random.Random) -> Dict[str, Any]:
    """Local deterministic fallback when no teacher API is available.

    The rows are fully synthetic but anchored to a train source_id so they remain
    train-only augmentation and never inspect test data.
    """
    rid = get_id(row, source_index)
    kind = (source_index + aug_index) % 6
    if kind == 0:
        boxes = rng.randint(3, 9)
        per_box = rng.randint(24, 96)
        total = boxes * per_box
        sold = rng.randint(10, total - 1)
        ans = total - sold
        q = f"仓库有{boxes}箱练习本，每箱{per_box}本，已经发给同学{sold}本，还剩多少本练习本？"
        sol = f"先算总数：{boxes}×{per_box}={total}。再减去已经发出的{sold}本，{total}-{sold}={ans}。"
    elif kind == 1:
        per_box = rng.randint(2, 8)
        boxes_per_case = rng.randint(3, 9)
        cases = rng.randint(8, 60)
        total = per_box * boxes_per_case * cases
        ans = cases
        q = f"工厂生产了{total}个零件，每{per_box}个装一盒，每{boxes_per_case}盒装一箱，一共可以装多少箱？"
        sol = f"每箱有{per_box}×{boxes_per_case}={per_box * boxes_per_case}个零件，{total}÷{per_box * boxes_per_case}={ans}。"
    elif kind == 2:
        multiple = rng.randint(2, 6)
        base = rng.randint(35, 160)
        ans = base * multiple
        q = f"学校买来{base}盒彩笔，买来的铅笔盒数是彩笔的{multiple}倍，买来铅笔多少盒？"
        sol = f"铅笔盒数是彩笔的{multiple}倍，所以{base}×{multiple}={ans}。"
    elif kind == 3:
        count = rng.randint(3, 8)
        avg = rng.randint(45, 95)
        new_score = rng.randint(50, 100)
        total = count * avg + new_score
        ans = fmt_number(total / (count + 1))
        q = f"小明前{count}次数学测验平均{avg}分，第{count + 1}次得了{new_score}分，现在平均多少分？"
        sol = f"前{count}次总分是{count}×{avg}={count * avg}，加上第{count + 1}次得分共{total}分，平均是{total}÷{count + 1}={ans}。"
    elif kind == 4:
        count = rng.randint(4, 24)
        price = rng.randint(3, 18)
        paid = count * price + rng.randint(5, 80)
        ans = paid - count * price
        q = f"老师买了{count}本笔记本，每本{price}元，付给售货员{paid}元，应找回多少元？"
        sol = f"先算应付的钱：{count}×{price}={count * price}元。再算找回：{paid}-{count * price}={ans}元。"
    else:
        speed = rng.randint(35, 95)
        hours = rng.randint(2, 8)
        ans = speed * hours
        q = f"一辆汽车平均每小时行驶{speed}千米，照这样行驶{hours}小时，一共行驶多少千米？"
        sol = f"路程=速度×时间，所以{speed}×{hours}={ans}。"
    return {
        "id": f"aug_{rid}_{aug_index}",
        "source_id": rid,
        "aug_index": aug_index,
        "instruction": get_instruction(row),
        "question": q,
        "answer": fmt_number(ans),
        "solution": f"{sol}\n<answer>{fmt_number(ans)}</answer>",
        "augmentation_method": "local_synthetic_template",
    }


def main():
    ap = argparse.ArgumentParser(description="Teacher-based numeric/semantic data augmentation for train data only.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base_url", default=os.getenv("TEACHER_BASE_URL") or os.getenv("AIGW_BASE_URL") or DEFAULT_TEACHER_BASE_URL)
    ap.add_argument("--api_key_env", default=os.getenv("TEACHER_API_KEY_ENV", "AIGW_API_KEY"))
    ap.add_argument("--model", default=os.getenv("TEACHER_MODEL") or os.getenv("AIGW_MODEL") or DEFAULT_TEACHER_MODEL)
    ap.add_argument("--n_per_problem", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--allow_synthetic_fallback", action="store_true", help="Use local synthetic templates when teacher API is unavailable or a call fails.")
    ap.add_argument("--response_format_json", action="store_true", help="Send OpenAI response_format=json_object. Disabled by default because some gateways reject it.")
    args = ap.parse_args()

    api_key = os.getenv(args.api_key_env, "") or os.getenv("TEACHER_API_KEY", "") or os.getenv("AIGW_API_KEY", "")
    teacher_available = bool(args.base_url and api_key and args.model)
    if not teacher_available and not args.allow_synthetic_fallback:
        raise SystemExit("Need --base_url, --model and TEACHER_API_KEY, or add --allow_synthetic_fallback.")
    rng = random.Random(args.seed)

    rows = load_json_auto(args.input)
    if args.limit:
        rows = rows[: args.limit]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done.add(str(obj.get("source_id")) + "#" + str(obj.get("aug_index")))

    with out.open("a", encoding="utf-8") as f:
        for i, row in enumerate(tqdm(rows, desc="augment")):
            rid = get_id(row, i)
            q = get_question(row)
            a = clean_answer_for_submit(get_answer(row))
            for j in range(args.n_per_problem):
                key = f"{rid}#{j}"
                if key in done:
                    continue
                if not teacher_available:
                    new_row = make_synthetic_row(row, i, j, rng)
                    f.write(json.dumps(new_row, ensure_ascii=False) + "\n")
                    f.flush()
                    continue
                user = (
                    f"原题：{q}\n原题答案：{a}\n"
                    "请生成一个同类型新题。final_answer 只写数字/分数/百分数，不写单位。"
                )
                messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
                ok = False
                err = ""
                for attempt in range(3):
                    try:
                        text = call_api(args.base_url, api_key, args.model, messages, args.temperature, args.timeout, args.response_format_json)
                        obj = parse_json_object(text)
                        if obj:
                            nq = str(obj.get("new_question", "")).strip()
                            sol = str(obj.get("solution", "")).strip()
                            ans = clean_answer_for_submit(obj.get("final_answer", ""))
                            # Basic sanity: non-empty, not exactly same question, final answer appears in solution or can be extracted.
                            ext = extract_final_answer(sol)
                            ok = bool(nq and sol and ans and nq != q and (not ext or is_equiv(ext, ans)))
                            if ok:
                                new_row = {
                                    "id": f"aug_{rid}_{j}",
                                    "source_id": rid,
                                    "aug_index": j,
                                    "instruction": get_instruction(row),
                                    "question": nq,
                                    "answer": ans,
                                    "solution": f"{sol}\n<answer>{ans}</answer>",
                                    "augmentation_method": "teacher_rewrite",
                                }
                                f.write(json.dumps(new_row, ensure_ascii=False) + "\n")
                                f.flush()
                                break
                            err = f"bad generated object: {obj}"
                    except Exception as e:
                        err = repr(e)
                    time.sleep(1.0 + attempt)
                if not ok:
                    if args.allow_synthetic_fallback:
                        new_row = make_synthetic_row(row, i, j, rng)
                        f.write(json.dumps(new_row, ensure_ascii=False) + "\n")
                        f.flush()
                    else:
                        print(f"SKIP source_id={rid}, aug={j}: {err}")
                if args.sleep:
                    time.sleep(args.sleep)
    print(f"Augmented data saved to {out}")

if __name__ == "__main__":
    main()
