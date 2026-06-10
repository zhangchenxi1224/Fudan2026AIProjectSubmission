# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import re

import requests


def parse_json_object(text: str):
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


def main():
    ap = argparse.ArgumentParser(description="Check teacher API connectivity and JSON-like response quality.")
    ap.add_argument("--base_url", default=os.getenv("TEACHER_BASE_URL") or os.getenv("AIGW_BASE_URL") or "https://aigw.sotatts.online/v1")
    ap.add_argument("--model", default=os.getenv("TEACHER_MODEL") or os.getenv("AIGW_MODEL") or "gpt-5.4")
    ap.add_argument("--api_key_env", default=os.getenv("TEACHER_API_KEY_ENV", "AIGW_API_KEY"))
    ap.add_argument("--timeout", type=int, default=60)
    args = ap.parse_args()

    api_key = os.getenv(args.api_key_env, "") or os.getenv("TEACHER_API_KEY", "") or os.getenv("AIGW_API_KEY", "")
    if not api_key:
        raise SystemExit(f"Missing API key. Set {args.api_key_env}=... or TEACHER_API_KEY=...")
    url = args.base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "返回严格 JSON，不要 Markdown。"},
            {"role": "user", "content": "请返回 {\"solution\":\"1+1=2\",\"final_answer\":\"2\"}。"},
        ],
        "temperature": 0.0,
    }
    r = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=args.timeout,
    )
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    obj = parse_json_object(text)
    print(json.dumps({
        "ok": True,
        "base_url": args.base_url,
        "model": args.model,
        "json_parse_ok": bool(obj),
        "preview": text[:200],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
