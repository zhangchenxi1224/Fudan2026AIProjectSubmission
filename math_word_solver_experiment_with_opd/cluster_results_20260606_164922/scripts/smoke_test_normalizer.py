# -*- coding: utf-8 -*-
from answer_normalizer import extract_final_answer, canonical_string, is_equiv

def main():
    examples = {
        "最终答案：85 千克": "85",
        "因此答案是 1又2/3": "1又2/3",
        "<answer>3.0</answer>": "3",
        "答案为百分之二十": "20%",
        "计算得 4*55-135=85，所以还剩85千克。": "85",
    }
    for text, expected in examples.items():
        got = extract_final_answer(text)
        print(text, "=>", got, "OK" if got == expected else f"EXPECTED {expected}")
    assert is_equiv("0.5", "1/2")
    assert canonical_string("3.0") == "3"

if __name__ == "__main__":
    main()
