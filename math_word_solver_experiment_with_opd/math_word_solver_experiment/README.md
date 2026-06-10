# 小学数学应用题自动解题实验包

本实验包面向“人工智能 – LLM实践 / 小学数学应用题自动解题”。目标是：给定小学数学应用题，训练不超过 0.5B 参数的推理模型，输出最终数值答案，并生成可提交的 `submit.csv`。

## 方案概览

本包实现 3 个可计入工作量的实验点：

1. **LoRA SFT 基线**：使用 `Qwen/Qwen2.5-0.5B-Instruct` 作为学生模型，对 `question -> answer` 做有监督微调。
2. **CoT 数据构建 + CoT-SFT**：用更强 teacher 模型基于训练集和 gold answer 补充解题步骤；训练时让 0.5B 模型学习步骤与 `<answer>...</answer>` 格式；推理时只抽取标签内答案。
3. **DPO 偏好优化**：将正确 CoT/答案作为 chosen，将扰动后的错误答案作为 rejected，使用 DPO 强化模型对正确最终答案的偏好。

额外工程增强：答案抽取与归一化、验证集划分、本地准确率评估、错误类型分析、自一致性多数投票。

## 目录结构

```text
math_word_solver_experiment/
├── configs/                  # SFT / CoT / DPO 超参数
├── data/                     # 放置 train.json、test.json；不随包分发
├── scripts/
│   ├── answer_normalizer.py  # 答案抽取、格式清洗、本地等价判断
│   ├── check_data.py         # 数据完整性检查
│   ├── split_train_valid.py  # 从训练集切本地验证集
│   ├── build_sft_data.py     # 构建 answer-only 或 CoT SFT 数据
│   ├── build_cot_with_teacher.py # teacher 生成 CoT
│   ├── augment_with_teacher.py   # teacher 数据增强，可选
│   ├── build_dpo_data.py     # 构造 chosen/rejected 偏好对
│   ├── train_sft_lora.py     # LoRA SFT 训练
│   ├── train_dpo_lora.py     # DPO 训练
│   ├── infer_submit.py       # 推理生成 submit.csv
│   ├── eval_local.py         # 本地验证准确率
│   └── error_analysis.py     # 错误类别统计
├── run_answer_sft.sh         # 一键跑 answer-only SFT
├── run_cot_dpo.sh            # 一键跑 CoT-SFT + DPO + self-consistency
├── download_data.sh          # 从课程 GitHub 仓库复制数据
└── report/                   # 实验报告草稿
```

## 环境建议

推荐 GPU：单卡 16GB 以上。若显存不足，可启用 `--load_in_4bit`，并减小 `per_device_train_batch_size`。

```bash
conda create -n math_solver python=3.10 -y
conda activate math_solver
pip install -r requirements.txt
```

## 数据准备

```bash
./download_data.sh
```

如果当前环境不能访问 GitHub，请手动下载课程仓库中的 `train.json`、`test.json`、`submit.csv`，放入 `data/` 目录。

重要规则：**任何训练、增强、CoT 生成、DPO 构造都只能使用 `train.json` 或其切分结果，不允许读取 `test.json` 的答案字段或把测试题加入训练。**

## 方案一：Answer-only LoRA SFT

```bash
bash run_answer_sft.sh
```

关键步骤等价于：

```bash
python scripts/split_train_valid.py --input data/train.json --valid_ratio 0.1 --seed 2026
python scripts/build_sft_data.py --input data/train_split.json --output data/sft_answer_train.jsonl --mode answer
accelerate launch scripts/train_sft_lora.py \
  --config configs/sft_answer.json \
  --train_file data/sft_answer_train.jsonl \
  --valid_file data/sft_answer_valid.jsonl \
  --output_dir outputs/sft_answer \
  --gradient_checkpointing
python scripts/infer_submit.py \
  --test_file data/test.json \
  --output_csv submit_sft_answer.csv \
  --adapter_path outputs/sft_answer/final_adapter \
  --prompt_mode answer
```

生成的 `submit_sft_answer.csv` 可提交到比赛平台。

## 方案二 + 三：CoT-SFT + DPO

真实 CoT 数据建议使用一个更强 teacher 模型生成。脚本支持 OpenAI-compatible API：

```bash
export TEACHER_BASE_URL="https://YOUR-ENDPOINT/v1"
export TEACHER_API_KEY="YOUR_KEY"
export TEACHER_MODEL="YOUR_TEACHER_MODEL"
bash run_cot_dpo.sh
```

`run_cot_dpo.sh` 中默认带 `--allow_fallback`，因此没有 teacher 时仍能跑通流程，但 fallback 只是“gold-answer-only”伪步骤，不能代表真正 CoT 提升。正式实验应使用 teacher 输出的可验证步骤。

最终会生成：

```text
submit_cot_dpo_sc5.csv
run_logs/valid_cot_dpo_sc5.csv
run_logs/errors_cot_dpo_sc5.csv
```

## 本地评估与错误分析

```bash
python scripts/eval_local.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_sft_answer.csv \
  --error_csv run_logs/errors_sft_answer.csv

python scripts/error_analysis.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_sft_answer.csv
```

本地验证集只用于比较方案，不等同于线上成绩。最终分数以比赛平台对 `test.json` 的评分为准。

## 报告填写建议

报告草稿在 `report/实验报告_小学数学应用题自动解题.md` 和 `.docx`。请在本地训练完成后，把以下内容替换为真实结果：

- 线上最好分数与排名截图；
- `submit.csv` 文件名；
- 各方案的本地验证准确率；
- 错误分析表中的真实错误率；
- 最终采用的超参数、checkpoint 路径和训练耗时。

## 常见问题

**1. 生成的答案带单位怎么办？**

`infer_submit.py` 会调用 `answer_normalizer.py` 抽取最终数值，并去掉常见中文单位。仍建议在 prompt 中要求“只输出数字，不输出单位”。

**2. DPO 的 rejected 是否必须来自模型真实错误？**

更严谨的做法是先用 SFT 模型采样多条响应，把验证失败或最终答案不等于 gold 的响应作为 rejected。本包提供的是可复现的答案扰动版 rejected，可作为起步实现；有算力时建议替换为真实模型错误。

**3. 可以使用更大 teacher 吗？**

可以用于训练数据重构和增强；最终用于生成 `submit.csv` 的推理模型必须不超过课程要求的 0.5B。

---

## OPD-style On-Policy Preference Distillation 扩展方案

本工程新增了一个可作为独立方案点的 OPD-style 实验：先让当前 0.5B 学生模型在训练集上进行 on-policy rollout，再用 gold answer / teacher 纠错构造 chosen-rejected 偏好对，最后用 DPO 更新学生模型。

快速运行：

```bash
# 先得到一个起点 adapter，例如 outputs/cot_sft/final_adapter 或 outputs/sft_answer/final_adapter
START_ADAPTER=outputs/cot_sft/final_adapter \
PROMPT_MODE=cot \
OPD_SAMPLES=4 \
OPD_ITER=1 \
TEACHER_MODE=none \
ALLOW_GOLD_FALLBACK=1 \
bash run_opd.sh
```

接 teacher API 的版本：

```bash
export TEACHER_BASE_URL="https://YOUR-ENDPOINT/v1"
export TEACHER_API_KEY="YOUR_KEY"
export TEACHER_MODEL="YOUR_TEACHER_MODEL"

START_ADAPTER=outputs/cot_sft/final_adapter \
PROMPT_MODE=cot \
OPD_SAMPLES=4 \
OPD_ITER=1 \
TEACHER_MODE=api \
ALLOW_GOLD_FALLBACK=1 \
bash run_opd.sh
```

详细说明见 `docs/OPD算法实现说明.md`。
