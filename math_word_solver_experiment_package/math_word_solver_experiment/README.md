# 小学数学应用题自动解题实验包

本项目面向“人工智能 - LLM 实践 / 小学数学应用题自动解题”。任务输入为小学 1-6 年级数学应用题，输出最终数值答案；线上提交文件为官方模板风格的无表头 CSV，每行 `id,ret`。评测指标为准确率。

本版已按课程 PDF 与 `instruction.txt` 补齐 5 个可写入报告的实验点：

1. **Answer-only LoRA SFT**：`question -> answer` 监督微调，主 baseline。
2. **Prompt-only CoT / Few-shot CoT**：不训练，比较 direct、zero-shot CoT、few-shot CoT。
3. **Teacher CoT + CoT-SFT**：teacher 仅基于训练题和 gold answer 补步骤，再训练 0.5B 学生模型。
4. **训练数据增强 + SFT**：teacher 改写或本地 synthetic fallback 扩充训练集，再做 SFT。
5. **DPO 偏好优化**：正确 CoT 为 chosen，错误 CoT 为 rejected；支持答案扰动版和真实模型错误采样版。

额外提供一个 **CPU 规则基线**，用于无 GPU 环境验证“预测 CSV -> 本地评分 -> 错误分析 -> 汇总”闭环。规则基线不是最终推荐提交模型，但可作为报告中的“小模型/规则方法”参照。

## 目录结构

```text
configs/                  SFT / CoT / DPO 超参数
data/                     train.json、test.json、构建后的 JSONL 数据
scripts/
  answer_normalizer.py     答案抽取、清洗、等价判断
  build_fewshot_examples.py Prompt-only few-shot 示例
  build_sft_data.py        answer-only / CoT SFT 数据构建
  build_cot_with_teacher.py teacher CoT 数据构建
  augment_with_teacher.py  teacher 或本地 synthetic 数据增强
  build_dpo_data.py        扰动答案版 DPO pair
  build_dpo_from_model_errors.py 真实错误响应版 DPO pair
  train_sft_lora.py        LoRA SFT
  train_dpo_lora.py        DPO
  infer_submit.py          推理并生成无表头 submit CSV
  eval_local.py            本地验证准确率，可保存 metrics JSON
  error_analysis.py        错误类型粗分析
  rule_baseline.py         CPU 规则基线
  summarize_results.py     汇总 run_logs/metrics_*.json
run_*.sh / run_*.ps1       Bash 与 PowerShell 一键入口
report/                    实验报告草稿
```

## 环境

推荐 GPU：单卡 16GB 以上。当前机器检测到的是 CPU 版 PyTorch，无法实际完成 Qwen2.5-0.5B LoRA/DPO 训练；本项目已完成所有数据构建与 CPU 可跑 smoke，本地 LoRA 分数需在 GPU 环境运行脚本后填写。

建议环境：

```bash
conda create -n math_solver python=3.10 -y
conda activate math_solver
pip install -r requirements.txt
```

如果显存不足，可在训练命令中加 `--load_in_4bit`，并降低 batch size。

## 数据准备

```bash
bash download_data.sh
```

本机已从 `https://github.com/AI-FDU/Math_Solver` 复制：

```text
data/train.json   11999 rows
data/test.json    8000 rows
data/official_baseline_submit.csv
```

注意：官方训练集中有 1 条样本 `answer=null`，但答案附在题面问号后。`scripts/data_utils.py` 已自动恢复答案并清除题面泄漏后缀。

## 一键运行

Windows PowerShell 可直接运行 `.ps1`，Linux/Git Bash 可运行 `.sh`。

### 0. CPU 规则基线

```powershell
.\run_rule_baseline.ps1
```

已在当前 CPU 环境跑通：

```text
run_logs/valid_rule_baseline.csv
run_logs/errors_rule_baseline.csv
run_logs/metrics_rule_baseline.json
submit_rule_baseline.csv
run_logs/summary.csv
```

当前 valid 结果：`45 / 1199 = 0.0375`。该分数只用于验证评测链路。

### 1. Answer-only LoRA SFT

```powershell
.\run_answer_sft.ps1
```

关键产物：

```text
data/sft_answer_train.jsonl
outputs/sft_answer/final_adapter
run_logs/valid_sft_answer.csv
run_logs/errors_sft_answer.csv
run_logs/metrics_sft_answer.json
submit_sft_answer.csv
```

### 2. Prompt-only CoT / Few-shot CoT

```powershell
.\run_prompt_cot.ps1
```

比较三种 prompt：

```text
run_logs/valid_prompt_answer.csv
run_logs/valid_prompt_zero_cot.csv
run_logs/valid_prompt_fewshot_cot.csv
submit_prompt_fewshot_cot.csv
```

few-shot 示例由 `scripts/build_fewshot_examples.py` 生成，覆盖剩余量、装箱、倍数、比例、纯算式五类。

### 3. Teacher CoT + CoT-SFT

Teacher 默认已配置为：

```text
base_url = https://aigw.sotatts.online/v1
model    = gpt-5.4
key env  = AIGW_API_KEY
```

GPU 区运行前只需要设置密钥环境变量；zip 包不会保存明文密钥：

```powershell
.\set_teacher_env.ps1
$env:AIGW_API_KEY = "YOUR_KEY"
python scripts\teacher_healthcheck.py
.\run_cot_dpo.ps1
```

已实测该网关的 `/v1/chat/completions` 可访问，`teacher_healthcheck.py` 可解析 JSON 风格响应。该网关会拒绝 `response_format=json_object`，因此 teacher 脚本默认使用 prompt 约束 JSON 并进行宽松解析。无 key 时脚本会用 `--allow_fallback` 生成 gold-answer-only 伪步骤，只保证流程可复现；正式报告中的 CoT-SFT 结论应使用真实 teacher 步骤。

### 4. 数据增强 + SFT

```powershell
.\run_augmented_sft.ps1
```

有 teacher 环境变量时走 teacher 改写；无 teacher 时 `--allow_synthetic_fallback` 使用本地模板生成可验证新题。本机已生成：

```text
data/train_augmented.jsonl          10800 rows
data/sft_answer_aug_train.jsonl     21600 rows
```

### 5. DPO 偏好优化

扰动答案版：

```powershell
.\run_cot_dpo.ps1
```

真实模型错误版：

```powershell
.\run_cot_dpo_real_errors.ps1
```

真实错误版会先用 CoT-SFT 模型对 `train_split.json` 采样，抽取最终答案不等于 gold 的响应作为 rejected；没有采到错误时回退到扰动答案。单独构造脚本为：

```bash
python scripts/build_dpo_from_model_errors.py \
  --gold_file data/train_split.json \
  --chosen_file data/sft_cot_train.jsonl \
  --raw_file run_logs/train_cot_sft_sample_raw.jsonl \
  --output data/dpo_pairs_real_errors.jsonl \
  --fallback_perturb
```

## 本机已完成的数据构建

```text
data/sft_answer_train.jsonl       10800 rows
data/sft_answer_valid.jsonl       1199 rows
data/fewshot_cot_examples.jsonl   5 rows
data/train_augmented.jsonl        10800 rows
data/sft_answer_aug_train.jsonl   21600 rows
data/train_cot_teacher.jsonl      10800 rows, fallback CoT
data/sft_cot_train.jsonl          10800 rows
data/sft_cot_valid.jsonl          1199 rows
data/dpo_pairs.jsonl              10800 rows
```

验证命令已通过：

```text
python scripts/check_data.py --train data/train.json --test data/test.json
python scripts/smoke_test_normalizer.py
python -m compileall scripts
python scripts/build_dpo_from_model_errors.py ... --fallback_perturb
```

## 结果汇总

每次本地评测建议加 `--metrics_json run_logs/metrics_xxx.json`。随后运行：

```bash
python scripts/summarize_results.py
```

输出：

```text
run_logs/summary.csv
run_logs/summary.md
```

当前已有汇总：

```text
rule_baseline valid accuracy = 0.0375
```

## 报告建议

报告中按以下对比写：

1. Prompt-only direct vs zero-shot CoT vs few-shot CoT：分析小模型纯 prompt 推理能力。
2. Answer-only SFT vs CoT-SFT：分析步骤监督是否提升多步题。
3. 原始训练集 SFT vs 原始 + 增强训练集 SFT：分析数据构建收益。
4. CoT-SFT vs CoT-SFT + DPO：分析偏好优化是否降低最终答案错误。
5. Greedy vs SC@5：分析多数投票收益与推理成本。

严禁把 `test.json` 用于训练、增强、CoT 生成或 DPO 构造。最终线上提交前保存对应的 `submit_*.csv`、adapter 路径、推理参数、`run_logs/*raw.jsonl` 和平台分数截图。
