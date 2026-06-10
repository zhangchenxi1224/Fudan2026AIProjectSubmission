# OPD-style On-Policy Preference Distillation 实验实现说明

## 1. 为什么该方案符合本实验背景

课程任务是小学数学应用题自动解题：模型读入题目，输出最终数字答案。官方 baseline 是 Qwen2.5-0.5B + LoRA SFT；扩展方向鼓励 CoT、数据构建、RLHF+DPO、GRPO，以及其他同等工作量方案。OPD-style 方案在这里被实现为一种“面向学生模型自身错误分布的偏好蒸馏”：

1. 使用已经 SFT 或 CoT-SFT 的 0.5B 学生模型，在训练集划分 `data/train_split.json` 上采样多条回答。
2. 用训练集 gold answer 自动判断每条回答对错。
3. 构造偏好对：`chosen = 正确学生回答或 teacher 纠错回答`，`rejected = 当前学生模型实际生成的错误回答`。
4. 用 DPO 训练学生模型，使其更偏向正确推理/答案，远离自己实际会犯的错误。
5. 只用训练集构造数据，最终 `submit_opd_iter1.csv` 由 0.5B 学生模型生成，不直接调用 teacher 处理测试集。

> 这里的“OPD”是课程工程版实现：on-policy rollout + verifier/teacher preference construction + DPO update。它不是重型 PPO/GRPO 训练框架，但能体现 OPD 的关键思想：训练样本来自当前学生策略本身，而非完全离线的 teacher 固定数据。

## 2. 新增文件

```text
scripts/build_opd_rollouts.py      # 当前学生模型 on-policy 采样
scripts/build_opd_pairs.py         # 用 gold answer / teacher 纠错构造 chosen-rejected 偏好对
scripts/train_opd_dpo_lora.py      # 以 SFT adapter 为 policy 和 frozen reference 的 DPO 训练
scripts/summarize_opd_experiment.py# 生成 OPD 实验小结 Markdown
configs/opd_dpo.json               # OPD-DPO 超参数
run_opd.sh                         # 一键运行 OPD 实验
report/OPD实验小结.md              # 运行后自动生成
```

## 3. 推荐前置流程

先完成一个初始学生模型，推荐二选一：

```bash
bash run_answer_sft.sh
```

或者先做 CoT-SFT：

```bash
bash run_cot_dpo.sh
```

OPD 默认从：

```text
outputs/cot_sft/final_adapter
```

开始。如果你只有 Answer-only SFT，则运行：

```bash
START_ADAPTER=outputs/sft_answer/final_adapter PROMPT_MODE=answer bash run_opd.sh
```

## 4. 无 teacher API 的最小可运行版本

该版本完全本地运行，用训练集 gold answer 判断对错；当某道题没有正确 rollout 时使用 gold fallback。它可以跑通实验，但报告里应说明 fallback 比例。

```bash
START_ADAPTER=outputs/cot_sft/final_adapter \
PROMPT_MODE=cot \
OPD_SAMPLES=4 \
OPD_ITER=1 \
TEACHER_MODE=none \
ALLOW_GOLD_FALLBACK=1 \
bash run_opd.sh
```

快速烟测：

```bash
START_ADAPTER=outputs/cot_sft/final_adapter \
PROMPT_MODE=cot \
OPD_SAMPLES=2 \
OPD_LIMIT=100 \
OPD_ITER=1 \
TEACHER_MODE=none \
ALLOW_GOLD_FALLBACK=1 \
bash run_opd.sh
```

## 5. 使用 Codex/GPT-5.5 或其他强 teacher 的推荐版本

teacher 只处理训练集错题，用于生成 `chosen` 纠错解答。禁止用 teacher 处理 `test.json`。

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

如果希望更严格，不允许 fallback：

```bash
ALLOW_GOLD_FALLBACK=0 TEACHER_MODE=api bash run_opd.sh
```

这样只有 teacher 成功纠错或学生自己生成过正确解答的题目才会进入 DPO 数据。

## 6. 关键输出

```text
data/opd_rollouts_iter1.jsonl          # 每道训练题的学生采样回答及自动判错结果
data/opd_pairs_iter1.jsonl             # DPO 训练用 prompt/chosen/rejected
run_logs/opd_iter1_stats.json          # pass@k、pair yield、chosen/rejected 来源统计
outputs/opd_dpo_iter1/final_adapter    # OPD-DPO 后的 LoRA adapter
run_logs/valid_before_opd.csv          # OPD 前 valid 预测
run_logs/valid_opd_iter1.csv           # OPD 后 valid 预测
run_logs/errors_before_opd.csv         # OPD 前错误样本
run_logs/errors_opd_iter1.csv          # OPD 后错误样本
submit_opd_iter1.csv                   # 可提交文件
report/OPD实验小结.md                  # 可放入报告的 OPD 小结
```

## 7. 报告中建议呈现的表格

| 方案 | 训练数据 | 偏好数据来源 | Valid Acc | Online Score |
|---|---|---|---:|---:|
| Answer-only SFT | 原始 train_split | 无 | 待填 | 待填 |
| CoT-SFT | teacher CoT | 无 | 待填 | 待填 |
| DPO baseline | 静态扰动负例 | 人工/规则构造 rejected | 待填 | 待填 |
| OPD-style DPO | 当前学生 rollout | 学生真实错解 + gold/teacher 纠错 | 待填 | 待填 |

## 8. OPD 实验分析模板

可以直接放入报告：

> 我们进一步实现了 OPD-style On-Policy Preference Distillation。与静态 DPO 不同，该方案先使用当前 0.5B 学生模型在训练集上进行多次采样，获得学生自身分布下的真实错误解答；再利用训练集标准答案自动标注正确性，并在必要时调用强 teacher 生成纠错解法。随后将正确/纠错解法作为 chosen，将学生真实错误解法作为 rejected，使用 DPO 继续训练学生模型。该方案的优点是偏好数据直接覆盖学生当前容易犯错的区域，能缓解纯离线 CoT 蒸馏与学生推理分布不一致的问题。

> 实验中，我们统计 first-sample accuracy、pass@k、pair yield、teacher correction 比例和 synthetic rejected 比例。若 OPD 后 Valid Acc 提升，说明学生真实错误轨迹提供了有效偏好信号；若下降，则可能是 fallback chosen 过短、teacher 纠错质量不足、rejected 过于简单或 DPO 超参数过激导致。

## 9. 注意事项

1. `build_opd_rollouts.py` 的输入必须是 `data/train_split.json` 或训练集子集，不能是 `data/test.json`。
2. teacher API 只能用于训练数据纠错，不能用于生成测试集答案。
3. `OPD_SAMPLES` 越大，pass@k 越高，但采样耗时越长。建议先 `OPD_LIMIT=100` 烟测，再全量跑。
4. 如果 `chosen::gold_fallback` 比例过高，方案说服力会下降，建议接 teacher API 或提高 `OPD_SAMPLES`。
5. 如果 DPO 后 Valid Acc 降低，优先把 `learning_rate` 从 `1e-5` 降到 `5e-6`，把 `beta` 从 `0.05` 调到 `0.03~0.1` 网格搜索。
