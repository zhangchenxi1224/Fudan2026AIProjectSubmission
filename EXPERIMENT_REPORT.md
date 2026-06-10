# 小学数学应用题自动解题实验报告

整理日期：2026-06-10

## 摘要

本实验围绕“小学数学应用题自动解题”任务展开：模型输入一段中文数学应用题，输出官方提交格式中的最终数值答案。实验从规则 baseline、Prompt-only、Answer-only SFT、数据增强 SFT、Teacher CoT-SFT、DPO、OPD 与 OPD-v2 等路线逐步迭代，最终线上最好结果来自 `Teacher CoT-SFT full + self-consistency`。

最终官方最佳提交为：

```text
submissions/official/submit_cot_sft_real_teacher_full_sc5.csv
official score = 0.28687500000
```

总体结论如下：

1. Teacher CoT-SFT 是本实验中最有效的主路线。高质量 teacher 推理步骤显著优于只学习最终答案的 Answer-only SFT。
2. Prompt few-shot CoT 是较强的无训练基线，线上约 `0.21`，但仍弱于 teacher 监督微调。
3. Answer-only SFT 在线上约 `0.14`，说明只让小模型直接拟合短答案，泛化能力有限。
4. DPO 与 OPD 没有带来最终提升。主要问题不是算法思想无效，而是偏好对质量、输出格式漂移、短答案抽取污染和小模型容量共同限制了收益。
5. 本地 valid 分数与官方 test 分数存在明显差距，因此报告中将官方线上分数作为最终结论，将本地 valid 分数作为消融分析依据。

## 1. 任务定义与数据集

### 1.1 任务目标

输入：一条中文小学数学应用题。

输出：最终答案字符串，例如整数、小数、分数或百分数。官方提交文件要求为无表头 CSV，每行：

```text
id,ret
```

本任务的核心难点在于：

- 题型覆盖广，包括四则运算、平均数、倍数、比例、包装问题、剩余问题等。
- 官方只评最终答案，不能直接奖励推理过程。
- 模型生成文本中常出现单位、解释、多个中间数字，需要可靠答案抽取。
- 本地验证集与官方隐藏测试集存在分布差异，不能只依赖本地 valid 绝对分。

### 1.2 数据规模

通过 `scripts/check_data.py` 检查得到：

| 项目                   |  数值 |
| ---------------------- | ----: |
| 训练集大小             | 11999 |
| 测试集大小             |  8000 |
| 测试集重复 id          |     0 |
| 问题长度最小值         |     9 |
| 问题长度最大值         |   218 |
| 问题平均长度           |  44.8 |
| 训练集中不可恢复答案数 |     0 |

本地实验统一使用 `scripts/split_train_valid.py` 按 `valid_ratio=0.1` 和 `seed=2026` 切分：

| 切分        |  数量 |
| ----------- | ----: |
| train_split | 10800 |
| valid       |  1199 |

## 2. 工程结构与复现入口

本仓库分为基础实验工程和 OPD 扩展工程：

```text
math_word_solver_experiment_package/math_word_solver_experiment
math_word_solver_experiment_with_opd/math_word_solver_experiment
```

基础实验工程实现：

- 数据检查与切分
- 答案归一化与本地评分
- Prompt-only direct / zero-shot CoT / few-shot CoT
- Answer-only LoRA SFT
- 数据增强 SFT
- Teacher CoT-SFT
- CoT-DPO

OPD 扩展工程实现：

- on-policy rollout
- OPD preference pair 构造
- OPD-DPO
- OPD-v2 answer-only DPO
- repair SFT
- 多候选网格搜索与 baseline fallback

核心复现脚本包括：

| 方法            | 入口脚本                         |
| --------------- | -------------------------------- |
| 规则 baseline   | `run_rule_baseline.sh`           |
| Answer-only SFT | `run_answer_sft.sh`              |
| Prompt-only CoT | `run_prompt_cot.sh`              |
| 数据增强 SFT    | `run_augmented_sft.sh`           |
| CoT-DPO         | `run_cot_dpo.sh`                 |
| 真实错误 DPO    | `run_cot_dpo_real_errors.sh`     |
| OPD 初版        | `run_opd.sh`                     |
| OPD-v2          | `run_opd_v2_answer_only_grid.sh` |

## 3. 评测与答案抽取设计

### 3.1 答案归一化

答案处理主要由 `scripts/answer_normalizer.py` 完成。该模块提供：

- `clean_answer_for_submit`：清理单位、空格、中文百分号、千分位逗号等。
- `extract_final_answer`：从模型输出中抽取最终答案。
- `is_equiv`：用于本地验证的宽松等价判断。
- `canonical_string`：将小数、分数、百分数尽量规范到可比较形式。

支持的典型答案形式包括：

- 整数：`315`
- 小数：`7.5`
- 分数：`4/5`
- 带分数：`1又2/3`
- 百分数：`20%`
- 常见中文数字：`百分之二十`、`三点五`

### 3.2 本地 valid 与官方 test

本地评分由 `scripts/eval_local.py` 完成。它读取预测 CSV 和 `valid.json`，使用 `is_equiv` 判断预测答案与 gold answer 是否等价，并输出：

- `metrics_*.json`
- `errors_*.csv`
- `valid_*.csv`

需要注意的是，本地 valid 分数并不等同于官方 test 分数。本实验中，Teacher CoT-SFT 在本地 valid 上最高可达到 `0.6656`，但官方线上最高为 `0.28687500000`。这说明本地 valid 更适合方法选择和消融分析，最终结论仍应以官方线上分数为准。

## 4. 方法实现与迭代

### 4.1 规则 baseline

实现文件：

```text
scripts/rule_baseline.py
```

该方法完全不使用大模型，而是基于正则表达式抽取题目中的数字，再用若干人工规则尝试求解：

- 比例题：形如“男生人数的 2/3 等于女生人数的 4/5”
- 显式四则运算：和、差、积、商
- 包装问题：每几个装一盒、每几盒装一箱
- 剩余问题：还剩、余下、找回
- 倍数问题：A 是 B 的几倍
- 平均数问题
- 速度、时间、路程问题

优势：

- 不需要 GPU，速度快。
- 可以作为 CSV 格式和评测链路 smoke test。
- 对少数模板题有可解释性。

劣势：

- 规则覆盖面有限。
- 复杂语言表达和隐含关系难以覆盖。
- 本地 valid 只有 `45/1199 = 0.0375`。

结果：

| 方法          | 本地 valid |
| ------------- | ---------: |
| Rule baseline |     0.0375 |

该方法主要用于工程链路验证，而不是最终竞争方案。

### 4.2 Prompt-only direct / zero-shot CoT / few-shot CoT

实现文件：

```text
run_prompt_cot.sh
scripts/build_fewshot_examples.py
scripts/infer_submit.py
```

该方案不训练模型，直接使用 `Qwen2.5-0.5B-Instruct` 推理。实验比较三种 prompt：

| Prompt 类型   | 实现                                                    |
| ------------- | ------------------------------------------------------- |
| Direct answer | 要求最终只输出答案数字                                  |
| Zero-shot CoT | 要求先简要推理，再将最终答案写入 `<answer>...</answer>` |
| Few-shot CoT  | 提供 5 个带解题步骤和 `<answer>` 的示例                 |

few-shot 示例覆盖了：

- 剩余问题
- 包装问题
- 倍数问题
- 比例问题
- 显式四则运算

本地 valid 结果：

| 方法                 | 正确数 | 总数 | Accuracy |
| -------------------- | -----: | ---: | -------: |
| Prompt direct answer |    146 | 1199 |   0.1218 |
| Prompt zero-shot CoT |    145 | 1199 |   0.1209 |
| Prompt few-shot CoT  |    555 | 1199 |   0.4629 |

官方线上结果：

| 提交文件                                           |      官方得分 |
| -------------------------------------------------- | ------------: |
| `submit_prompt_fewshot_cot.csv`                    | 0.20937500000 |
| `submit_prompt_fewshot_cot_hybrid_sftfallback.csv` | 0.21062500000 |

分析：

- zero-shot CoT 没有提升，说明 0.5B 小模型仅靠一句“逐步思考”难以稳定解题。
- few-shot CoT 提升明显，说明示例可以强约束输出格式和题型模式。
- 线上 few-shot CoT 约 `0.21`，成为无训练方案中最强基线。
- hybrid fallback 只比纯 few-shot 高 `0.00125`，说明 fallback 策略收益较小。

### 4.3 Answer-only LoRA SFT

实现文件：

```text
run_answer_sft.sh
scripts/build_sft_data.py
scripts/train_sft_lora.py
scripts/infer_submit.py
```

核心思路：将任务直接建模为 `question -> final answer` 的监督学习任务。`build_sft_data.py --mode answer` 将每条训练样本转成：

```json
{
  "instruction": "...",
  "question": "...",
  "answer": "315",
  "response": "315"
}
```

训练配置来自 `configs/sft_answer.json`：

| 参数              |                         值 |
| ----------------- | -------------------------: |
| base model        | Qwen/Qwen2.5-0.5B-Instruct |
| max_length        |                        512 |
| epoch             |                          5 |
| learning_rate     |                       1e-4 |
| batch size        |                          4 |
| grad accumulation |                          4 |
| LoRA r            |                          8 |
| LoRA alpha        |                         32 |
| LoRA dropout      |                       0.05 |

推理时使用 answer prompt：

```text
最终只输出一个答案数字；不要输出单位、不要输出解释、不要输出多余文字。
```

本地 valid 结果：

| 方法            | 正确数 | 总数 | Accuracy |
| --------------- | -----: | ---: | -------: |
| Answer-only SFT |    391 | 1199 |   0.3261 |

官方线上结果：

| 提交文件                           |      官方得分 |
| ---------------------------------- | ------------: |
| `submit_sft_answer_utf8_fixed.csv` | 0.14337500000 |

优势：

- 实现简单、训练目标直接。
- 输出短，较容易生成官方 CSV。
- 可作为后续 OPD 的 student baseline。

劣势：

- 只学习最终答案，缺少中间推理监督。
- 对多步应用题泛化不足。
- 在线上 test 上明显弱于 few-shot CoT 与 Teacher CoT-SFT。

### 4.4 数据增强 Answer SFT

实现文件：

```text
run_augmented_sft.sh
scripts/augment_with_teacher.py
scripts/merge_jsonl.py
```

目标是缓解训练数据不足。增强流程如下：

1. 对 `train_split.json` 中每道题构造同类型新题。
2. 若 teacher API 可用，则请求 teacher 生成 `new_question, solution, final_answer`。
3. 若 teacher 不可用，则使用本地模板合成若干安全算术题。
4. 将增强数据转为 answer-only SFT 格式。
5. 合并原始 SFT 数据和增强 SFT 数据重新训练。

本地 fallback 模板覆盖：

- 箱/盒/袋包装
- 倍数
- 平均数
- 找零
- 速度时间路程
- 剩余问题

本地 valid 结果：

| 方法                      | 正确数 | 总数 | Accuracy |
| ------------------------- | -----: | ---: | -------: |
| Answer-only SFT           |    391 | 1199 |   0.3261 |
| Answer SFT + augmentation |    404 | 1199 |   0.3369 |

官方线上结果：

| 提交文件                    |      官方得分 |
| --------------------------- | ------------: |
| `submit_sft_answer_aug.csv` | 0.14237500000 |

分析：

- 本地 valid 从 `0.3261` 提升到 `0.3369`，说明增强数据对局部验证集有小幅收益。
- 官方线上从 `0.143375` 略降到 `0.142375`，说明增强没有带来稳定泛化。
- 可能原因是模板增强分布较窄，或者增强题形式与隐藏测试集不一致。

### 4.5 Teacher CoT-SFT

实现文件：

```text
scripts/build_cot_with_teacher_parallel.py
scripts/build_sft_data.py --mode cot
scripts/train_sft_lora.py
```

核心思想：原始训练集只有最终答案，没有解题步骤。我们用更强 teacher 模型基于题目和 gold answer 生成简洁中文解题过程，再让学生模型学习“推理过程 + 最终答案”。

Teacher 数据生成要求：

- 输入题目和 gold answer。
- 输出严格 JSON，字段包括 `solution` 和 `final_answer`。
- `final_answer` 必须与 gold answer 等价。
- 生成的 solution 最终追加 `<answer>gold</answer>`。
- 脚本支持断点续跑、并发请求和 fallback。

CoT-SFT 的训练样本形态：

```text
先根据题意列式并计算...
<answer>最终答案</answer>
```

训练配置来自 `configs/sft_cot.json`：

| 参数              |   值 |
| ----------------- | ---: |
| max_length        |  768 |
| epoch             |    3 |
| learning_rate     | 8e-5 |
| batch size        |    2 |
| grad accumulation |    8 |
| LoRA r            |   16 |
| LoRA alpha        |   32 |

本地 valid 结果：

| 方法                                 | 正确数 | 总数 | Accuracy |
| ------------------------------------ | -----: | ---: | -------: |
| CoT-SFT fallback/非真实 teacher 版本 |    374 | 1199 |   0.3119 |
| Teacher CoT-SFT                      |    729 | 1199 |   0.6080 |
| Teacher CoT-SFT full                 |    798 | 1199 |   0.6656 |
| Teacher CoT-SFT self-consistency     |    764 | 1199 |   0.6372 |

官方线上结果：

| 提交文件                                   |      官方得分 |
| ------------------------------------------ | ------------: |
| `submit_cot_sft.csv`                       | 0.13312500000 |
| `submit_cot_sft_real_teacher.csv`          | 0.26875000000 |
| `submit_cot_sft_real_teacher_full.csv`     | 0.27212500000 |
| `submit_cot_sft_real_teacher_full_sc5.csv` | 0.28687500000 |

分析：

- 只使用 CoT 格式但没有高质量 teacher 时，线上只有 `0.133125`，甚至低于 answer-only SFT。
- 引入真实 teacher 后，线上提升到 `0.268750`。
- full teacher 版本进一步提升到 `0.272125`。
- self-consistency 的 full 版本线上达到 `0.286875`，成为最终最佳。
- 这说明关键不是“输出长推理”本身，而是 teacher 提供了更好的中间监督和题型求解模式。

优势：

- 给学生模型提供比最终答案更密集的学习信号。
- 对多步计算题、比例题、包装题等更有帮助。
- 在线上 test 上是所有提交中最强路线。

劣势：

- 依赖 teacher API，成本和稳定性受外部服务影响。
- teacher 生成可能有噪声，需要校验 final_answer。
- 推理输出更长，答案抽取风险变高。
- 本地 valid 与官方 test 差距较大，需要谨慎解释。

### 4.6 Self-consistency 推理

实现文件：

```text
scripts/infer_submit.py
```

`infer_submit.py` 支持 `--self_consistency_k`。当 `k > 1` 时，对同一题采样多个回答，分别抽取答案，然后按规范化答案投票。

核心逻辑：

1. 多次生成 raw response。
2. 调用 `extract_final_answer` 抽取答案。
3. 调用 `canonical_string` 归一化。
4. 统计投票，返回最高频答案。

在最终线上结果中，`submit_cot_sft_real_teacher_full_sc5.csv` 是最佳提交，较 `submit_cot_sft_real_teacher_full.csv` 提升：

```text
0.28687500000 - 0.27212500000 = 0.01475000000
```

说明 self-consistency 对隐藏测试集有实际收益。它的优势在于可以降低单次采样偶然错误，但缺点是推理成本约按 `k` 倍增加，并且如果答案抽取器被多个中间数字干扰，投票也可能放大错误。

### 4.7 DPO 偏好优化

实现文件：

```text
scripts/build_dpo_data.py
scripts/build_dpo_from_model_errors.py
scripts/train_dpo_lora.py
run_cot_dpo.sh
run_cot_dpo_real_errors.sh
```

DPO 的目标是构造 `(prompt, chosen, rejected)` 偏好对，使模型更偏好正确推理或正确答案，远离错误回答。

本实验实现了两类 rejected：

1. 简单扰动答案：将正确答案加一、减一或乘二，构成明显错误答案。
2. 真实模型错误：先让 CoT-SFT 模型在训练集上采样，抽取错误回答作为 rejected。

训练配置来自 `configs/dpo.json`：

| 参数              |   值 |
| ----------------- | ---: |
| max_length        |  768 |
| max_prompt_length |  512 |
| epoch             |    1 |
| learning_rate     | 2e-5 |
| beta              |  0.1 |
| batch size        |    2 |
| grad accumulation |    8 |
| LoRA r            |   16 |

本地 valid 结果：

| 方法                                 | 正确数 | 总数 | Accuracy |
| ------------------------------------ | -----: | ---: | -------: |
| Teacher CoT-SFT                      |    729 | 1199 |   0.6080 |
| Teacher CoT-DPO SC@5                 |    671 | 1199 |   0.5596 |
| CoT-SFT fallback/非真实 teacher      |    374 | 1199 |   0.3119 |
| CoT-DPO SC@5 fallback/非真实 teacher |    347 | 1199 |   0.2894 |

分析：

- DPO 没有超过对应 SFT 起点。
- 对 teacher SFT 来说，DPO 从 `0.6080` 降到 `0.5596`。
- 对非真实 teacher fallback 版本，也从 `0.3119` 降到 `0.2894`。

主要原因：

- 偏好对质量不一定高。简单扰动 rejected 太容易，不能教会模型真正解题。
- 真实错误 rejected 虽更贴近模型分布，但容易混入格式错误、抽取错误和长文本噪声。
- DPO 优化的是相对偏好，不直接提供新的解题步骤监督。
- 小模型容量有限，DPO 可能破坏 SFT 已经学到的输出格式。

因此，DPO 在本实验中更适合作为消融分析，而不是最终最优方案。

### 4.8 OPD 初版

实现文件：

```text
scripts/build_opd_rollouts.py
scripts/build_opd_pairs.py
scripts/train_opd_dpo_lora.py
run_opd.sh
```

OPD 的思想是使用当前 student policy 在训练题上采样 rollout，再根据 gold answer 判断哪些 rollout 正确或错误，从而构造更贴近当前模型分布的偏好数据。

初版流程：

1. 从 Answer-SFT student 出发。
2. 在 `train_split` 上进行 on-policy rollout。
3. 抽取每条 response 的最终答案。
4. 将正确或 teacher 修正结果作为 chosen。
5. 将学生错误回答作为 rejected。
6. 使用 DPO 更新 student。

正式 OPD 初版结果来自集群拉取目录：

| 方法                      | 正确数 | 总数 | Accuracy |
| ------------------------- | -----: | ---: | -------: |
| OPD 前 Answer-SFT student |    405 | 1199 |   0.3378 |
| OPD-DPO iter1             |    140 | 1199 |   0.1168 |

初版 OPD 发生明显退化。定位到的主要问题：

- chosen 中混入 teacher 长 CoT 文本，与最终短答案任务不匹配。
- synthetic rejected 数量过多，偏好数据分布被人工扰动样本主导。
- DPO 后输出格式漂移严重，生成内容中出现大量解释和中间数字。
- self-consistency 与高温采样进一步放大了答案抽取污染。

这个结果说明，OPD 的关键不只是“使用 on-policy 数据”，还必须保证 chosen/rejected 的表面形式、训练目标和最终评测目标严格一致。

### 4.9 OPD-v2 Answer-only 改进

实现文件：

```text
scripts/build_opd_pairs_v2.py
scripts/train_opd_dpo_lora.py
scripts/analyze_opd_v2_outputs.py
scripts/select_best_opd_v2.py
run_opd_v2_answer_only_grid.sh
```

OPD-v2 是针对初版退化做出的性能优先修复。核心变化：

1. 统一 answer prompt，禁止混入 CoT prompt。
2. chosen 固定为 gold 短答案，例如 `315`。
3. rejected 使用学生错误 rollout 抽取出的短答案。
4. teacher 信息只作为 metadata，不把 teacher 长文本喂给 answer-only DPO。
5. synthetic rejected 只作为小比例正则，最多 800 条。
6. DPO 使用 frozen SFT adapter 作为 reference。
7. 启用 RPO/SFT replay，`rpo_alpha=0.20`。
8. 学习率降到 `1e-6` 或 `2e-6`。
9. 评测使用 `self_consistency_k=1`、`temperature=0.0`、`max_new_tokens=32`。
10. 如果 dirty rate 过高，自动触发 `0.15 epoch` answer-SFT repair。
11. 若 OPD-v2 没有超过 baseline，则自动 fallback 到 baseline SFT。

候选矩阵：

| 候选                                  | pair 组成                  | beta |   lr | rpo_alpha |
| ------------------------------------- | -------------------------- | ---: | ---: | --------: |
| `opd_v2_short_real_b010_lr2e6`        | real wrong                 | 0.10 | 2e-6 |      0.20 |
| `opd_v2_short_real_b005_lr2e6`        | real wrong                 | 0.05 | 2e-6 |      0.20 |
| `opd_v2_short_real_syn800_b010_lr2e6` | real wrong + 800 synthetic | 0.10 | 2e-6 |      0.20 |
| `opd_v2_short_real_b010_lr1e6`        | real wrong                 | 0.10 | 1e-6 |      0.20 |

OPD-v2 full-valid 结果：

| 候选                                  | 正确数 | 总数 | Accuracy | Dirty Rate |
| ------------------------------------- | -----: | ---: | -------: | ---------: |
| `opd_v2_short_real_b005_lr2e6`        |    374 | 1199 |   0.3119 |     0.9641 |
| `opd_v2_short_real_b010_lr2e6`        |    362 | 1199 |   0.3019 |     0.9591 |
| `opd_v2_short_real_syn800_b010_lr2e6` |    359 | 1199 |   0.2994 |     0.9475 |
| `opd_v2_short_real_b010_lr1e6`        |    357 | 1199 |   0.2977 |     0.9658 |

自动选择结果：

```text
selected_tag = baseline_sft
reason = baseline_fallback
baseline_min_accuracy = 0.3377814845704754
best_v2_tag = opd_v2_short_real_b005_lr2e6
best_v2_accuracy = 0.3119266055045872
```

分析：

- OPD-v2 显著好于初版 OPD，从 `0.1168` 修复到最好 `0.3119`。
- 但 OPD-v2 仍低于 OPD 前 Answer-SFT baseline `0.3378`。
- dirty rate 仍接近 `0.95` 以上，说明输出格式漂移没有彻底解决。
- answer-only pair 虽然避免长 CoT 污染，但训练信号过于稀疏，不能提供新的解题能力。

因此，OPD-v2 作为工程改进是有价值的，但最终没有成为官方最佳方案。

## 5. 结果汇总

### 5.1 官方线上结果

官方线上结果是最终结论：

| 排名 | 提交文件                                           |      官方得分 | 方法族                         |
| ---: | -------------------------------------------------- | ------------: | ------------------------------ |
|    1 | `submit_cot_sft_real_teacher_full_sc5.csv`         | 0.28687500000 | Teacher CoT-SFT full + SC@5    |
|    2 | `submit_cot_sft_real_teacher_full.csv`             | 0.27212500000 | Teacher CoT-SFT full           |
|    3 | `submit_cot_sft_real_teacher.csv`                  | 0.26875000000 | Teacher CoT-SFT                |
|    4 | `submit_prompt_fewshot_cot_hybrid_sftfallback.csv` | 0.21062500000 | Prompt few-shot CoT + fallback |
|    5 | `submit_prompt_fewshot_cot.csv`                    | 0.20937500000 | Prompt few-shot CoT            |
|    6 | `submit_sft_answer_utf8_fixed.csv`                 | 0.14337500000 | Answer-only SFT                |
|    7 | `submit_sft_answer_aug.csv`                        | 0.14237500000 | Answer-only SFT + augmentation |
|    8 | `submit_cot_sft.csv`                               | 0.13312500000 | 非 real-teacher CoT-SFT        |

### 5.2 本地 valid 消融结果

| 方法                            | 正确数 | 总数 | Accuracy | 作用                      |
| ------------------------------- | -----: | ---: | -------: | ------------------------- |
| Rule baseline                   |     45 | 1199 |   0.0375 | 链路验证                  |
| Prompt direct answer            |    146 | 1199 |   0.1218 | 无训练 direct baseline    |
| Prompt zero-shot CoT            |    145 | 1199 |   0.1209 | 无训练 CoT baseline       |
| Prompt few-shot CoT             |    555 | 1199 |   0.4629 | 无训练强基线              |
| Answer-only SFT                 |    391 | 1199 |   0.3261 | SFT 主 baseline           |
| Answer SFT + augmentation       |    404 | 1199 |   0.3369 | 数据增强消融              |
| CoT-SFT fallback/非真实 teacher |    374 | 1199 |   0.3119 | CoT 格式对照              |
| Teacher CoT-SFT                 |    729 | 1199 |   0.6080 | teacher 监督              |
| Teacher CoT-SFT full            |    798 | 1199 |   0.6656 | 本地 valid 最高           |
| Teacher CoT-SFT SC              |    764 | 1199 |   0.6372 | self-consistency 相关结果 |
| Teacher CoT-DPO SC@5            |    671 | 1199 |   0.5596 | DPO 消融                  |
| OPD 前 Answer-SFT student       |    405 | 1199 |   0.3378 | OPD 起点                  |
| OPD-DPO iter1                   |    140 | 1199 |   0.1168 | OPD 初版                  |
| OPD-v2 best                     |    374 | 1199 |   0.3119 | OPD-v2 最好候选           |

## 6. 方法间对比分析

### 6.1 Prompt vs SFT

Prompt few-shot CoT 在本地 valid 上达到 `0.4629`，显著高于 Answer-only SFT 的 `0.3261`。这说明在 0.5B 模型上，少量高质量示例对输出格式和题型迁移有很强帮助。线上也类似，few-shot CoT 约 `0.2094`，高于 Answer-only SFT 的 `0.1434`。

原因可能是 Answer-only SFT 只学习答案字符串，没有学习解题过程；few-shot CoT 虽不更新参数，但每次推理都提供了可模仿的题型模式。

### 6.2 Answer-only SFT vs Teacher CoT-SFT

Teacher CoT-SFT 是本实验中最重要的提升来源。相比 Answer-only SFT，它让模型学习：

- 如何识别题目数量关系。
- 如何列式。
- 如何进行中间计算。
- 如何将最终答案写入 `<answer>` 标签。

线上结果从 Answer-only SFT 的 `0.143375` 提升到 Teacher CoT-SFT full + SC@5 的 `0.286875`，几乎翻倍。

这说明在数学应用题任务中，中间推理监督比单纯最终答案监督更关键。

### 6.3 数据增强的收益有限

数据增强在本地 valid 上从 `0.3261` 到 `0.3369` 有小幅提升，但线上略降。该现象说明：

- 增强样本确实能覆盖部分本地验证题型。
- 但模板或 teacher 改写的分布可能与官方隐藏测试集不完全一致。
- 低质量或过窄增强可能引入偏差。

因此，数据增强不能只看新增样本数量，更需要控制题型多样性、答案正确性和语言分布。

### 6.4 DPO/OPD 为什么没有成为最佳

DPO 和 OPD 的算法思路很精妙，但本任务中没有超过 SFT/Teacher CoT。核心原因包括：

1. 偏好数据不等于解题监督。DPO 告诉模型哪个回答更好，但不一定教会模型如何解新题。
2. rejected 构造难度较高。简单扰动太容易，真实错误又可能混入抽取噪声和格式噪声。
3. 输出格式漂移影响很大。最终评测只看短答案，一旦模型输出多个数字，抽取错误会直接导致失分。
4. 小模型容量有限。0.5B student 已经难以稳定完成复杂推理，偏好优化可能破坏已有 SFT 分布。
5. OPD-v2 answer-only 虽解决了长 CoT 污染，但也让训练信号变得稀疏。

所以，本实验中 OPD 的价值主要体现在负结果分析：它揭示了偏好优化在短答案数学任务中的敏感性，而不是带来最终分数提升。

### 6.5 本地 valid 与官方 test 的差异

本地 valid 与官方 test 存在明显差距。例如：

| 方法                 | 本地 valid | 官方 score |
| -------------------- | ---------: | ---------: |
| Prompt few-shot CoT  |     0.4629 |   0.209375 |
| Answer-only SFT      |     0.3261 |   0.143375 |
| Teacher CoT-SFT full |     0.6656 |   0.272125 |

可能原因：

- 本地 valid 来自随机切分训练集，与官方 test 分布不同。
- 模型可能对训练集题型和语言风格过拟合。
- 本地等价判断比官方评测更宽松。
- 官方 test 中可能包含更复杂、更长或更少见的题型。

因此，最终报告和 GitHub 说明均应以官方线上分数作为主结果，本地 valid 只用于解释迭代过程。

## 7. 错误来源分析

结合 `errors_*.csv` 和模型输出，主要错误来源包括：

### 7.1 数量关系识别错误

模型常把“每箱多少”“每盒多少”“总数多少”的乘除关系弄反。例如包装题中应先算每箱容量，再用总数除以容量，但模型可能直接相乘。

### 7.2 中间数字污染最终答案

CoT 输出中包含多个数字，答案抽取器需要判断哪个是最终答案。如果模型没有使用 `<answer>` 或最后又续写了其他数字，抽取器可能选错。

### 7.3 单位和格式问题

虽然清洗器会去除常见单位，但模型仍可能输出：

- `约 3.5`
- `3.5 千克`
- `答案是 3.5，所以...`
- 多行解释后再输出编号

这些情况会增加线上精确匹配风险。

### 7.4 分数、小数、百分数等价问题

本地 `is_equiv` 可以将 `1/2` 和 `0.5` 视为等价，但官方可能按字符串或较严格规则评测。因此本地正确不一定线上正确。

### 7.5 Teacher 噪声

Teacher CoT 虽然整体有效，但仍可能生成不够严谨的步骤，或者步骤正确但表述冗长。学生模型学习这些样式后，可能在 test 上输出过长文本。

## 8. 最终结论

本实验完整探索了从传统规则到 Prompt、SFT、Teacher CoT、DPO、OPD 的多条路线。最终结论如下：

1. 最佳官方提交为 `submit_cot_sft_real_teacher_full_sc5.csv`，官方得分 `0.28687500000`。
2. Teacher CoT-SFT 是最有效方案，说明高质量过程监督对小学数学应用题至关重要。
3. Few-shot CoT 是强无训练基线，适合低成本快速提升。
4. Answer-only SFT 简单稳定，但因为缺少推理监督，线上泛化较弱。
5. 数据增强在本地有轻微收益，线上没有稳定提升。
6. DPO/OPD 没有超过 SFT，主要受偏好对质量、格式漂移和短答案抽取风险限制。
7. 本地 valid 分数与官方线上分数差距较大，最终模型选择应结合官方反馈和更严格的本地验证。

## 9. 后续改进方向

如果继续优化，优先级建议如下：

### 9.1 构造更接近官方 test 的验证集

当前 valid 是训练集随机切分，可能过于乐观。可以按题型、长度、答案形式分层切分，或人工构造 hard valid 子集。

### 9.2 Teacher short-answer + rationale 双目标训练

当前 Teacher CoT 主要学习长推理。可以尝试同时训练：

- 先生成简短推理
- 最后一行只输出答案
- 或者 answer-only adapter 与 CoT adapter 融合选择

目标是保留推理能力，同时降低输出污染。

### 9.3 更严格的输出约束

可以在推理阶段使用：

- 第一行答案策略
- 更短 `max_new_tokens`
- 正则约束解码
- 多候选答案 rerank

### 9.4 更高质量偏好数据

若继续 DPO/OPD，建议：

- rejected 必须来自真实错误且短答案明确。
- chosen/rejected 表面形式必须与最终提交一致。
- DPO 前后监控 dirty rate。
- 加强 SFT replay，避免格式遗忘。

### 9.5 题型分类与专门化

可以先对题目进行题型分类，再使用不同 prompt 或不同 adapter。例如：

- 比例题
- 平均数
- 包装题
- 剩余题
- 行程题
- 几何/单位换算题

这可能比单一模型统一处理所有题更稳定。

## 10. 交付文件索引

| 文件                                                                | 说明               |
| ------------------------------------------------------------------- | ------------------ |
| `README.md`                                                         | 仓库总说明         |
| `EXPERIMENT_REPORT.md`                                              | 本实验报告         |
| `docs/OFFICIAL_RESULTS.md`                                          | 官方线上结果整理   |
| `submissions/official_scores.csv`                                   | 官方分数机器可读表 |
| `submissions/official/submit_cot_sft_real_teacher_full_sc5.csv`     | 最佳官方提交       |
| `math_word_solver_experiment_package/math_word_solver_experiment/`  | 基础实验工程       |
| `math_word_solver_experiment_with_opd/math_word_solver_experiment/` | OPD 扩展工程       |

## 附录：关键命令

基础实验：

```bash
cd math_word_solver_experiment_package/math_word_solver_experiment
bash run_answer_sft.sh
bash run_prompt_cot.sh
bash run_augmented_sft.sh
bash run_cot_dpo.sh
bash run_cot_dpo_real_errors.sh
```

OPD 实验：

```bash
cd math_word_solver_experiment_with_opd/math_word_solver_experiment
bash run_opd.sh
bash run_opd_v2_answer_only_grid.sh
```

提交格式检查：

```bash
cd math_word_solver_experiment_package/math_word_solver_experiment
python scripts/check_submit.py --csv ../../submissions/official/submit_cot_sft_real_teacher_full_sc5.csv --expected_rows 8000
```
