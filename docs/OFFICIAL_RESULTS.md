# 官方提交结果整理

本文件记录所有已提交到经典赛的官方线上分数。线上分数是最终报告和 GitHub README 中的主要结论；本地 `valid.json` 分数只用于模型选择、消融和诊断。

## 线上排名

| 排名 | 提交文件 | 官方得分 | 提交时间 | 备注 | 方法族 |
|---:|---|---:|---|---|---|
| 1 | `submit_cot_sft_real_teacher_full_sc5.csv` | 0.28687500000 | 2026/06/10 10:00 | 无备注 | Teacher CoT-SFT full + SC@5 |
| 2 | `submit_cot_sft_real_teacher_full.csv` | 0.27212500000 | 2026/06/09 23:05 | new form cot sft | Teacher CoT-SFT full |
| 3 | `submit_cot_sft_real_teacher.csv` | 0.26875000000 | 2026/06/07 00:15 | cot_sft based on teacher api | Teacher CoT-SFT |
| 4 | `submit_prompt_fewshot_cot_hybrid_sftfallback.csv` | 0.21062500000 | 2026/06/05 22:17 | prompt based on COT | Prompt few-shot CoT + SFT fallback |
| 5 | `submit_prompt_fewshot_cot.csv` | 0.20937500000 | 2026/06/05 22:44 | 无备注 | Prompt few-shot CoT |
| 6 | `submit_sft_answer_utf8_fixed.csv` | 0.14337500000 | 2026/06/05 11:58 | fixed baseline | Answer-only SFT |
| 7 | `submit_sft_answer_aug.csv` | 0.14237500000 | 2026/06/05 16:05 | 无备注 | Answer-only SFT + augmentation |
| 8 | `submit_cot_sft.csv` | 0.13312500000 | 2026/06/06 14:33 | cot sft submitted | CoT-SFT without real teacher full generation |

最佳官方提交：

```text
submissions/official/submit_cot_sft_real_teacher_full_sc5.csv
score = 0.28687500000
```

## 结果解读

1. Teacher CoT-SFT 系列是最终最强路线。三个 teacher 版本分别达到 `0.26875000000`、`0.27212500000`、`0.28687500000`，说明 teacher 生成的推理监督确实比直接 answer-only SFT 更有效。
2. `full_sc5` 是最优提交，较普通 `full` 版本提升 `0.01475000000`，说明 self-consistency 在官方 test 上有一定收益。
3. Prompt few-shot CoT 与 hybrid fallback 约为 `0.21`，明显弱于 teacher SFT，但强于 answer-only SFT。
4. Answer-only SFT 与增强 SFT 在线上只在 `0.14` 左右，增强版没有超过 UTF-8 fixed baseline，说明简单增强没有带来稳定泛化收益。
5. 无真实 teacher 的 `submit_cot_sft.csv` 得分最低，为 `0.13312500000`，说明 CoT 格式本身不是关键，关键是高质量 teacher 推理监督。
6. 本地 valid 与官方 test 存在明显分布差异。例如普通 Teacher CoT-SFT 本地 valid 为 `0.6080`，Teacher CoT-SFT full 本地 valid 可到 `0.6656`，但线上最高为 `0.28687500000`。报告中应将本地 valid 作为模型选择依据，将官方分数作为最终结论。

## 与 OPD 的关系

OPD 初版和 OPD-v2 是扩展实验与消融分析。根据本地验证，OPD-v2 未超过 OPD 前 answer-SFT baseline，因此没有成为最终官方最好提交。报告中建议将 OPD 写作负结果分析：算法思路有价值，但在本任务中偏好对质量、输出格式漂移和短答案抽取误差限制了最终收益。

## 文件位置

官方提交 CSV 已集中复制到：

```text
submissions/official/
```

机器可读分数表：

```text
submissions/official_scores.csv
```

格式检查：`submissions/official/` 下 8 个官方提交 CSV 均已通过 `scripts/check_submit.py --expected_rows 8000`，结果为 8000 行、无重复、无缺失、无空答案。
