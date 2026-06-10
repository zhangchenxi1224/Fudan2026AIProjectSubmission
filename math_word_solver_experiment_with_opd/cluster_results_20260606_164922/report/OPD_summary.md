# OPD-style On-Policy Preference Distillation 实验小结

## 方法定义

本实验将 OPD 落地为：当前 0.5B 学生模型先在训练划分上进行 on-policy 多样本采样，再用训练集 gold answer 或 teacher correction 构造 chosen/rejected 偏好对，最后用 DPO 继续优化学生模型。teacher 如被启用，仅用于训练集纠错，不参与 test.json 推理。

## Rollout 与偏好数据统计

- rollout 题目数：10800
- rollout 总样本数：43192
- first-sample accuracy：0.7053
- pass@k：0.8227
- 构造偏好对数量：10800
- pair yield：1.0000
- 跳过样本数：0

## Chosen / Rejected 来源

- chosen::student_correct_rollout: 8885
- chosen::teacher_correction: 1915
- rejected::student_wrong_rollout: 4469
- rejected::synthetic_perturbed_answer: 6331

## 验证集对比

| 模型 | Valid rows | Correct | Accuracy |
|---|---:|---:|---:|
| OPD 前学生模型 | 1199 | 405 | 0.3378 |
| OPD-DPO 后学生模型 | 1199 | 140 | 0.1168 |

Accuracy delta: -0.2210

## 报告分析建议

1. 若 OPD 后准确率提升，说明学生自身错误轨迹提供了比静态扰动负例更贴近当前策略的偏好信号。
2. 若 OPD 后准确率下降，优先检查 gold_fallback 比例、teacher correction 成功率、DPO beta 和 learning rate。
3. 正式报告建议展示 3 到 5 个 OPD 前错误、OPD 后修正的样例，并记录 pair yield 与 rejected 来源比例。
