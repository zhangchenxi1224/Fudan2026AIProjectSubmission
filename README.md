# 小学数学应用题自动解题实验整理

本仓库整理了人工智能课程（CS30057.02）实验的代码实现、云端/集群运行结果、OPD 扩展实验和最终提交文件。任务目标是：给定小学数学应用题，输出官方要求的最终数值答案，并生成无表头 `id,ret` 格式提交 CSV。

当前整理日期：2026-06-10

## 目录总览

本次整理遵循一个原则：**不移动可运行工程根目录内部的关键目录**。两个 `math_word_solver_experiment` 工程内的脚本大量依赖 `data/`、`scripts/`、`run_logs/`、`outputs/` 等相对路径，因此只整理外层散落的文档、提交文件和压缩归档，保证原有运行入口稳定。

```text
D:\2026AritificialIntelligence\Final
├─ README.md
├─ EXPERIMENT_REPORT.md
├─ .gitignore
├─ docs
│  ├─ instruction.txt
│  ├─ OFFICIAL_RESULTS.md
│  └─ math_solver_report.docx
├─ submissions
│  ├─ README.md
│  ├─ official_scores.csv
│  └─ official
│     ├─ submit_cot_sft_real_teacher_full_sc5.csv
│     ├─ submit_cot_sft_real_teacher_full.csv
│     ├─ submit_cot_sft_real_teacher.csv
│     └─ ...
├─ archives
│  └─ math_word_solver_experiment_with_opd.zip
├─ math_word_solver_experiment_package
│  ├─ math_word_solver_experiment
│  ├─ math_solver_results_full_20260605_231700
│  ├─ submission_exports
│  └─ archives
└─ math_word_solver_experiment_with_opd
   ├─ math_word_solver_experiment
   ├─ cluster_results_20260606_164922
   └─ archives
```

## 目录职责

| 路径                                                                            | 作用                                                                                                  |
| ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `EXPERIMENT_REPORT.md`                                                          | 全量实验报告，系统说明所有方法、迭代过程、结果对比和误差分析。                                        |
| `docs/`                                                                         | 实验要求、官方结果说明与报告草稿。`OFFICIAL_RESULTS.md` 是线上结果总表。                              |
| `submissions/`                                                                  | 官方提交 CSV 与线上得分索引。`official/` 保存最终提交文件，`official_scores.csv` 保存机器可读分数表。 |
| `archives/`                                                                     | 顶层历史压缩包，默认不建议提交到 GitHub。                                                             |
| `math_word_solver_experiment_package/math_word_solver_experiment/`              | 基础实验主工程，包含 Prompt、Answer SFT、增强 SFT、Teacher CoT-SFT、CoT-DPO 等实现。                  |
| `math_word_solver_experiment_package/math_solver_results_full_20260605_231700/` | 从云端算力平台拉取的基础实验完整结果包。                                                              |
| `math_word_solver_experiment_package/submission_exports/`                       | 基础实验包外层曾导出的 `submit_cot_sft.csv`、`submit_cot_dpo_sc5.csv`。                               |
| `math_word_solver_experiment_package/archives/`                                 | 基础实验 GPU ready 包与云端结果压缩包。                                                               |
| `math_word_solver_experiment_with_opd/math_word_solver_experiment/`             | OPD 扩展主工程，包含初版 OPD、OPD-v2 answer-only、repair SFT、自动选择与 fallback。                   |
| `math_word_solver_experiment_with_opd/cluster_results_20260606_164922/`         | 第一版 OPD 集群结果拉取目录。                                                                         |
| `math_word_solver_experiment_with_opd/archives/`                                | OPD 工程 GPU ready 包和集群结果压缩包。                                                               |

## 基础实验工程

工程路径：

```text
D:\2026AritificialIntelligence\Final\math_word_solver_experiment_package\math_word_solver_experiment
```

主要能力：

- 数据检查、训练/验证集切分与提交格式检查。
- 数值答案归一化、分数/小数/百分数等价比较、本地验证集评分。
- Prompt-only direct、zero-shot CoT、few-shot CoT。
- Answer-only LoRA SFT 与数据增强 SFT。
- Teacher CoT 数据生成、CoT-SFT。
- CoT-DPO 与 self-consistency 推理。

重点文件：

| 类别          | 文件                                                                                                                |
| ------------- | ------------------------------------------------------------------------------------------------------------------- |
| 数据处理      | `scripts/check_data.py`, `scripts/split_train_valid.py`, `scripts/data_utils.py`                                    |
| 答案抽取/评分 | `scripts/answer_normalizer.py`, `scripts/eval_local.py`, `scripts/error_analysis.py`, `scripts/check_submit.py`     |
| Prompt        | `scripts/build_fewshot_examples.py`, `run_prompt_cot.sh`, `run_prompt_cot.ps1`                                      |
| SFT           | `scripts/build_sft_data.py`, `scripts/train_sft_lora.py`, `run_answer_sft.*`, `run_augmented_sft.*`                 |
| Teacher CoT   | `scripts/build_cot_with_teacher.py`, `scripts/build_cot_with_teacher_parallel.py`, `scripts/teacher_healthcheck.py` |
| DPO           | `scripts/build_dpo_data.py`, `scripts/build_dpo_from_model_errors.py`, `scripts/train_dpo_lora.py`                  |
| 推理提交      | `scripts/infer_submit.py`                                                                                           |

## OPD 扩展工程

工程路径：

```text
D:\2026AritificialIntelligence\Final\math_word_solver_experiment_with_opd\math_word_solver_experiment
```

主要能力：

- 基于当前 student 的 on-policy rollout。
- 从 rollout 构造 preference pair。
- 初版 OPD-DPO。
- OPD-v2 answer-only DPO：只学习短答案，不把 teacher 长推理文本写入 chosen。
- repair SFT：用于尝试修复 DPO 后的输出格式漂移。
- 多候选网格评测、valid 选择、低于 baseline 时自动 fallback。

重点文件：

| 类别          | 文件                                                                |
| ------------- | ------------------------------------------------------------------- |
| OPD rollout   | `scripts/build_opd_rollouts.py`                                     |
| OPD pair 构造 | `scripts/build_opd_pairs.py`, `scripts/build_opd_pairs_v2.py`       |
| OPD-DPO 训练  | `scripts/train_opd_dpo_lora.py`                                     |
| 输出质量分析  | `scripts/analyze_opd_v2_outputs.py`                                 |
| 最优选择      | `scripts/select_best_opd_v2.py`                                     |
| OPD-v2 网格   | `run_opd_v2_answer_only_grid.sh`, `run_opd_v2_answer_only_grid.ps1` |
| 集群提交      | `submit_opd_v2_answer_only_grid_cluster.sh`                         |

## 已完成实验结果

本仓库同时保留两类结果：

- 官方线上分数：来自经典赛提交页面，是最终结论。
- 本地验证分数：来自 `valid.json`，用于模型选择、消融分析和错误诊断。

### 官方线上提交结果

官方提交 CSV 已集中复制到 `submissions/official/`，完整机器可读分数表见 `submissions/official_scores.csv`，详细说明见 `docs/OFFICIAL_RESULTS.md`。

| 排名 | 提交文件                                           |      官方得分 | 提交时间         | 方法族                                       |
| ---: | -------------------------------------------------- | ------------: | ---------------- | -------------------------------------------- |
|    1 | `submit_cot_sft_real_teacher_full_sc5.csv`         | 0.28687500000 | 2026/06/10 10:00 | Teacher CoT-SFT full + SC@5                  |
|    2 | `submit_cot_sft_real_teacher_full.csv`             | 0.27212500000 | 2026/06/09 23:05 | Teacher CoT-SFT full                         |
|    3 | `submit_cot_sft_real_teacher.csv`                  | 0.26875000000 | 2026/06/07 00:15 | Teacher CoT-SFT                              |
|    4 | `submit_prompt_fewshot_cot_hybrid_sftfallback.csv` | 0.21062500000 | 2026/06/05 22:17 | Prompt few-shot CoT + SFT fallback           |
|    5 | `submit_prompt_fewshot_cot.csv`                    | 0.20937500000 | 2026/06/05 22:44 | Prompt few-shot CoT                          |
|    6 | `submit_sft_answer_utf8_fixed.csv`                 | 0.14337500000 | 2026/06/05 11:58 | Answer-only SFT                              |
|    7 | `submit_sft_answer_aug.csv`                        | 0.14237500000 | 2026/06/05 16:05 | Answer-only SFT + augmentation               |
|    8 | `submit_cot_sft.csv`                               | 0.13312500000 | 2026/06/06 14:33 | CoT-SFT without real teacher full generation |

最终最佳官方提交：

```text
submissions/official/submit_cot_sft_real_teacher_full_sc5.csv
score = 0.28687500000
```

结论：Teacher CoT-SFT 系列是线上最强路线，`full_sc5` 版本取得最高官方得分。Prompt few-shot CoT 是第二梯队，Answer-only SFT 和无真实 teacher 的 CoT-SFT 泛化较弱。

提交格式检查：`submissions/official/` 下 8 个官方 CSV 均通过 `scripts/check_submit.py --expected_rows 8000`，无重复、无缺失、无空答案。

### 本地验证结果说明

以下结果来自 `valid.json` 验证集，验证集大小通常为 `1199`。本地验证分数用于实验分析，不等同于官方线上分数。

### 基础云端结果

来源：

```text
math_word_solver_experiment_package/math_solver_results_full_20260605_231700/run_logs
```

| 方法                           | 正确数 | 总数 | Valid Accuracy | 说明               |
| ------------------------------ | -----: | ---: | -------------: | ------------------ |
| Prompt few-shot CoT            |    555 | 1199 |         0.4629 | Prompt-only 中最好 |
| Answer SFT + data augmentation |    404 | 1199 |         0.3369 | answer-only 增强版 |
| Answer-only SFT                |    391 | 1199 |         0.3261 | 基础 SFT           |
| Prompt answer-only             |    146 | 1199 |         0.1218 | direct prompt 对照 |
| Prompt zero-shot CoT           |    145 | 1199 |         0.1209 | zero-shot CoT 对照 |

### Teacher / CoT / DPO 结果

来源：

```text
math_word_solver_experiment_package/math_word_solver_experiment/run_logs
```

| 方法                                      | 正确数 | 总数 | Valid Accuracy | 结论                                            |
| ----------------------------------------- | -----: | ---: | -------------: | ----------------------------------------------- |
| Teacher CoT-SFT full                      |    798 | 1199 |         0.6656 | 当前本地 valid 最高结果                         |
| Teacher CoT-SFT SC@5                      |    764 | 1199 |         0.6372 | self-consistency 相关结果，本地低于 full 单模型 |
| Teacher CoT-SFT                           |    729 | 1199 |         0.6080 | 早期 real-teacher 版本                          |
| Teacher CoT-DPO SC@5                      |    671 | 1199 |         0.5596 | 低于对应 Teacher CoT-SFT 起点                   |
| CoT-SFT fallback/非真实 teacher 版本      |    374 | 1199 |         0.3119 | 对照                                            |
| CoT-DPO SC@5 fallback/非真实 teacher 版本 |    347 | 1199 |         0.2894 | 对照                                            |
| CPU rule baseline                         |     45 | 1199 |         0.0375 | 链路验证                                        |

### OPD 初版结果

来源：

```text
math_word_solver_experiment_with_opd/cluster_results_20260606_164922
```

| 方法                      | 正确数 | 总数 | Valid Accuracy | 结论          |
| ------------------------- | -----: | ---: | -------------: | ------------- |
| OPD 前 Answer-SFT student |    405 | 1199 |         0.3378 | 初版 OPD 起点 |
| OPD-DPO iter1             |    140 | 1199 |         0.1168 | 明显退化      |

初版 OPD 退化的主要原因是：teacher chosen 混入长 CoT 文本，synthetic rejected 比例过高，DPO 后模型输出格式漂移严重，最终答案抽取被额外数字污染。

### OPD-v2 Answer-Only 结果

来源：

```text
math_word_solver_experiment_with_opd/math_word_solver_experiment/report/OPD_v2_summary.md
```

OPD-v2 的核心调整是把 preference pair 改成短答案形式，禁止 chosen 混入 `<answer>`、解析文本或 teacher 长推理，并增加 repair SFT 和自动 fallback。

| 候选                                  | Valid Accuracy | Dirty Rate | 说明                  |
| ------------------------------------- | -------------: | ---------: | --------------------- |
| `opd_v2_short_real_b005_lr2e6`        |         0.3119 |     0.9641 | OPD-v2 最好候选       |
| `opd_v2_short_real_b010_lr2e6`        |         0.3019 |     0.9591 | beta=0.10, lr=2e-6    |
| `opd_v2_short_real_syn800_b010_lr2e6` |         0.2994 |     0.9475 | 加入 800 条 synthetic |
| `opd_v2_short_real_b010_lr1e6`        |         0.2977 |     0.9658 | lr=1e-6               |

自动选择结果：

```text
BEST_TAG='baseline_sft'
BEST_ADAPTER='outputs/sft_answer/final_adapter'
SELECTED_IS_V2=0
BEST_V2_TAG='opd_v2_short_real_b005_lr2e6'
BEST_V2_ACCURACY=0.3119266055045872
BASELINE_MIN_ACCURACY=0.3377814845704754
```

结论：OPD-v2 显著缓解了初版 OPD 的灾难性退化，但仍未超过 OPD 前 baseline，因此最终 OPD-v2 提交文件采用 baseline fallback。

## 关键提交文件

官方提交文件集中位于：

```text
D:\2026AritificialIntelligence\Final\submissions\official
```

| 文件                                                                                                  | 含义                                                       |
| ----------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| `submissions/official/submit_cot_sft_real_teacher_full_sc5.csv`                                       | 线上最高分提交，score = 0.28687500000                      |
| `submissions/official/submit_cot_sft_real_teacher_full.csv`                                           | Teacher CoT-SFT full，score = 0.27212500000                |
| `submissions/official/submit_cot_sft_real_teacher.csv`                                                | Teacher CoT-SFT，score = 0.26875000000                     |
| `submissions/official/submit_prompt_fewshot_cot_hybrid_sftfallback.csv`                               | Prompt few-shot CoT + SFT fallback，score = 0.21062500000  |
| `submissions/official/submit_prompt_fewshot_cot.csv`                                                  | Prompt few-shot CoT，score = 0.20937500000                 |
| `submissions/official/submit_sft_answer_utf8_fixed.csv`                                               | Answer-SFT 提交修正版，score = 0.14337500000               |
| `submissions/official/submit_sft_answer_aug.csv`                                                      | 数据增强 Answer-SFT，score = 0.14237500000                 |
| `submissions/official/submit_cot_sft.csv`                                                             | 非 real-teacher CoT-SFT，score = 0.13312500000             |
| `math_word_solver_experiment_with_opd/math_word_solver_experiment/submit_opd_v2_answer_only_best.csv` | OPD-v2 自动选择后的最终提交，实际 fallback 到 baseline SFT |

说明：`submissions/official/` 是为了 GitHub 浏览与最终交付建立的集中副本；基础实验工程内部仍保留原始生成位置，便于复现实验和追溯 provenance。

## 复现实验入口

### 环境准备

进入对应工程根目录后安装依赖：

```bash
cd math_word_solver_experiment_package/math_word_solver_experiment
pip install -r requirements.txt
```

OPD 工程：

```bash
cd math_word_solver_experiment_with_opd/math_word_solver_experiment
pip install -r requirements.txt
```

如果需要 teacher API，只通过环境变量传入密钥，不写入仓库：

```bash
export AIGW_API_KEY="YOUR_KEY"
python scripts/teacher_healthcheck.py
```

Windows PowerShell：

```powershell
$env:AIGW_API_KEY = "YOUR_KEY"
python scripts\teacher_healthcheck.py
```

### 基础实验

在 `math_word_solver_experiment_package/math_word_solver_experiment` 下运行：

```bash
bash run_rule_baseline.sh
bash run_answer_sft.sh
bash run_prompt_cot.sh
bash run_augmented_sft.sh
bash run_cot_dpo.sh
bash run_cot_dpo_real_errors.sh
```

Windows PowerShell 使用同名 `.ps1`：

```powershell
.\run_rule_baseline.ps1
.\run_answer_sft.ps1
.\run_prompt_cot.ps1
.\run_augmented_sft.ps1
.\run_cot_dpo.ps1
.\run_cot_dpo_real_errors.ps1
```

### OPD 实验

在 `math_word_solver_experiment_with_opd/math_word_solver_experiment` 下运行：

```bash
bash run_opd.sh
bash run_opd_v2_answer_only_grid.sh
```

集群提交入口：

```bash
bash submit_opd_v2_answer_only_grid_cluster.sh
```

OPD-v2 选择规则：

1. 先比较 full-valid accuracy。
2. 若多个候选并列，优先 dirty rate 更低者。
3. 若所有 v2 候选都低于 baseline，则 fallback 到 baseline SFT。
4. 全程不使用 test label 做选择。

## 结果文件索引

| 类型                  | 位置                                                                                        |
| --------------------- | ------------------------------------------------------------------------------------------- |
| 实验要求              | `docs/instruction.txt`                                                                      |
| 官方线上结果说明      | `docs/OFFICIAL_RESULTS.md`                                                                  |
| 报告草稿              | `docs/math_solver_report.docx`                                                              |
| 官方提交文件          | `submissions/official/`                                                                     |
| 官方分数表            | `submissions/official_scores.csv`                                                           |
| 基础云平台完整结果    | `math_word_solver_experiment_package/math_solver_results_full_20260605_231700/`             |
| 基础实验最新 run logs | `math_word_solver_experiment_package/math_word_solver_experiment/run_logs/`                 |
| 基础实验报告片段      | `math_word_solver_experiment_package/math_word_solver_experiment/report/`                   |
| 基础实验外层提交导出  | `math_word_solver_experiment_package/submission_exports/`                                   |
| 基础实验压缩归档      | `math_word_solver_experiment_package/archives/`                                             |
| OPD 初版集群结果      | `math_word_solver_experiment_with_opd/cluster_results_20260606_164922/`                     |
| OPD-v2 最新 run logs  | `math_word_solver_experiment_with_opd/math_word_solver_experiment/run_logs/`                |
| OPD-v2 总结           | `math_word_solver_experiment_with_opd/math_word_solver_experiment/report/OPD_v2_summary.md` |
| OPD 压缩归档          | `math_word_solver_experiment_with_opd/archives/`                                            |

## 报告撰写建议

建议报告按以下逻辑组织：

1. 任务定义与数据集说明：`train.json` / `test.json`，验证集切分，答案抽取与等价判断。
2. Prompt-only baseline：direct、zero-shot CoT、few-shot CoT 的差异。
3. Answer-only SFT 与数据增强：说明短答案监督微调和增强数据的收益。
4. Teacher CoT-SFT：说明 teacher 生成推理过程后，小模型学习到更强解题模式，其中 `Teacher CoT-SFT full` 是当前本地 valid 最高路线。
5. DPO / OPD 消融：诚实呈现 DPO 与 OPD 未带来提升，并解释格式漂移、偏好对质量、rollout 噪声等原因。
6. 官方提交结果：以 `submit_cot_sft_real_teacher_full_sc5.csv` 的 `0.28687500000` 作为最终线上最好结果。
7. 本地验证与线上差异：说明本地 valid 主要用于模型选择，最终结论以官方 test 得分为准。

OPD 部分建议写成负结果分析：

- 初版 OPD 因长 CoT chosen 与 synthetic rejected 过多导致明显退化。
- OPD-v2 改成 answer-only 后，退化程度变小，但仍低于 baseline。
- 在当前 0.5B 模型、短答案任务和现有 rollout 质量下，OPD/DPO 的偏好信号不足以替代 Teacher CoT-SFT 的监督信号。

## GitHub 上传注意事项

建议上传：

- `README.md`
- `EXPERIMENT_REPORT.md`
- `.gitignore`
- 两个工程中的 `scripts/`
- 两个工程中的 `configs/`
- 两个工程中的 `run_*.sh` / `run_*.ps1`
- `docs/OFFICIAL_RESULTS.md`
- `submissions/official_scores.csv`
- `submissions/official/*.csv`
- `report/*.md`
- 关键 `run_logs/metrics_*.json`
- 关键 `run_logs/summary.*`

建议不要上传或谨慎上传：

- 明文 API key
- 大模型本体目录 `models/`
- 本地虚拟环境 `.venv-gpu/`
- 离线安装包 `wheels/` 与 `*.whl`
- 训练输出目录 `outputs/`
- 大体积训练 checkpoint
- 大体积 raw generation `*.jsonl`
- 压缩包 `*.zip`, `*.tar.gz`, `*.tgz`
- `__pycache__/`

当前 `.gitignore` 已默认忽略常见缓存、大模型文件、checkpoint、raw generation 和压缩包。提交前建议再次执行敏感信息扫描。

如果课程/赛题数据不允许公开发布，请在上传 GitHub 前额外排除两个工程下的 `data/train*.json`、`data/test.json`、`data/*.jsonl` 等原始或派生数据文件。

## 当前状态

已完成：

- 基础实验代码与主要结果整理。
- 云平台结果包归档。
- Teacher CoT-SFT、CoT-DPO 结果整理。
- OPD 初版与 OPD-v2 实验完成。
- OPD-v2 最新结果同步到本地工程。
- 顶层目录按 `docs/`、`submissions/`、`archives/` 归类。
- 官方线上提交分数已整理到 `docs/OFFICIAL_RESULTS.md` 和 `submissions/official_scores.csv`。
- 最佳官方提交为 `submissions/official/submit_cot_sft_real_teacher_full_sc5.csv`，score = `0.28687500000`。

待后续更新：

- 若获得新的线上评测分数，在本 README、`docs/OFFICIAL_RESULTS.md` 和 `submissions/official_scores.csv` 中同步追加。
- 若继续尝试 teacher short-answer SFT、更强数据增强或更大模型，在对应工程下新增 run logs、metrics 与报告说明。
- GitHub 发布前根据仓库大小决定是否保留 `outputs/` 和历史 `run_logs/` 的大文件。
