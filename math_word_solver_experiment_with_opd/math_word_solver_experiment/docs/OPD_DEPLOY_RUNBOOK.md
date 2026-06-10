# OPD 部署与运行说明

## 已补齐内容

- 已放入 `data/train.json`、`data/test.json` 和官方 baseline 提交模板。
- 已放入本地模型目录 `models/Qwen2.5-0.5B-Instruct`，Windows 本地运行优先使用该目录。
- 已补齐通用训练脚本、teacher healthcheck、无表头提交、metrics JSON、Windows PowerShell 入口。
- OPD 流程输出统一为 `report/OPD_summary.md`，避免中文路径在 Linux/Windows 间出现编码问题。

## GPU 区推荐顺序

```bash
cd /mnt/workspace
pip install -r requirements.txt

# 如使用 teacher
source set_teacher_env.sh
export AIGW_API_KEY="你的 key"
python scripts/teacher_healthcheck.py

# 先得到起点 adapter
bash run_answer_sft.sh

# 再跑 OPD。无 teacher 的可复现版本：
START_ADAPTER=outputs/sft_answer/final_adapter \
PROMPT_MODE=answer \
OPD_SAMPLES=4 \
OPD_ITER=1 \
TEACHER_MODE=none \
ALLOW_GOLD_FALLBACK=1 \
bash run_opd.sh
```

如接入 teacher 纠错：

```bash
source set_teacher_env.sh
export AIGW_API_KEY="你的 key"

START_ADAPTER=outputs/sft_answer/final_adapter \
PROMPT_MODE=answer \
OPD_SAMPLES=4 \
OPD_ITER=1 \
TEACHER_MODE=api \
ALLOW_GOLD_FALLBACK=1 \
bash run_opd.sh
```

快速 smoke test：

```bash
START_ADAPTER=outputs/sft_answer/final_adapter \
PROMPT_MODE=answer \
OPD_SAMPLES=2 \
OPD_LIMIT=100 \
VALID_LIMIT=20 \
OPD_ITER=1 \
SKIP_FINAL_TEST=1 \
bash run_opd.sh
```

## Windows 本地 5060 smoke test

```powershell
cd D:\2026AritificialIntelligence\Final\math_word_solver_experiment_with_opd\math_word_solver_experiment
.\setup_local_gpu.ps1

# 先训练一个很小的 Answer SFT 起点 adapter
.\run_answer_sft_local_gpu.ps1 -SmokeTest -SkipInference -Epochs 1 -MaxLength 256 -GradAccum 8

# 再跑 OPD 小样本闭环
.\run_opd.ps1 -StartAdapter outputs\sft_answer_local_smoke\final_adapter -PromptMode answer -Samples 2 -Limit 20 -ValidLimit 5 -SkipFinalTest
```

## 关键输出

- `data/opd_rollouts_iter1.jsonl`：学生模型 on-policy 采样结果。
- `data/opd_pairs_iter1.jsonl`：DPO 偏好对。
- `run_logs/opd_iter1_stats.json`：pass@k、pair yield、chosen/rejected 来源统计。
- `outputs/opd_dpo_iter1/final_adapter`：OPD-DPO 后 adapter。
- `run_logs/metrics_before_opd.json` 和 `run_logs/metrics_opd_iter1.json`：OPD 前后验证集指标。
- `submit_opd_iter1.csv`：正式测试集提交文件。
- `report/OPD_summary.md`：可直接放进实验报告的 OPD 小结。
