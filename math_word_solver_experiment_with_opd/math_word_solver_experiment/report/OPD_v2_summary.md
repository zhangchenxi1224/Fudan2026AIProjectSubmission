# OPD-v2 Answer-Only Summary

Selected tag: `baseline_sft`
Selected adapter: `outputs/sft_answer/final_adapter`
Reason: baseline_fallback

| tag | accuracy | dirty_rate | avg_len | adapter |
|---|---:|---:|---:|---|
| `opd_v2_short_real_b005_lr2e6` | 0.311927 | 0.9641 | 42.4 | `outputs/opd_v2_short_real_b005_lr2e6_repair/final_adapter` |
| `opd_v2_short_real_b010_lr2e6` | 0.301918 | 0.9591 | 42.4 | `outputs/opd_v2_short_real_b010_lr2e6_repair/final_adapter` |
| `opd_v2_short_real_syn800_b010_lr2e6` | 0.299416 | 0.9475 | 45.9 | `outputs/opd_v2_short_real_syn800_b010_lr2e6_repair/final_adapter` |
| `opd_v2_short_real_b010_lr1e6` | 0.297748 | 0.9658 | 40.8 | `outputs/opd_v2_short_real_b010_lr1e6_repair/final_adapter` |

Baseline threshold: 0.337781
Best v2 accuracy: 0.311927
