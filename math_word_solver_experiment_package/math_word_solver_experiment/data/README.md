# Data directory

Place `train.json`, `test.json`, and optionally the official `submit.csv` here.
The course handout points to `https://github.com/AI-FDU/Math_Solver`; the helper script `../download_data.sh` clones that repository and copies the files into this folder.

Do not put `test.json` into any training, validation, CoT-generation, augmentation, DPO, or GRPO step. Only use it in `scripts/infer_submit.py`.
