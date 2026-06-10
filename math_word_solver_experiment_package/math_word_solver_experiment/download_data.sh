#!/usr/bin/env bash
set -euo pipefail
mkdir -p data external
if [ ! -d external/Math_Solver ]; then
  git clone https://github.com/AI-FDU/Math_Solver.git external/Math_Solver
fi
cp external/Math_Solver/train.json data/train.json
cp external/Math_Solver/test.json data/test.json
cp external/Math_Solver/submit.csv data/official_baseline_submit.csv
printf 'Copied train.json, test.json and submit template to data/\n'
