#!/usr/bin/env bash
# Every experiment, in order. Resumable: re-running skips finished runs, and the s5 prediction is
# written (and committed) only once, before the first s5 run.
#   nohup bash run_all.sh > run_all.log 2>&1 &
#   tail -f run_all.log
set -u
cd "$(dirname "$0")"
PY="${PYTHON:-python}"

"$PY" tests/test_model.py || exit 1
"$PY" sweep.py configs/1_core.yaml
"$PY" sweep.py configs/2_seeds.yaml

if [ ! -f predictions/s5.json ]; then
    "$PY" predict.py || exit 1
    git add predictions/s5.json
    git commit -m "Pre-registered s5 divergence predictions (written before any s5 run)" -- predictions/s5.json \
        || echo "[warn] could not commit predictions/s5.json: commit it by hand before reading s5 results"
fi
"$PY" sweep.py configs/3_predict.yaml
"$PY" predict.py --check
"$PY" analyze.py
echo "[all done] $(date)"
