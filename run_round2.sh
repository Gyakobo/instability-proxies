#!/usr/bin/env bash
# Round 2 (238 runs, about 35 GPU-hours), in order of importance. Resumable: re-running skips
# finished runs. The s5 follow-up predictions were committed before any of these runs.
#   nohup bash run_round2.sh > run_round2.log 2>&1 &
#   tail -f run_round2.log
set -u
cd "$(dirname "$0")"
PY="${PYTHON:-python}"

[ -f predictions/s5_followup.json ] || { echo "predictions/s5_followup.json missing: stop"; exit 1; }
"$PY" tests/test_model.py || exit 1
"$PY" sweep.py configs/4_s5_followup.yaml
"$PY" early_warning.py --check
"$PY" sweep.py configs/5_seeds_small.yaml
"$PY" sweep.py configs/6_warmup.yaml
"$PY" sweep.py configs/7_weight_decay.yaml
"$PY" sweep.py configs/8_softcap.yaml
"$PY" early_warning.py --check
"$PY" early_warning.py --table
"$PY" analyze.py
echo "[round 2 done] $(date)"
