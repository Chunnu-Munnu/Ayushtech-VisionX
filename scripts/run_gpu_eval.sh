#!/usr/bin/env bash
# Full GPU evaluation, detached. Progress in eval/results/RUN_STATUS.txt, log in ../eval_gpu.log
cd "$(dirname "$0")/.."
export PRAMANA_GGUF_PATH="${PRAMANA_GGUF_PATH:-../downloads/models/AyurParam-Q4_K_M.gguf}"
export PYTHONUTF8=1 PRAMANA_THREADS=4 PRAMANA_MIN_FREE_GB=1.0 HF_HUB_DISABLE_PROGRESS_BARS=1
PY=../.venv/Scripts/python.exe
S=eval/results/RUN_STATUS.txt
step(){ echo "$(date '+%F %T') START $*" >> $S; "$PY" -X utf8 "$@" || echo "$(date '+%F %T') FAILED $*" >> $S; }
echo "$(date '+%F %T') RUN BEGIN" > $S
for s in dev test; do
  step scripts/run_eval.py retrieval --set $s
  step scripts/run_eval.py safety --set $s
done
for s in dev test; do
  for stage in plan retrieve generate; do step scripts/run_eval_staged.py $stage --set $s --tag $s; done
  rm -f eval/results/generation_$s.jsonl eval/results/safety_e2e_$s.jsonl
  step scripts/run_eval_staged.py verify --set $s --tag $s
done
for s in dev test; do step scripts/run_eval.py judge --tag $s; step scripts/run_eval.py summary --tag $s; done
echo "$(date '+%F %T') ALL_DONE" >> $S
