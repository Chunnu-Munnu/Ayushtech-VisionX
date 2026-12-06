#!/usr/bin/env bash
cd "$(dirname "$0")/.."
export PRAMANA_GGUF_PATH="${PRAMANA_GGUF_PATH:-../downloads/models/AyurParam-Q4_K_M.gguf}"
export PYTHONUTF8=1 PRAMANA_THREADS=4 PRAMANA_MIN_FREE_GB=1.0 HF_HUB_DISABLE_PROGRESS_BARS=1
PY=../.venv/Scripts/python.exe; S=eval/results/RUN_STATUS.txt
mkdir -p eval/results/v1_single_nli; cp eval/results/summary_*.json eval/results/judge_*.json eval/results/generation_*.jsonl eval/results/v1_single_nli/
step(){ echo "$(date '+%F %T') START $*" >> $S; "$PY" -X utf8 "$@" || echo "$(date '+%F %T') FAILED $*" >> $S; }
echo "$(date '+%F %T') RERUN BEGIN (two-model verifier)" >> $S
for s in dev test; do rm -f eval/results/generation_$s.jsonl eval/results/safety_e2e_$s.jsonl; step scripts/run_eval_staged.py verify --set $s --tag $s; done
for s in dev test; do step scripts/run_eval.py judge --tag $s; step scripts/run_eval.py summary --tag $s; done
step -m pytest -q
echo "$(date '+%F %T') ALL_DONE2" >> $S
