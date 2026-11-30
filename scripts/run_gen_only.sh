#!/usr/bin/env bash
# Generation part of run_all_eval.sh (retrieval and gate-only safety already done).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PRAMANA_THREADS=${PRAMANA_THREADS:-3}
for s in dev test; do
  for stage in plan retrieve generate; do
    $PY -X utf8 scripts/run_eval_staged.py $stage --set $s --tag $s
  done
  rm -f eval/results/generation_$s.jsonl eval/results/safety_e2e_$s.jsonl
  $PY -X utf8 scripts/run_eval_staged.py verify --set $s --tag $s
done
$PY -X utf8 scripts/run_eval.py judge --tag dev
$PY -X utf8 scripts/run_eval.py judge --tag test
$PY -X utf8 scripts/run_eval.py summary --tag dev
$PY -X utf8 scripts/run_eval.py summary --tag test
echo ALL_DONE
