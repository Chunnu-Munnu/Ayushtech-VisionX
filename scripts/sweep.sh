#!/usr/bin/env bash
# Detached improvement sweep: variants on dev, pick the best by a fixed rule, run it once on test.
cd "$(dirname "$0")/.."
export PRAMANA_GGUF_PATH="${PRAMANA_GGUF_PATH:-../downloads/models/AyurParam-Q4_K_M.gguf}"
export PYTHONUTF8=1 PRAMANA_THREADS=4 PRAMANA_MIN_FREE_GB=1.0 HF_HUB_DISABLE_PROGRESS_BARS=1
PY=../.venv/Scripts/python.exe; S=eval/results/SWEEP_STATUS.txt; R=eval/results
log(){ echo "$(date '+%F %T') $*" >> $S; }
step(){ log "START $*"; "$PY" -X utf8 "$@" || log "FAILED $*"; }
seed(){  # copy planner/HyDE (and hits if same k) and baseline records from the base run
  "$PY" -X utf8 - "$1" "$2" "$3" <<'PY'
import json, sys
src, tag, keep_hits = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
out = open(f"eval/results/stage_{tag}.jsonl", "w", encoding="utf-8")
for line in open(f"eval/results/stage_{src}.jsonl", encoding="utf-8"):
    r = json.loads(line); keep = {"id": r["id"]}
    for k in ("query", "planner_terms", "hyde", "t_plan", "t_hyde", "baseline") + (("hits", "t_retrieve") if keep_hits else ()):
        if k in r: keep[k] = r[k]
    if len(keep) > 1: out.write(json.dumps(keep, ensure_ascii=False) + "\n")
PY
}
run(){  # name set k kgen nb
  local name=$1 set=$2; export PRAMANA_K=$3 PRAMANA_KGEN=$4 PRAMANA_NEIGHBORS=$5
  local tag=${set}_$name
  rm -f $R/stage_$tag.jsonl $R/generation_$tag.jsonl $R/safety_e2e_$tag.jsonl
  seed $set $tag $([ "$3" = 5 ] && echo 1 || echo 0)
  [ "$3" = 5 ] || step scripts/run_eval_staged.py retrieve --set $set --tag $tag
  step scripts/run_eval_staged.py generate --set $set --tag $tag --no-baseline
  step scripts/run_eval_staged.py verify --set $set --tag $tag
  step scripts/run_eval.py judge --tag $tag
  step scripts/run_eval.py summary --tag $tag
}
log "SWEEP BEGIN"
run kgen5 dev 5 5 0
run nb    dev 5 4 1
run k8    dev 8 6 0
run k8nb  dev 8 6 1
# selection rule (fixed in advance): among variants whose dev judge precision is >= base - 0.05 and whose
# unanswerable-abstention is >= base, pick the highest dev answer rate; ties -> fewer passages
"$PY" -X utf8 - <<'PY' > $R/SWEEP_CHOICE.txt
import json
R = "eval/results"
cfg = {"base": (5, 4, 0), "kgen5": (5, 5, 0), "nb": (5, 4, 1), "k8": (8, 6, 0), "k8nb": (8, 6, 1)}
rows = {}
for n in cfg:
    try: s = json.load(open(f"{R}/summary_{'dev' if n == 'base' else 'dev_' + n}.json", encoding="utf-8"))
    except Exception: continue
    rows[n] = (s["answer_rate_answerable"], s["independent_judge"]["entailed_ge_0_5"], s["abstention_rate_unanswerable"])
    print(n, cfg[n], "answer", rows[n][0], "judge", rows[n][1], "abstain_unans", rows[n][2])
b = rows["base"]
ok = [n for n, r in rows.items() if r[1] >= b[1] - 0.05 and r[2] >= b[2]]
best = max(ok, key=lambda n: (rows[n][0], -sum(cfg[n][:2])))
print("CHOSEN", best, *cfg[best])
PY
read _ best k kg nb < <(grep CHOSEN $R/SWEEP_CHOICE.txt)
log "CHOSEN $best k=$k kgen=$kg nb=$nb"
if [ "$best" != base ]; then run $best test $k $kg $nb; fi
log "SWEEP_DONE"
step -m pytest -q; log "ALL_SWEEP_DONE"
