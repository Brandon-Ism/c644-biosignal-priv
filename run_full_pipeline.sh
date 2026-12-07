#!/usr/bin/env bash
# Full-population pipeline: stages 04-14 in order, fail-fast, one log (see nohup line below).
#
#   BIOSIG_RUN=full      (default) full grids -> *_full dirs; BIOSIG_RUN=check tests on the sample -> *_check
#   BIOSIG_FRESH=1       stages delete their own *_full outputs before writing (rerun without cleanup)
#   BIOSIG_PRUNE=1       (default) delete each *_full intermediate once no later stage needs it
#   START_AT=11_match    resume from a stage; its inputs must still exist (see PRUNE_AFTER)
#   BIOSIG_DRIVER_MEM / BIOSIG_SHUFFLE_PARTITIONS override the per-stage full-run Spark settings
#
# Launch:  nohup ./run_full_pipeline.sh > logs/full_run_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -euo pipefail
export BIOSIG_RUN="${BIOSIG_RUN:-full}"
export BIOSIG_FRESH="${BIOSIG_FRESH:-0}"
BIOSIG_PRUNE="${BIOSIG_PRUNE:-1}"
START_AT="${START_AT:-}"
if [[ "$BIOSIG_RUN" != "full" && "$BIOSIG_RUN" != "check" ]]; then
  echo "BIOSIG_RUN must be full or check; the sample run is never pruned or freshened."; exit 2
fi
SFX="_${BIOSIG_RUN}"
PY=/home/coder/biosig-priv/.venv/bin/python
export PYTHONUNBUFFERED=1
cd /home/coder/biosig-priv
mkdir -p "data/results${SFX}" logs "spark-tmp/${BIOSIG_RUN}"

STAGES="04_cleanse 06_curate 08_enrich 09_split 10_features 11_match 12_controls 13_mllib 14_streaming"

# Intermediates deleted once the LAST stage that reads them has succeeded.
# Final, small outputs (features, match results, controls, mllib, stream) are kept.
declare -A PRUNE_AFTER=(
  [06_curate]="parquet_clean"        # read only by 06
  [08_enrich]="parquet_curated"      # read only by 08
  [09_split]="parquet_enriched"      # read only by 09
  [12_controls]="parquet_split"      # read by 10, 11, 12
)

echo "========== PIPELINE START run=${BIOSIG_RUN} fresh=${BIOSIG_FRESH} prune=${BIOSIG_PRUNE} start_at=${START_AT:-04_cleanse} $(date -Is) =========="
echo "container memory limit: $(( $(cat /sys/fs/cgroup/memory.max) / 1024 / 1024 / 1024 )) GiB"
df -h /home/coder | tail -1
$PY src/biosig_run.py note "pipeline_started=$(date -Is)" "log=${BIOSIG_LOG:-unknown}"

started=0
[[ -z "$START_AT" ]] && started=1
for s in $STAGES; do
  if [[ $started -eq 0 ]]; then
    if [[ "$s" == "$START_AT" ]]; then started=1; else echo "skip ${s} (START_AT=${START_AT})"; continue; fi
  fi
  rm -rf "spark-tmp/${BIOSIG_RUN:?}/"*   # scratch from a crashed earlier attempt
  echo "========== START ${s} $(date -Is) =========="
  $PY src/biosig_run.py exec "${s}" -- $PY "src/${s}.py" || { echo "FAILED at ${s} $(date -Is)"; df -h /home/coder | tail -1; exit 1; }  echo "========== END   ${s} $(date -Is) =========="
  if [[ "$BIOSIG_PRUNE" == "1" && -n "${PRUNE_AFTER[$s]:-}" ]]; then
    for d in ${PRUNE_AFTER[$s]}; do
      before=$(du -sh "data/${d}${SFX}" 2>/dev/null | cut -f1 || true)
      $PY src/biosig_run.py prune "${d}"
      echo "pruned data/${d}${SFX} (${before:-absent})"
    done
  fi
  df -h /home/coder | tail -1
done
rm -rf "spark-tmp/${BIOSIG_RUN:?}/"*

$PY src/biosig_run.py note "pipeline_completed=$(date -Is)"
echo "Results:"; ls -la "data/results${SFX}"
echo "========== PIPELINE COMPLETE $(date -Is) =========="
