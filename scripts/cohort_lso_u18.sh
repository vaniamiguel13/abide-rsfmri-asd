#!/bin/bash
# Leak-free threshold for the external tests: LSO inside ONE cohort (ABIDE I only, ABIDE II only) for the five
# 4-way+MIL members. Only lso_predictions.csv is used (CV 5x1 is a by-product). Tag u18coh.
# Logs ~/coh_*.log, end marker COH_DONE in ~/coh.log. Then: PYTHONPATH=scripts python scripts/external_threshold.py
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=1
cd ~/abide-rsfmri-asd; A=~/miniconda3/envs/adni3val/bin/python; T=~/miniconda3/envs/brainjepa/bin/python;  # T has torch (MIL)
 D=/data/datasets/vmiguel
S="systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=0 -p CPUQuota=900% nice -n 5"
run() {  # run <cohort> <ts suffix> <args...>: one cohort = one ts dir + its participants file
  c=$1; d=$2; shift 2
  if [ $c = ABIDE-I ]; then X="$D/abide_ts_$d --abide-participants $HOME/Desktop/ABIDE/participants.tsv"
  else X="$D/abide2_ts_$d --abide-participants $D/ABIDE2/participants_merged.tsv"; fi
  for k in 1 2 3; do
    echo "=== $c $* attempt $k $(date -u +%H:%M)"
    $S ${PY:-$A} -u scripts/run_experiment.py --dataset abide --abide-dir $X --cohorts $c \
      --exclude-sessions $D/regqc_lists/over18.txt --task asd_vs_tdc --tag u18coh --threads-per-job 3 --repeats 1 \
      --leave-scanner-out "$@" < /dev/null 2>&1 | grep --line-buffered -E "pooled auc|Error|Traceback"
    [ "${PIPESTATUS[0]}" = 0 ] && return 0
    sleep 300
  done
}
both() { run ABIDE-I "$@"; run ABIDE-II "$@"; }
mil() { PY=$T both v2 --atlas schaefer200tian32 --jobs 1 --features wbag --model milattn; }
if [ "$1" = mil ]; then mil > ~/coh_mil.log 2>&1; echo "COH_MIL_DONE $(date -u +%H:%M)" > ~/coh.log; exit; fi  # rerun of the MIL member only
both v2 --atlas schaefer400tian32 --jobs 1 --features tangent+confounds --model logreg > ~/coh_s400.log 2>&1 &
{ both difumo --atlas difumo256 --jobs 3 --features tangent+confounds --model logreg
  both v2 --atlas schaefer200tian32 --jobs 3 --features tangent+confounds --model logreg; } > ~/coh_ridge.log 2>&1 &
{ both v2 --atlas schaefer200tian32 --jobs 3 --features rtangent+confounds --model logreg
  mil; } > ~/coh_rt_mil.log 2>&1 &
wait
echo "COH_DONE $(date -u +%H:%M)" > ~/coh.log
