#!/bin/bash
# Linear logistic regression with V-REx across sites (logregvrex1/10/100 = beta 1, 10, 100), site one-hot
# confounds dropped, C chosen as for the ridge; full batch on GPU 1. Smoke protocol CV 5x2 + LSO, features from the
# BNT run cache. Compared with the ridge on the same 2 CV repeats (u18r2), the ridge LSO (u18) and logregsw (u18sw).
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}  # GPU 0 is used by others
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONWARNINGS=ignore
export ABIDEFC_FEATURE_CACHE=/data/datasets/vmiguel/feature_cache/u18_s200tian32_tangent-confounds
cd ~/abide-rsfmri-asd; LOG=~/logregvrex.log; B=~/miniconda3/envs/brainjepa/bin/python; A=~/miniconda3/envs/adni3val/bin/python
D1=/data/datasets/vmiguel/abide_ts_v2; D2=/data/datasets/vmiguel/abide2_ts_v2
P1=$HOME/Desktop/ABIDE/participants.tsv; P2=/data/datasets/vmiguel/ABIDE2/participants_merged.tsv
X=/data/datasets/vmiguel/regqc_lists/over18.txt
C="--dataset abide --abide-dir $D1 $D2 --abide-participants $P1 $P2 --cohorts ABIDE-I ABIDE-II --atlas schaefer200tian32 --exclude-sessions $X --task asd_vs_tdc --features tangent+confounds --threads-per-job 3 --jobs 3"
S="systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -p CPUQuota=900% nice -n 5"
run() {
  for k in 1 2 3; do
    echo "=== $* attempt $k $(date -u +%H:%M)"
    $S $B -u scripts/run_experiment.py $C "$@" < /dev/null 2>&1 | grep --line-buffered -E "pooled auc|Error|Traceback"
    [ "${PIPESTATUS[0]}" = 0 ] && return 0
    echo "failed; retry in 5 min"; sleep 300
  done
}
{
for m in logregvrex1 logregvrex10 logregvrex100; do run --model $m --tag u18$m --repeats 2 --leave-scanner-out; done
O=schaefer200tian32_over18_asd_vs_tdc_tangent-confounds; R="*_abide_ABIDE-I+ABIDE-II_${O}"
echo "### CV 5x2: ridge (u18r2), logregvrex 1, 10, 100"
$A scripts/ensemble_predictions.py "${R}_logreg_bp_u18r2" "${R}_logregvrex1_bp_u18logregvrex1" "${R}_logregvrex10_bp_u18logregvrex10" "${R}_logregvrex100_bp_u18logregvrex100" --file predictions.csv 2>&1 | grep -E "^\s+0\."
echo "### LSO: ridge (u18), logregsw (u18sw), logregvrex 1, 10, 100"
$A scripts/ensemble_predictions.py "${R}_logreg_bp_u18" "${R}_logregsw_bp_u18sw" "${R}_logregvrex1_bp_u18logregvrex1" "${R}_logregvrex10_bp_u18logregvrex10" "${R}_logregvrex100_bp_u18logregvrex100" --file lso_predictions.csv 2>&1 | grep -E "^\s+0\."
} > $LOG 2>&1
echo "LOGREGVREX_DONE $(date -u +%H:%M)" >> $LOG
