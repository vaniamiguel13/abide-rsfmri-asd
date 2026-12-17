#!/bin/bash
# Prototype: light Brain Network Transformer on the S200+Tian32 tangent matrix (+ confounds), on GPU 1
# (GPU 1). Four models, smoke protocol CV 5x2 + leave-site-out:
#   bnt       flattened node readout, full batch, site-balanced ERM
#   bntvrex   same + V-REx across sites (beta 10)
#   bnt2      gated-attention readout, site-balanced minibatches, DropEdge 0.1
#   bnt2vrex  same + V-REx (beta 10)
# The tangent features of each fold are computed once (by the first model) and cached for the others.
# Compared with the ridge reference on the same 2 CV repeats (u18r2) and the same 28 LSO folds (u18).
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}  # GPU 0 is used by others
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONWARNINGS=ignore
export ABIDEFC_FEATURE_CACHE=/data/datasets/vmiguel/feature_cache/u18_s200tian32_tangent-confounds
cd ~/abide-rsfmri-asd; LOG=~/bnt.log; B=~/miniconda3/envs/brainjepa/bin/python; A=~/miniconda3/envs/adni3val/bin/python
D1=/data/datasets/vmiguel/abide_ts_v2; D2=/data/datasets/vmiguel/abide2_ts_v2
P1=$HOME/Desktop/ABIDE/participants.tsv; P2=/data/datasets/vmiguel/ABIDE2/participants_merged.tsv
X=/data/datasets/vmiguel/regqc_lists/over18.txt
C="--dataset abide --abide-dir $D1 $D2 --abide-participants $P1 $P2 --cohorts ABIDE-I ABIDE-II --atlas schaefer200tian32 --exclude-sessions $X --task asd_vs_tdc --features tangent+confounds --threads-per-job 3 --jobs 4"
S="systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 -p CPUQuota=1200% nice -n 5"
run() {
  for k in 1 2 3; do
    echo "=== $* attempt $k $(date -u +%H:%M)"
    $S $B -u scripts/run_experiment.py $C "$@" < /dev/null 2>&1 | grep --line-buffered -E "pooled auc|Error|Traceback"
    [ "${PIPESTATUS[0]}" = 0 ] && return 0
    echo "failed; retry in 5 min"; sleep 300
  done
}
{
for m in bnt bntvrex bnt2 bnt2vrex; do run --model $m --tag u18$m --repeats 2 --leave-scanner-out; done
O=schaefer200tian32_over18_asd_vs_tdc_tangent-confounds; R="*_abide_ABIDE-I+ABIDE-II_${O}"
echo "### CV 5x2: ridge (u18r2), bnt, bntvrex, bnt2, bnt2vrex"
$A scripts/ensemble_predictions.py "${R}_logreg_bp_u18r2" "${R}_bnt_bp_u18bnt" "${R}_bntvrex_bp_u18bntvrex" "${R}_bnt2_bp_u18bnt2" "${R}_bnt2vrex_bp_u18bnt2vrex" --file predictions.csv 2>&1 | grep -E "^\s+0\."
echo "### LSO: ridge (u18), bnt, bntvrex, bnt2, bnt2vrex"
$A scripts/ensemble_predictions.py "${R}_logreg_bp_u18" "${R}_bnt_bp_u18bnt" "${R}_bntvrex_bp_u18bntvrex" "${R}_bnt2_bp_u18bnt2" "${R}_bnt2vrex_bp_u18bnt2vrex" --file lso_predictions.csv 2>&1 | grep -E "^\s+0\."
} > $LOG 2>&1
echo "BNT_DONE $(date -u +%H:%M)" >> $LOG
