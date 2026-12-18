#!/bin/bash
# Motion check, under 18: (1) reference without mean FD in the confounds; (2) the same with motion (FD, FD^2)
# regressed out of the connectivity features inside every fold (fdres:); (3) the 4-way+MIL ridge members
# without FD. CV 5x10 + LSO, then external I->II and II->I. Tag u18nofd. Log ~/motion.log.
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONWARNINGS=ignore
cd ~/abide-rsfmri-asd; LOG=~/motion.log; A=~/miniconda3/envs/adni3val/bin/python
D1=/data/datasets/vmiguel/abide_ts_v2; D2=/data/datasets/vmiguel/abide2_ts_v2
F1=/data/datasets/vmiguel/abide_ts_difumo; F2=/data/datasets/vmiguel/abide2_ts_difumo
P1=$HOME/Desktop/ABIDE/participants.tsv; P2=/data/datasets/vmiguel/ABIDE2/participants_merged.tsv
X=/data/datasets/vmiguel/regqc_lists/over18.txt
B="--dataset abide --abide-participants $P1 $P2 --cohorts ABIDE-I ABIDE-II --exclude-sessions $X --task asd_vs_tdc --model logreg --tag u18nofd --threads-per-job 3"
S="systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=0 -p CPUQuota=900% nice -n 5"
run() {
  for k in 1 2 3; do
    echo "=== $* attempt $k $(date -u +%H:%M)"
    $S $A -u scripts/run_experiment.py $B "$@" < /dev/null 2>&1 | grep --line-buffered -E "pooled auc|Error|Traceback"
    [ "${PIPESTATUS[0]}" = 0 ] && return 0
    echo "failed; retry in 5 min"; sleep 300
  done
}
proto() {  # proto <dirs...> -- <args>: CV+LSO, then both external tests
  run "$@" --repeats 10 --leave-scanner-out
  run "$@" --repeats 3 --external-test ABIDE-II
  run "$@" --repeats 3 --external-test ABIDE-I
}
G="--abide-dir $D1 $D2 --atlas schaefer200tian32 --jobs 3"
{
proto $G --features tangent+confoundsnofd
proto $G --features fdres:tangent+confoundsnofd
proto $G --features rtangent+confoundsnofd
proto --abide-dir $D1 $D2 --atlas schaefer400tian32 --jobs 1 --features tangent+confoundsnofd
proto --abide-dir $F1 $F2 --atlas difumo256 --jobs 3 --features tangent+confoundsnofd
O=over18_asd_vs_tdc; R="*_abide_ABIDE-I+ABIDE-II_"
S2=schaefer200tian32_$O; T=tangent-confounds_logreg_bp_u18; N=tangent-confoundsnofd_logreg_bp_u18nofd
echo "### CV 5x10 / LSO: reference, no FD, no FD + fdres"
for f in predictions.csv lso_predictions.csv; do
  $A scripts/ensemble_predictions.py "${R}${S2}_$T" "${R}${S2}_$N" "${R}${S2}_fdres:$N" --file $f 2>&1 | grep -E "^\s+0\."
done
echo "### CV 5x10 / LSO: 4-way+MIL with FD vs without FD"
for f in predictions.csv lso_predictions.csv; do
  $A scripts/ensemble_predictions.py "${R}${S2}_$T" "${R}schaefer400tian32_${O}_tangent-confounds_logreg_bp_u18atl" "${R}difumo256_${O}_tangent-confounds_logreg_bp_u18atl" "${R}${S2}_rtangent-confounds_logreg_bp_u18rt" "${R}${S2}_wbag_milattn_bp_u18milattn" --file $f 2>&1 | grep ENSEMBLE | head -1
  $A scripts/ensemble_predictions.py "${R}${S2}_$N" "${R}schaefer400tian32_${O}_$N" "${R}difumo256_${O}_$N" "${R}${S2}_rtangent-confoundsnofd_logreg_bp_u18nofd" "${R}${S2}_wbag_milattn_bp_u18milattn" --file $f 2>&1 | grep ENSEMBLE | head -1
done
for e in ext-ABIDE-II ext-ABIDE-I; do
  echo "### external $e vs reference: no FD, fdres, 4-way+MIL with FD (fuse 0+3+4+5+6), without FD (fuse 1+7+8+9+6)"
  $A scripts/compare_auc.py "*${e}_${S2}_$T" "*${e}_${S2}_$N" "*${e}_${S2}_fdres:$N" \
    "*${e}_schaefer400tian32_${O}_tangent-confounds_logreg_bp_u18atl" "*${e}_difumo256_${O}_tangent-confounds_logreg_bp_u18atl" \
    "*${e}_${S2}_rtangent-confounds_logreg_bp_u18rt" "*${e}_${S2}_wbag_milattn_bp_u18milattn" \
    "*${e}_schaefer400tian32_${O}_$N" "*${e}_difumo256_${O}_$N" "*${e}_${S2}_rtangent-confoundsnofd_logreg_bp_u18nofd" \
    --fuse 0+3+4+5+6 1+7+8+9+6 2>&1
done
} > $LOG 2>&1
echo "MOTION_DONE $(date -u +%H:%M)" >> $LOG
