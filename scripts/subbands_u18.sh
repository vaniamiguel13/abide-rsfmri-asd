#!/bin/bash
# Sub-band tangent views (slow-5 0.01-0.027 Hz, slow-4 0.027-0.073 Hz) as separate fusion candidates, ridge
# (logreg) + confounds, S200+Tian32, under 18. Same protocol as the reference: CV 5x10 + leave-site-out, then
# external I->II and II->I. Compared with the full-band reference (u18) and fused with it.
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONWARNINGS=ignore
cd ~/abide-rsfmri-asd; LOG=~/subbands.log; A=~/miniconda3/envs/adni3val/bin/python
D1=/data/datasets/vmiguel/abide_ts_v2; D2=/data/datasets/vmiguel/abide2_ts_v2
P1=$HOME/Desktop/ABIDE/participants.tsv; P2=/data/datasets/vmiguel/ABIDE2/participants_merged.tsv
X=/data/datasets/vmiguel/regqc_lists/over18.txt
C="--dataset abide --abide-dir $D1 $D2 --abide-participants $P1 $P2 --cohorts ABIDE-I ABIDE-II --atlas schaefer200tian32 --exclude-sessions $X --task asd_vs_tdc --model logreg --tag u18sb --threads-per-job 3 --jobs 3"
S="systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 -p CPUQuota=900% nice -n 5"
run() {
  for k in 1 2 3; do
    echo "=== $* attempt $k $(date -u +%H:%M)"
    $S $A -u scripts/run_experiment.py $C "$@" < /dev/null 2>&1 | grep --line-buffered -E "pooled auc|Error|Traceback"
    [ "${PIPESTATUS[0]}" = 0 ] && return 0
    echo "failed; retry in 5 min"; sleep 300
  done
}
{
for f in tangent_s4+confounds tangent_s5+confounds; do
  run --features $f --repeats 10 --leave-scanner-out
  run --features $f --repeats 10 --external-test ABIDE-II
  run --features $f --repeats 10 --external-test ABIDE-I
done
O=schaefer200tian32_over18_asd_vs_tdc; R="*_abide_ABIDE-I+ABIDE-II_${O}"
REF=tangent-confounds_logreg_bp_u18; S4=tangent_s4-confounds_logreg_bp_u18sb; S5=tangent_s5-confounds_logreg_bp_u18sb
echo "### CV 5x10 and LSO: reference, s4, s5 (+ ensembles)"
for f in predictions.csv lso_predictions.csv; do
  $A scripts/ensemble_predictions.py "${R}_$REF" "${R}_$S4" "${R}_$S5" --file $f 2>&1 | grep -E "^\s+0\."
done
for e in ext-ABIDE-II ext-ABIDE-I; do
  echo "### external $e, paired vs reference (fusions 0+1, 0+2, 0+1+2)"
  $A scripts/compare_auc.py "*${e}_${O}_$REF" "*${e}_${O}_$S4" "*${e}_${O}_$S5" --fuse 0+1 0+2 0+1+2 2>&1
done
} > $LOG 2>&1
echo "SUBBANDS_DONE $(date -u +%H:%M)" >> $LOG
