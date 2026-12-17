#!/bin/bash
# Learned per-session weights (logreglw), S200+Tian32 tangent+confounds, under 18: CV 5x10 + LSO, then
# external I->II and II->I; compared with the ridge reference and fused with the 4-way+MIL. Post hoc view.
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONWARNINGS=ignore
cd ~/abide-rsfmri-asd; LOG=~/lw.log; A=~/miniconda3/envs/adni3val/bin/python
D1=/data/datasets/vmiguel/abide_ts_v2; D2=/data/datasets/vmiguel/abide2_ts_v2
P1=$HOME/Desktop/ABIDE/participants.tsv; P2=/data/datasets/vmiguel/ABIDE2/participants_merged.tsv
X=/data/datasets/vmiguel/regqc_lists/over18.txt
C="--dataset abide --abide-dir $D1 $D2 --abide-participants $P1 $P2 --cohorts ABIDE-I ABIDE-II --atlas schaefer200tian32 --exclude-sessions $X --task asd_vs_tdc --features tangent+confounds --model logreglw --tag u18lw --threads-per-job 3 --jobs 3"
S="systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=0 -p CPUQuota=900% nice -n 5"
run() {
  for k in 1 2 3; do
    echo "=== $* attempt $k $(date -u +%H:%M)"
    $S $A -u scripts/run_experiment.py $C "$@" < /dev/null 2>&1 | grep --line-buffered -E "pooled auc|Error|Traceback"
    [ "${PIPESTATUS[0]}" = 0 ] && return 0
    echo "failed; retry in 5 min"; sleep 300
  done
}
O=schaefer200tian32_over18_asd_vs_tdc; R="*_abide_ABIDE-I+ABIDE-II_${O}"
REF=tangent-confounds_logreg_bp_u18; LW=tangent-confounds_logreglw_bp_u18lw
{
run --repeats 10 --leave-scanner-out
run --repeats 3 --external-test ABIDE-II
run --repeats 3 --external-test ABIDE-I
echo "### CV 5x10 / LSO: reference vs learned weights"
for f in predictions.csv lso_predictions.csv; do
  $A scripts/ensemble_predictions.py "${R}_$REF" "${R}_$LW" --file $f 2>&1 | grep -E "^\s+0\."
done
for e in ext-ABIDE-II ext-ABIDE-I; do
  echo "### external $e: reference, learned weights, 4-way+MIL, 4-way+MIL with learned weights in place of the reference"
  $A scripts/compare_auc.py "*${e}_${O}_$REF" "*${e}_${O}_$LW" "*${e}_schaefer400tian32_over18_asd_vs_tdc_tangent-confounds_logreg_bp_u18atl" \
    "*${e}_difumo256_over18_asd_vs_tdc_tangent-confounds_logreg_bp_u18atl" "*${e}_${O}_rtangent-confounds_logreg_bp_u18rt" \
    "*${e}_${O}_wbag_milattn_bp_u18milattn" --fuse 0+2+3+4+5 1+2+3+4+5 2>&1
done
} > $LOG 2>&1
echo "LW_DONE $(date -u +%H:%M)" >> $LOG
