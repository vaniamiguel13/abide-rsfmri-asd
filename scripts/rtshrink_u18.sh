#!/bin/bash
# Shrunk site re-centring (rtangent<lam>: site mean pulled toward the global training mean, w = n/(n+lam)),
# S200+Tian32, ridge + confounds, under 18. lam 20 (pre-set), 10, 30 on CV 5x10 + LSO; lam* = best per-site
# LSO among them, then external I->II and II->I for lam* only. Then the OAS partial-correlation view on
# S400+Tian32 (pcorroas), same protocol. Log ~/rtshrink.log.
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONWARNINGS=ignore
cd ~/abide-rsfmri-asd; LOG=~/rtshrink.log; A=~/miniconda3/envs/adni3val/bin/python
D1=/data/datasets/vmiguel/abide_ts_v2; D2=/data/datasets/vmiguel/abide2_ts_v2
P1=$HOME/Desktop/ABIDE/participants.tsv; P2=/data/datasets/vmiguel/ABIDE2/participants_merged.tsv
X=/data/datasets/vmiguel/regqc_lists/over18.txt
B="--dataset abide --abide-dir $D1 $D2 --abide-participants $P1 $P2 --cohorts ABIDE-I ABIDE-II --exclude-sessions $X --task asd_vs_tdc --model logreg --threads-per-job 3"
S="systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=0 -p CPUQuota=900% nice -n 5"
run() {
  for k in 1 2 3; do
    echo "=== $* attempt $k $(date -u +%H:%M)"
    $S $A -u scripts/run_experiment.py $B "$@" < /dev/null 2>&1 | grep --line-buffered -E "pooled auc|Error|Traceback"
    [ "${PIPESTATUS[0]}" = 0 ] && return 0
    echo "failed; retry in 5 min"; sleep 300
  done
}
O2=schaefer200tian32_over18_asd_vs_tdc; O4=schaefer400tian32_over18_asd_vs_tdc; R="*_abide_ABIDE-I+ABIDE-II_"
REF=tangent-confounds_logreg_bp_u18; RT=rtangent-confounds_logreg_bp_u18rt
{
G2="--atlas schaefer200tian32 --tag u18rs --jobs 3"
for L in 20 10 30; do run $G2 --features rtangent$L+confounds --repeats 10 --leave-scanner-out; done
echo "### CV 5x10 / LSO: reference, rtangent, rtangent20/10/30 (+ ensembles of all)"
args=("${R}${O2}_$REF" "${R}${O2}_$RT"); for L in 20 10 30; do args+=("${R}${O2}_rtangent$L-confounds_logreg_bp_u18rs"); done
$A scripts/ensemble_predictions.py "${args[@]}" --file predictions.csv 2>&1 | grep -E "^\s+0\."
$A scripts/ensemble_predictions.py "${args[@]}" --file lso_predictions.csv 2>&1 | grep -E "^\s+0\." | tee /tmp/vm_rs_lso.txt
LS=$(grep -E "rtangent[0-9]+-" /tmp/vm_rs_lso.txt | sort -k6,6nr | head -1 | grep -oE "rtangent[0-9]+" | tr -dc 0-9)
echo "### lam* by per-site LSO = $LS"
run $G2 --features rtangent$LS+confounds --repeats 3 --external-test ABIDE-II
run $G2 --features rtangent$LS+confounds --repeats 3 --external-test ABIDE-I
for e in ext-ABIDE-II ext-ABIDE-I; do
  echo "### external $e, paired vs reference: rtangent, rtangent$LS, ref+rtangent, ref+rtangent$LS"
  $A scripts/compare_auc.py "*${e}_${O2}_$REF" "*${e}_${O2}_$RT" "*${e}_${O2}_rtangent$LS-confounds_logreg_bp_u18rs" --fuse 0+1 0+2 2>&1
done
echo "RTSHRINK_DONE $(date -u +%H:%M)"
G4="--atlas schaefer400tian32 --tag u18pc --jobs 2"
run $G4 --features pcorroas+confounds --repeats 10 --leave-scanner-out
run $G4 --features pcorroas+confounds --repeats 3 --external-test ABIDE-II
run $G4 --features pcorroas+confounds --repeats 3 --external-test ABIDE-I
S4T=tangent-confounds_logreg_bp_u18atl; PC=pcorroas-confounds_logreg_bp_u18pc
echo "### CV 5x10 / LSO: S200 reference, S400 tangent, S400 pcorroas (+ ensembles)"
for f in predictions.csv lso_predictions.csv; do
  $A scripts/ensemble_predictions.py "${R}${O2}_$REF" "${R}${O4}_$S4T" "${R}${O4}_$PC" --file $f 2>&1 | grep -E "^\s+0\."
done
for e in ext-ABIDE-II ext-ABIDE-I; do
  echo "### external $e, paired vs S200 reference (fusions 0+2, 0+1+2)"
  $A scripts/compare_auc.py "*${e}_${O2}_$REF" "*${e}_${O4}_$S4T" "*${e}_${O4}_$PC" --fuse 0+2 0+1+2 2>&1
done
} > $LOG 2>&1
echo "PCORR_DONE $(date -u +%H:%M)" >> $LOG
