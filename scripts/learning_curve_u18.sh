#!/bin/bash
# Learning curve of the reference (S200+Tian32 tangent+confounds, ridge), evaluated on under-18 sessions only
# (subject-grouped CV 5x3): (a) training on under-18 only, (b) the same plus all over-18 ABIDE sessions.
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONWARNINGS=ignore
cd ~/abide-rsfmri-asd; LOG=~/lc_u18.log; A=~/miniconda3/envs/adni3val/bin/python
D1=/data/datasets/vmiguel/abide_ts_v2; D2=/data/datasets/vmiguel/abide2_ts_v2
P1=$HOME/Desktop/ABIDE/participants.tsv; P2=/data/datasets/vmiguel/ABIDE2/participants_merged.tsv
X=/data/datasets/vmiguel/regqc_lists/over18.txt
C="--abide-dir $D1 $D2 --abide-participants $P1 $P2 --cohorts ABIDE-I ABIDE-II --atlas schaefer200tian32 --features tangent+confounds --model logreg --fractions 0.25 0.5 0.75 1.0 --repeats 3 --jobs 3 --threads-per-job 3 --tag u18lc"
S="systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=0 -p CPUQuota=900% nice -n 5"
{
echo "=== (a) under-18 only $(date -u +%H:%M)"
$S $A -u scripts/learning_curve.py $C --exclude-sessions $X 2>&1 | grep -v -E "Parallel|Done|elapsed"
echo "=== (b) under-18 + all over-18 sessions in training $(date -u +%H:%M)"
$S $A -u scripts/learning_curve.py $C --extra-train $X 2>&1 | grep -v -E "Parallel|Done|elapsed"
} > $LOG 2>&1
echo "LC_DONE $(date -u +%H:%M)" >> $LOG
