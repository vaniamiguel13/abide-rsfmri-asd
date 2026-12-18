#!/bin/bash
# Clean-label training (scripts/clean_labels.py); waits for the motion check to free memory.
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONWARNINGS=ignore
cd ~/abide-rsfmri-asd
until grep -q MOTION_DONE ~/motion.log 2>/dev/null; do sleep 300; done
mkdir -p reports/clean_labels
systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=0 -p CPUQuota=900% nice -n 5 \
  ~/miniconda3/envs/adni3val/bin/python -u scripts/clean_labels.py --repeats 2 --jobs 3 --threads-per-job 3 2>&1 \
  | grep -v -E "Parallel|Done|elapsed" > reports/clean_labels/summary.txt
echo "CLEAN_DONE $(date -u +%H:%M)" >> reports/clean_labels/summary.txt
