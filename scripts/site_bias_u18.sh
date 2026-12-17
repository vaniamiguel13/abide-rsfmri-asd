#!/bin/bash
# Site-shortcut diagnostic (scripts/site_bias.py); waits for the learning curves to free memory.
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONWARNINGS=ignore
cd ~/abide-rsfmri-asd
until grep -q LC_DONE ~/lc_u18.log 2>/dev/null; do sleep 300; done
mkdir -p reports/site_bias
systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=0 -p CPUQuota=900% nice -n 5 \
  ~/miniconda3/envs/adni3val/bin/python -u scripts/site_bias.py --repeats 2 --jobs 3 --threads-per-job 3 2>&1 \
  | grep -v -E "Parallel|Done|elapsed" > reports/site_bias/summary.txt
echo "BIAS_DONE $(date -u +%H:%M)" >> reports/site_bias/summary.txt
