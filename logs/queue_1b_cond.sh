#!/bin/bash
cd /dataset1/zailong/workspace/LoopRank
scripts/slurm/submit_v5.sh --wait-slot --name 1b-C1 --time 02:30:00 -- scripts/v3_chain.py --keep-going   "scripts/v5_mechanism.py probe --skip-done --out mechanism/probe --models S256-s3=cache/pilot_v4/ckpt/s24/S256-s3/final.pt"   "scripts/v5_train.py --skip-done --continue-on-error configs/pilot_v5/runs/train1b/R7c2-s1.json configs/pilot_v5/runs/train1b/R5-s1.json configs/pilot_v5/runs/train1b/HA-lc-s1.json" || exit 1
scripts/slurm/submit_v5.sh --wait-slot --name 1b-C2 --time 01:50:00 -- scripts/v5_train.py --skip-done --continue-on-error configs/pilot_v5/runs/train1b/R7c2-s2.json configs/pilot_v5/runs/train1b/R5-s2.json configs/pilot_v5/runs/train1b/HA-lc-s2.json || exit 1
echo QUEUE_DONE
