#!/bin/bash
# After freeze 2 (configs/pilot_v5/confirm.json) is committed and pushed: confirmation evaluation (confirm5 primary,
# cross5 replication) of every frozen checkpoint, then the Stage 32 donor interventions (receivers = confirm5 windows,
# donors = stat5): 3B S256 / A4 / R7c2 (P0) / B256 seeds 3-5 (Decision E3), then the 1B overlap series (exploratory).
# Every step re-hashes the frozen checkpoints and data. TIME is set from the remaining self-cap at submission.
cd /dataset1/zailong/workspace/LoopRank
TIME=${1:-01:00:00}
scripts/slurm/submit_v5.sh --wait-slot --name confirm-eval --time $TIME -- scripts/v3_chain.py --keep-going \
  "scripts/v5_eval.py --freeze configs/pilot_v5/confirm.json --sets confirm5,cross5 --out confirm" \
  "scripts/v5_mechanism.py donor --skip-done --freeze configs/pilot_v5/confirm.json --out mechanism/donor --models S256-s3=cache/pilot_v4/ckpt/s24/S256-s3/final.pt,A4-s3=cache/pilot_v4/ckpt/s24/A4-s3/final.pt,R7c2-s3=cache/pilot_v5/ckpt/train3b/R7c2-s3/final.pt,B256-s3=cache/pilot_v4/ckpt/s24/B256-s3/final.pt,S256-s4=cache/pilot_v4/ckpt/s24/S256-s4/final.pt,A4-s4=cache/pilot_v4/ckpt/s24/A4-s4/final.pt,R7c2-s4=cache/pilot_v5/ckpt/train3b/R7c2-s4/final.pt,B256-s4=cache/pilot_v4/ckpt/s24/B256-s4/final.pt,S256-s5=cache/pilot_v4/ckpt/s24/S256-s5/final.pt,A4-s5=cache/pilot_v4/ckpt/s24/A4-s5/final.pt,R7c2-s5=cache/pilot_v5/ckpt/train3b/R7c2-s5/final.pt,B256-s5=cache/pilot_v4/ckpt/s24/B256-s5/final.pt" \
  "scripts/v5_mechanism.py donor --skip-done --freeze configs/pilot_v5/confirm.json --out mechanism/donor1b --models S256-s0=cache/pilot_v4/ckpt/s23/S256-s0/final.pt,A4-s0=cache/pilot_v3/ckpt/s18/A4-s0/final.pt,O0-s0=cache/pilot_v5/ckpt/train1b/O0-s0/final.pt,O50-s0=cache/pilot_v5/ckpt/train1b/O50-s0/final.pt,S256-s1=cache/pilot_v4/ckpt/s23/S256-s1/final.pt,A4-s1=cache/pilot_v3/ckpt/s18/A4-s1/final.pt,O0-s1=cache/pilot_v5/ckpt/train1b/O0-s1/final.pt,O50-s1=cache/pilot_v5/ckpt/train1b/O50-s1/final.pt,S256-s2=cache/pilot_v4/ckpt/s23/S256-s2/final.pt,A4-s2=cache/pilot_v3/ckpt/s18/A4-s2/final.pt,O0-s2=cache/pilot_v5/ckpt/train1b/O0-s2/final.pt,O50-s2=cache/pilot_v5/ckpt/train1b/O50-s2/final.pt"
