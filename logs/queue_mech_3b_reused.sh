#!/bin/bash
# Stage 32 probes on the reused v4 Stage-24 3B finals (PLAN R5b: seed 3 all stages, seeds 4-5 b,y2,x2,h4; P6 for all)
cd /dataset1/zailong/workspace/LoopRank
scripts/slurm/submit_v5.sh --wait-slot --name mech-3b-r --time 01:00:00 -- scripts/v3_chain.py --keep-going \
  "scripts/v5_mechanism.py probe --skip-done --out mechanism/probe --models S256-s3=cache/pilot_v4/ckpt/s24/S256-s3/final.pt,A4-s3=cache/pilot_v4/ckpt/s24/A4-s3/final.pt,B256-s3=cache/pilot_v4/ckpt/s24/B256-s3/final.pt" \
  "scripts/v5_mechanism.py probe --skip-done --stages b,y2,x2,h4 --out mechanism/probe --models S256-s4=cache/pilot_v4/ckpt/s24/S256-s4/final.pt,S256-s5=cache/pilot_v4/ckpt/s24/S256-s5/final.pt,A4-s4=cache/pilot_v4/ckpt/s24/A4-s4/final.pt,A4-s5=cache/pilot_v4/ckpt/s24/A4-s5/final.pt,B256-s4=cache/pilot_v4/ckpt/s24/B256-s4/final.pt,B256-s5=cache/pilot_v4/ckpt/s24/B256-s5/final.pt"
