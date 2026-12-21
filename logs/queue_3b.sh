#!/bin/bash
# Stage 31 3B training (freeze 1: configs/pilot_v5/confirm_plan.json) + Stage 32 probes that need no confirm5 data.
# Chain A: R7c2 seeds 3-5, then R7c2 probes (s3 all stages; s4-s5 b,y2,x2,h4; P6 for all), R7c2-s3 time course,
#          then the 1B probe set (S256 / A4 / O50 / O0 seeds 0-2; PLAN R5b).
# Chain B: A3-FM-S seeds 3-5, then probes of the reused v4 s24 3B finals (S256 / A4 / B256), and their time course.
cd /dataset1/zailong/workspace/LoopRank
scripts/slurm/submit_v5.sh --wait-slot --name 3b-A --time 05:00:00 -- scripts/v3_chain.py --keep-going \
  "scripts/v5_train.py --skip-done --continue-on-error configs/pilot_v5/runs/train3b/R7c2-s3.json configs/pilot_v5/runs/train3b/R7c2-s4.json configs/pilot_v5/runs/train3b/R7c2-s5.json" \
  "scripts/v5_mechanism.py probe --skip-done --out mechanism/probe --models R7c2-s3=cache/pilot_v5/ckpt/train3b/R7c2-s3/final.pt" \
  "scripts/v5_mechanism.py probe --skip-done --stages b,y2,x2,h4 --out mechanism/probe --models R7c2-s4=cache/pilot_v5/ckpt/train3b/R7c2-s4/final.pt,R7c2-s5=cache/pilot_v5/ckpt/train3b/R7c2-s5/final.pt" \
  "scripts/v5_mechanism.py probe --skip-done --no-sense --stages b,y2,x2,h4 --out mechanism/probe_tc/t300M --models R7c2-s3=cache/pilot_v5/ckpt/train3b/R7c2-s3/model_tok300M.pt" \
  "scripts/v5_mechanism.py probe --skip-done --no-sense --stages b,y2,x2,h4 --out mechanism/probe_tc/t1000M --models R7c2-s3=cache/pilot_v5/ckpt/train3b/R7c2-s3/model_tok1000M.pt" \
  "scripts/v5_mechanism.py probe --skip-done --no-sense --stages b,y2,x2,h4 --out mechanism/probe_tc/t1500M --models R7c2-s3=cache/pilot_v5/ckpt/train3b/R7c2-s3/model_tok1500M.pt" \
  "scripts/v5_mechanism.py probe --skip-done --no-sense --stages b,y2,x2,h4 --out mechanism/probe_tc/stable_end --models R7c2-s3=cache/pilot_v5/ckpt/train3b/R7c2-s3/stable_end.pt" \
  "scripts/v5_mechanism.py probe --skip-done --no-sense --stages b,y2,x2,h4 --out mechanism/probe1b --models S256-s0=cache/pilot_v4/ckpt/s23/S256-s0/final.pt,A4-s0=cache/pilot_v3/ckpt/s18/A4-s0/final.pt,O50-s0=cache/pilot_v5/ckpt/train1b/O50-s0/final.pt,O0-s0=cache/pilot_v5/ckpt/train1b/O0-s0/final.pt,S256-s1=cache/pilot_v4/ckpt/s23/S256-s1/final.pt,A4-s1=cache/pilot_v3/ckpt/s18/A4-s1/final.pt,O50-s1=cache/pilot_v5/ckpt/train1b/O50-s1/final.pt,O0-s1=cache/pilot_v5/ckpt/train1b/O0-s1/final.pt,S256-s2=cache/pilot_v4/ckpt/s23/S256-s2/final.pt,A4-s2=cache/pilot_v3/ckpt/s18/A4-s2/final.pt,O50-s2=cache/pilot_v5/ckpt/train1b/O50-s2/final.pt,O0-s2=cache/pilot_v5/ckpt/train1b/O0-s2/final.pt"
scripts/slurm/submit_v5.sh --wait-slot --name 3b-B --time 05:00:00 -- scripts/v3_chain.py --keep-going \
  "scripts/v5_train.py --skip-done --continue-on-error configs/pilot_v5/runs/train3b/A3-FM-S-s3.json configs/pilot_v5/runs/train3b/A3-FM-S-s4.json configs/pilot_v5/runs/train3b/A3-FM-S-s5.json" \
  "scripts/v5_mechanism.py probe --skip-done --out mechanism/probe --models S256-s3=cache/pilot_v4/ckpt/s24/S256-s3/final.pt,A4-s3=cache/pilot_v4/ckpt/s24/A4-s3/final.pt,B256-s3=cache/pilot_v4/ckpt/s24/B256-s3/final.pt" \
  "scripts/v5_mechanism.py probe --skip-done --stages b,y2,x2,h4 --out mechanism/probe --models S256-s4=cache/pilot_v4/ckpt/s24/S256-s4/final.pt,S256-s5=cache/pilot_v4/ckpt/s24/S256-s5/final.pt,A4-s4=cache/pilot_v4/ckpt/s24/A4-s4/final.pt,A4-s5=cache/pilot_v4/ckpt/s24/A4-s5/final.pt,B256-s4=cache/pilot_v4/ckpt/s24/B256-s4/final.pt,B256-s5=cache/pilot_v4/ckpt/s24/B256-s5/final.pt" \
  "scripts/v5_mechanism.py probe --skip-done --no-sense --stages b,y2,x2,h4 --out mechanism/probe_tc/t1000M --models S256-s3=cache/pilot_v4/ckpt/s24/S256-s3/model_tok1000M.pt,A4-s3=cache/pilot_v4/ckpt/s24/A4-s3/model_tok1000M.pt,B256-s3=cache/pilot_v4/ckpt/s24/B256-s3/model_tok1000M.pt" \
  "scripts/v5_mechanism.py probe --skip-done --no-sense --stages b,y2,x2,h4 --out mechanism/probe_tc/stable_end --models S256-s3=cache/pilot_v4/ckpt/s24/S256-s3/stable_end.pt,A4-s3=cache/pilot_v4/ckpt/s24/A4-s3/stable_end.pt,B256-s3=cache/pilot_v4/ckpt/s24/B256-s3/stable_end.pt"
