# Pilot v2 — RUN LOG

Branch `cc/pilot-v2` (from v1 final `0be3afe`).
- All jobs go through `scripts/slurm/submit_v2.sh`, i.e. `submit.sh --pilot v2`, job prefix `l2-`.
  The submitter enforces the global ≤ 2-GPU cap (all projects, running + pending) and the 8 GPU-h v2 budget.
- Full per-job ledger: `results/pilot_v2/submissions.tsv` (submission time, commit, command) and
  `results/pilot_v2/jobs.csv` / `budget.json` (sacct: state, elapsed, GPUs, GPU-h).
- Job stdout is in `logs/slurm-l2-*.out`; per-job environment records are in `logs/jobs/<id>.json`.

## Chronology (2026-12-19, Asia/Shanghai)

| time | job | what | outcome |
|---|---|---|---|
| 12:46 | 87313 prep (CPU) | v2 data splits + overlap audit | splits written. **Cancelled by me** at 13:20: the 13-gram audit re-sorted the 12.5 M-gram train2 reference once per sequence and would have exceeded the 1 h limit. |
| 12:54 | 87317 pytest (CPU) | unit tests | **failed** (1/36): the tracer downcast float64 toy states to float32 (2e-6 error vs 1e-9 tolerance). Fixed (`traj.py` keeps float64). |
| 12:55 | 87318 pytest (CPU) | unit tests | 36 passed |
| 12:55 | 87319 smoke (GPU) | B200 smoke, throughput, bf16 equivalences | backbone fingerprint = v1; v1 learned r128_big wt_dev ΔNLL reproduced to 1e-7; zero(b1)/zero(b2) ≡ full3 bit-exact; grouped ≡ single |
| 12:58 | 87320 lrprobe (GPU) | 200-step core-LR probe (frame LR 1e-2) | M3/M3a clearly worse than M1 at frame LR 1e-2 → frame-LR probe added (plan §13 A2) |
| 12:59 | 87321 s78 (GPU) | Stage 7 + Stage 8 b1 on dev2 (401 policies) | done |
| 13:03 | 87324 lrprobe2 (GPU) | frame-LR probe for M3/M3a | done |
| 13:04 | 87326 s10A-r128-s0 (GPU) | M1 r128 T0 + T1 (v1 LR) | done; T1 early-stopped at 2950 (best 2550) |
| 13:05 | 87330 lrprobe3 (GPU) | frame-LR probe for all families (same grid) | done → per-family LRs (§13 A2) |
| 13:08 | 87331 an-s78 (CPU) | Stage 7/8 analysis | done |
| 13:13 | 87336 s9 (GPU) | Stage 9 primary sweep (dev2) | done |
| 13:16 | 87339 s10B-r128-s0 (GPU) | M1 T2 (v1 LR) + M1/M2g/M2d/M3a/M3 T2 | done |
| 13:22 | 87348 s10C-r128-s0 (GPU) | M1 T3 (v1 LR), M1 T3 (3e-3), M3 T3 | (see below) |
| 13:24 | 87349 lmeval-setup (CPU) | official harness in a separate venv | **failed**: base interpreter has no ensurepip (`python -m venv` impossible) |
| 13:27 | 87351 lmeval-setup (CPU) | pip --target install | **failed**: compute nodes have no internet |
| 13:28 | 87352 an-s9 (CPU) | Stage 9 analysis (primary) | done |
| 13:29 | 87353, 87354 lmeval-setup (CPU) | offline install from wheels downloaded on the login node | missing deps (lxml), then lm-eval 0.4.8 incompatible with transformers 4.54 (`AutoModelForVision2Seq`) |
| 13:35 | 87355 lmeval-setup (CPU) | lm-eval 0.4.13 (lazy model registry), offline | **OK**; torch / transformers come from the base env |
| 13:36 | 87350 prep (CPU) | re-run with vectorised overlap; existing splits verified byte-identical instead of rewritten | done (4 min) |
| 13:42 | 87357 budget (CPU) | ledger | ok |
| 13:44 | 87358 pytest (CPU) | 37 tests (+ Stream.skip) | 37 passed |
| 13:36 | 87356 chainA (GPU) | dev2: IF sweep of r128 seed-0 arms; Stage 9 secondary (s9upd); calibrated controls (s9cal); trajectories; HellaSwag diagnostics; harness check | all steps ok except the harness check: **failed** (Ouro's KV-cache class is incompatible with transformers 4.54 when `use_cache` defaults to True). Fixed by setting `use_cache=False`, as in every project evaluation; re-run in chainC |
| 14:12 | 87360 chainB (GPU) | IF sweep of T3 arms; Stage 8 twins + b2/b12 curves (s8x); r64/r32 seed-0 training (s11) | done |
| 14:16–14:28 | 87361–87364, 87366–87368 (CPU) | Stage 9/10/11/8 analyses, HellaSwag + trajectory analyses, figures | done. 87362's T* "any arm" treated the T0/T1 runs (no `-v1lr` suffix) as tuned-LR arms; corrected in 87364 |
| 14:24 | 87365 multi-s1 (GPU) | seed 1: r128 + r64 T2 screen (10 runs), M1-T3-v1lr / M1-T3 / M3-T3, M1-T0-v1lr | done (3875 s) |
| 14:50 | 87369 multi-s2 (GPU) | seed 2: same as seed 1 | |
| 14:50 | 87370 chk26 (CPU) | one-off check that the v1 Ouro-2.6B moments contain c2/c3 and give an orthonormal PCA basis (temporary script, not kept) | ok |
| 15:57 | 87372 chainC (GPU) | IF sweep of all seed 0/1/2 checkpoints; harness check; Stage 9 on v2 interfaces (s9if, s9ifcal); Ouro-2.6B M1/M3 training; P1 training; IF sweep of P1 | |

## Protocol deviations and incidents (also in PILOT_V2_PLAN.md §13)

- **Hardware**: B300 nodes were drained, so v2 ran on B200q (node04). Other users held 7 of node04's 8 GPUs on
  multi-day allocations, so v2 effectively had **one** B200 and ran its GPU work serially.
  The RTX Pro 6000 partitions were idle but about 3–4× slower and were not used.
- **A1** dof table corrected; **A2** per-family frame-LR probe (the plan had fixed frame LR 1e-2); **A3** job split;
  **A5** Stage 9 secondary (v1 update-projection) definition; **A6** confirm2 near-duplicate sensitivity analysis.
  Each amendment was committed and pushed before the results it affects.
- The run names of the first T0/T1 job (`M1-r128-T0-s0`, `M1-r128-T1-s0`) lack the `-v1lr` suffix. They were
  generated before A2, and T0/T1 exist only at the v1 LR.
- The `--wait-slot` submitter mode holds the submission lock while it waits. Two of my own waiting submission
  processes were therefore stopped (no Slurm job affected) so that CPU jobs could be submitted. Short GPU steps
  were afterwards chained inside one allocation (`scripts/v2_chain.py`).
- One trivial numpy check of the vectorised overlap lookup (300 random integers, < 1 ms) was run on the login node.
  It was the only non-Slurm computation; everything else ran under Slurm.
- Wheels for lm-eval-harness were downloaded on the login node (network I/O only); installation ran in a Slurm CPU job.
