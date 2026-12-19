# Pilot v2 — RUN LOG

Branch `cc/pilot-v2` (from v1 final `0be3afe`).
- All jobs go through `scripts/slurm/submit_v2.sh`, i.e. `submit.sh --pilot v2`, job prefix `l2-`.
  The submitter enforces the global ≤ 2-GPU cap (all projects, running + pending) and the 8 GPU-h v2 budget.
- Full per-job ledger: `results/pilot_v2/submissions.tsv` (submission time, commit, command) and
  `results/pilot_v2/jobs.csv` / `budget.json` (sacct: state, elapsed, GPUs, GPU-h).
- Job stdout is in `logs/slurm-l2-*.out`; per-job environment records are in `logs/jobs/<id>.json`.

## Chronology (2026-12-19, Asia/Shanghai)

| submitted | job | what | outcome |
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
| 14:50 | 87369 multi-s2 (GPU) | seed 2: same as seed 1 | done (3865 s) |
| 14:50 | 87370 chk26 (CPU) | one-off check that the v1 Ouro-2.6B moments contain c2/c3 and give an orthonormal PCA basis (temporary script, not kept) | ok |
| 15:57 | 87372 chainC (GPU) | IF sweep of all seed 0/1/2 checkpoints; harness check; Stage 9 on v2 interfaces (s9if, s9ifcal); Ouro-2.6B M1/M3 training; P1 training; IF sweep of P1 | A second B200 freed up, so chainC started at 16:03 **in parallel with multi-s2** (2 GPUs, within the cap). Its first step therefore **failed** (`FileNotFoundError` for the seed-2 checkpoints, which did not exist yet). All other steps were independent and completed. |
| 16:58 | 87419 if-seeds (GPU) | re-run of the failed chainC step (dev2 IF sweep of 37 seed checkpoints) | done |
| 17:00–17:02 | 87420–87422 (CPU) | Stage 9 analysis (with v2 interfaces), training analysis (3 seeds, P1 eligibility) | done |
| 17:03 | 87423 freeze (CPU) | `configs/pilot_v2_confirm.json` (sha256 d6a32e66…), committed and pushed as `a770c8a` **before** any confirmation job | done |
| 17:05 | 87424 c2-lm (GPU) | confirmation LM (confirm2, cross2, wt_confirm, c4_confirm; 60 policies) + Ouro-2.6B block | done; hashes, fingerprint and clean tree verified at start |
| 17:05 | 87425 c2-mc-s9 (GPU) | confirmation MC (mc2 HellaSwag / PIQA / ARC-E; 21 policies) + Stage 7/9 recheck on confirm2 | done |
| 17:14–17:30 | 87426–87430 (CPU) | confirmation analyses, set sanity check (`v2_check_sets.py`), budget ledger, figures | done |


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
- chainC ran in parallel with multi-s2 because a second GPU became free; see the 87372 row. Peak concurrency over the
  pilot was 2 GPUs (also 12:58–13:10 and 17:05–17:14); the submitter never allowed more than 2 running + pending.
- `M1-r128-T2-s0-cont` (the matched control of the M3 warm start) early-stopped at step 400 with its best checkpoint at
  step 0. The cosine schedule restarts at the full LR, and the pre-registered patience of 8 evaluations ended the run
  before it recovered. The warm-start comparison is therefore confounded by this restart (reported as such).
- Ouro-2.6B interfaces use the LRs selected on Ouro-1.4B (no 2.6B probe).
- Small JSON/CSV result files were viewed on the login node (`jq`, short `python3 -c` prints of finished results).
  All computation, statistics and plotting ran in Slurm jobs.

## Not run (budget or priority)

- P1 variants (M4–M6, gates, warm start): seed 0 only. There are no seeds 1–2, so they are downgraded in every decision.
- M2g/M2d/M3a at the T3 budget. The T* main pair (M1 vs M3, 3 seeds) was run, so decision C is judged at T2 only.
- Random (Haar) initialisation of M3, and M3 r32 seeds 1–2.
- Ouro-2.6B: only M1 vs M3 at r128 / T2 / seed 0 (plan §10.4). No Stage 7–9 on 2.6B, and no 2.6B downstream evaluation.
- Qwen2.5-1.5B and any other cross-model work.
- 2.45 of the 8 GPU-h were left unused.
