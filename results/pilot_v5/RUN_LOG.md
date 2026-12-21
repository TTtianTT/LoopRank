# Pilot v5 run log

All times local (UTC+8), 2026-12-21 unless noted. GPU-hours = allocated GPUs × elapsed (sacct); every job, including failed /
cancelled ones, is listed in `jobs.csv` / `submissions.tsv`. All computation runs through `scripts/slurm/submit_v5.sh` →
sbatch → srun (B300q).

## Audit (login node: git, file inspection, downloads, Slurm management only)

| time | action | result |
|---|---|---|
| 12:26 | branch `cc/pilot-v5` from `bd28b39` (v4 final) | ok |
| 12:27 | cluster check | B300q node01–03 mixed (other users hold GPUs); account has no running/pending jobs; `normal` QOS has no GPU limit ⇒ the project submitter enforces the account-wide 2-GPU cap (as in v4) |
| 12:33 | `/export/home4/zailong/looprank_v5/{raw,cache}`; download FineWeb-Edu `sample/10BT/005_00000.parquet` (2,152,189,947 B) and C4 `en/c4-validation.00002-of-00008.json.gz` (41,175,078 B) | sizes equal HF `x-linked-size`; LFS oids recorded (sha256 checked inside the prep job) |
| 12:35 | read arXiv 2609.36636 and 2610.23036 (arXiv HTML full text, via a fetch sub-agent) | Eq. 2 / Eq. 3 of 2609.36636 recorded verbatim; no fixed binary channel split in either paper (see RELATED_WORK_V5.md) |
| 12:37 | symlinks `cache/pilot_v5`, `data/raw/fineweb_edu_v5`, `data/raw/c4_v5`; `submit.sh --pilot v5` (prefix `l5-`, 25 GPU-h counted from 12:00, ledger `results/pilot_v5/submissions.tsv`), `submit_v5.sh` | `--status`: 0 GPU-h, 0 account GPUs |

## Stage 27–29 preparation (implementation, tests, data)

| job | what | result |
|---|---|---|
| 88451 | CPU tests (`tests/test_v5.py` + v4 + v3) | 145/156: 11 failures, all in the test code (position-based parameter pairing; wrong expected step count 57,868 vs 57,867); model code unchanged |
| 88452 | CPU tests | **156/156 passed** |
| 88453 | data prep (CPU, `scripts/v5_prep_data.py`) | running |

## 2026-12-21 12:55 — related work, plan revision R1, screening config freeze
- `RELATED_WORK_V5.md` written (two assigned papers read in full; ~25 searches; no prior fixed binary channel mask in a looped LM found; closest functional precedent: channel-wise initial-state injection of arXiv 2609.36636, of which S256 is a fixed binary complementary point).
- Plan revision R1 (before any v5 result): HR-rect (Rectified Looped Transformer-style zero-parameter scalar damping, η = 1/3, 1/2) added to Stage 28.
- Job 88456 (CPU): py_compile of the new scripts; `scripts/v5_make_runs.py screen` wrote 56 screening configs (`configs/pilot_v5/runs/screen/`). HE-cal (57th) is written inside screening chain A after the GPU-audit calibration (rule fixed in PLAN §4).
- Data prep 88453 still running (hashing FineWeb shards 000–004 for the dedup audit).

## 2026-12-21 13:05 — screening queue submitted
- Fix in `scripts/slurm/submit.sh` (budget guard): `sacct` does not list pending jobs held by a dependency, so their time limits were missing from the projected budget (the GPU cap itself reads `squeue` and was correct). Pending jobs are now reserved from `squeue` at their full time limit. `--status` after the fix: reserved 6.0 GPU-h (= 2:45 + 3:15).
- 88459 `l5-screen-A` (1 GPU, 2:45, after 88453): GPU audit → HE-cal config → 28 runs (R ×13, S256-v5, O ×9, HE-cal, A4/S256 at lr 1.5e-3 / 2.5e-3).
- 88460 `l5-screen-B` (1 GPU, 3:15, after 88453): dev5 evaluation of reused checkpoints (v3/v4 100M screen, v3 s18 / v4 s23 1B, v4 s24 3B) → 29 runs (H ×25 incl. HR-rect, R3/A3 at lr 1.5e-3 / 2.5e-3).
- 88465 `l5-sense-lex` (CPU, after 88453): builds and freezes the P6 word-sense task (`configs/pilot_v5/sense_lexicon.json`) before any probe result.

## 2026-12-21 13:10 — data ready; P6 lexicon frozen
- 88453 `l5-prep` COMPLETED (1664 s, CPU). New v5 sets from FineWeb-Edu shard 005 (exact-dup removal against shards 000–004: 27,364 docs; within 005: 2,561), 13-gram near-dup removal (≥ 0.5 of a doc's 13-grams in train5): dev5 909 docs / 937,223 valid tokens; confirm5 1,943 / 1,899,992; stat5 1,938 / 1,934,746; probe5 2,951 / 2,870,341; cross5 (C4 val shard 2) 1,840 / 1,000,087; sense5 pool 200,366 docs / 200.0M tokens. Mean 13-gram fraction found in train5: 0.068–0.082 (FineWeb sets; boilerplate), 0.0065 (cross5). Between-set 13-gram overlap ≤ 0.0015. Manifest: `manifests/pilot_v5/data_manifest.json`.
- 88465 `l5-sense-lex` COMPLETED: rule-based P6 task frozen in `configs/pilot_v5/sense_lexicon.json` (samples `cache/pilot_v5/mech/sense_samples.npz`, sha256 c8fb4990…). 20 of 26 candidate words have a single-token target; 11 pass the pre-set cell rule (≥ 40 balanced samples per sense × keyword half): mouse, plant, cell, spring, match, tank, rock, virus, root, bug, tongue; 8 of them carry opposite attributes (lexical-item-disjoint task). 6,088 samples. No probe has been run.
- 88459 / 88460 started 13:08 on node01 / node02 (account GPUs = 2 = cap).

## 2026-12-21 13:15 — GPU audit passed (milestone 3)
- 88459 step 1 `scripts/v5_gpu_audit.py`: 42/42 checks pass in 166 s (details in `PILOT_V5_MODEL_AUDIT.md` §4). HE-cal config written from the 100M calibration (α = 0.717, 0.596).
- 88460 step 1: dev5 evaluation of reused v3/v4 100M screening checkpoints done; 1B / 3B reuse evaluation running.

## 2026-12-21 14:30 — Stage 27–29 screening complete (milestone 4)
- 88459 (4194 s) / 88460 (4133 s): 57/57 screening runs executed; 52 COMPLETED, 5 stopped by the pre-defined step-300 plateau rule (loss ≥ 7.0 at step 300 = unigram plateau): A4-lr1.5e-3, A4-lr2.5e-3, R3-lr1.5e-3, R3-lr2.5e-3, A3-lr2.5e-3. The chains returned rc = 1 only because of these DIVERGED statuses; the dependent analysis job 88493 could therefore never start and was cancelled by me (own job) and resubmitted as 88499 without dependency.
- Reused checkpoints evaluated on dev5: v3/v4 100M screen (18), v3 s18 / v4 s23 1B (27), v4 s24 3B (12).
- 88499 `scripts/v5_analyze_screen.py` → `results/pilot_v5/analysis/screen.json`, `screen_table.csv`. Selection (PLAN §11.1, rules 1, 3): injection → 1B seed 0: R1-0.25 (scalar best), R5, R7c2 (history best), R6c (beats R3 by > 0.3 %); R3 → seeds 0–2; soft → HE-tok (best H and best H7) + HA-lc. LR at 1B: A4, R3 {5e-4, 1.25e-3}; S256, A3 {5e-4, 1.5e-3}.
- Exploratory 100M highlights (seed 0, dev5, relPPL vs S256): HE-tok −0.73 %, HA-bm0.1 −0.47 %, HA-0.5 −0.46 %, HA-lc −0.26 %, R1-0.25 +0.07 %, R3 +2.28 %, R5 +4.54 % (worse than A4), O50 +0.61 %, O0 +1.16 %, O0a −0.11 %, RM-step / RM-indep / RM-cyc4 worse than A4; S256-v5 (code reproduction) −0.03 % [−0.18, +0.13]. S256 @1.5e-3 −2.48 % vs S256 @1e-3. Learned channel gates (HA-lc, HR-lc) stay in 0.41–0.54 (no binarisation); R3 learns a ≈ 1.04, c ≈ 0.18 uniformly over both halves.
- 88500 (CPU): 23 certain 1B configs generated (`configs/pilot_v5/runs/train1b/`).

## 2026-12-21 17:00 — 1B phase 1 complete; rules 2, 3, 5 applied
- 88501 / 88502: 12/12 COMPLETED (≈ 1,440–1,480 s each, 0.41 GPU-h). Phase 2 (88556 / 88557, 11 runs) submitted automatically by the waiting queue when the slots freed.
- 88558 `scripts/v5_analyze_1b.py` (dev5, seed 0, `results/pilot_v5/analysis/train1b_dev5.json`):
  - rule 2 (other R vs R3-s0, threshold −0.2 %): R7c2 −0.44 %, R5 −0.33 %, R6c −0.28 % triggered, R1-0.25 −0.19 % not. PLAN R4 → R7c2 and R5 get seeds 1–2; R6c seeds 1–2 = Not Run (budget).
  - rule 3: best soft at 1B = HA-lc (−0.20 % vs S256-s0; HE-tok +0.10 %) → HA-lc seeds 1–2.
  - rule 5: A4 best 1e-3 (5e-4: 3.1369, 1.25e-3: 3.2785 — completed but 0.18 nat worse; no plateau), S256 best 1.5e-3 by only 0.05 % (< 0.3 %, so 3B stays at 1e-3 / reuse), R3 best 1e-3 (5e-4 3.1350, 1.25e-3 3.1679). R3's 3B LR = 1e-3. P1b = overlap variant (decided after O50/O0 seeds 0–2).
- 88560 (CPU): configs R7c2/R5/HA-lc seeds 1–2. Queued 1b-C1 (probe S256-s3 3B first = mechanism timing measurement, then R7c2-s1, R5-s1, HA-lc-s1) and 1b-C2 (seeds 2) with `--wait-slot`.

## 2026-12-21 19:40 — 1B phase 2 complete; LR results (milestone 5)
- 88556 / 88557: 11/11 COMPLETED (R3-s1/s2, O50 / O0 seeds 0–2, S256-lr5e-4, A3-lr5e-4, A3-lr1.5e-3).
- 88672 (CPU) `v5_analyze_1b.py` + figures 2, 4, 6. dev5, 1B (selection set; secondary):
  - LR (seed 0, dev5 NLL; 5e-4 / 1e-3 / high): A4 3.1369 / 3.1020 / 3.2785 (1.25e-3); S256 3.1354 / 3.0916 / 3.0900 (1.5e-3); R3 3.1350 / 3.0969 / 3.1679 (1.25e-3); A3 3.1458 / 3.1131 / 3.1139 (1.5e-3). Best LR = 1e-3 for A4, R3, A3; S256's best is 1.5e-3 but by 0.05 % only (< 0.3 %). Rule 5: no LR change at 3B; P1b = overlap variant.
  - S256 vs A4 −0.80 % [−0.91, −0.69] (3 seeds); S256 vs R3 −0.06 % [−0.16, +0.05] (3 seeds; R3 s0 / s1 / s2 = 3.0969 / 3.0971 / 3.0934); O50 vs S256 +0.47 % [+0.36, +0.58]; O0 vs S256 +1.10 % [+0.99, +1.21]; P1b overlap variant = O0 (larger gap) — P1b itself is not expected to fit the 24.5 GPU-h self-cap.
- 88670 (1b-C1: probe S256-s3 timing + R7c2/R5/HA-lc seed 1) and 88671 (1b-C2: seed 2) running. The three `tp-r3-n4-*` jobs pending under the account belong to another project (TurnPrint), are CPU-only (RTXq, no GPU TRES) and start ≥ 2026-12-22 18:18; untouched.

## 2026-12-21 21:06 — conditional 1B seeds complete; P0 = R7c2; freeze 1 (milestone 6)
- 88670 (1b-C1, 4971 s) / 88671 (1b-C2, 4720 s): R7c2, R5, HA-lc seeds 1–2 all COMPLETED (6/6).
- 88726 (CPU) `v5_analyze_1b.py` (dev5, selection set; exploratory): three-seed dev5 means R7c2 3.0911, R5 3.0913, HA-lc 3.0923, R3 3.0958, S256 3.0952 (reused v4 s23). R7c2 vs R3 −0.47 % [−0.57, −0.36], R5 vs R3 −0.44 % [−0.55, −0.34] (3 seeds, paired bootstrap). Unpaired means vs S256: R7c2 −0.41 %, R5 −0.39 %, HA-lc −0.30 %, R3 +0.06 % — all on the selection set, so selection-biased; confirm5 decides (Decision B / context comparisons, after freeze 2).
- PLAN R4 → **P0 = R7c2** (lowest three-seed dev5 mean among R3, R7c2, R5; R5 is within 0.01 %). R7c2's LR was not swept (rule 5 swept R3 only); it runs at 1e-3 like S256 — a limitation recorded for the report.
- 88728 (CPU): 3B configs (`configs/pilot_v5/runs/train3b/`: R7c2 seeds 3–5 with model-only checkpoints at 300M / 1000M / 1500M + stable_end; A3-FM-S seeds 3–5, 57,867 steps, evals up to 3.5B tokens) and **freeze 1** `configs/pilot_v5/confirm_plan.json` (P0 R7c2 @1e-3; soft controls HA-lc, HE-tok; P1a A3-FM-S; P1b Not Run (budget); per-arch LR table; 3B matrix R7c2, A3-FM-S; data + code sha256; ledger check: no job has read confirm5 / cross5).
- Budget at freeze: 14.25 GPU-h consumed. Planned: 3B R7c2 × 3 + A3-FM-S × 3 ≈ 7.6 GPU-h (measured 1B rates × 2.98 / 3.77), mechanism ≈ 1.0, confirmation ≈ 0.3 → ≈ 23.2 of the 24.5 self-cap.
- GPU cap: another project's (TurnPrint) GPU jobs now hold the account cap (88697 running 1 GPU; 88698 1 GPU and 88707 2 GPUs pending, singleton chain). My GPU submissions wait (`--wait-slot`) until running + pending GPUs of the whole account leave room; those jobs are not touched.

## 2026-12-21 21:20 — donor code smoke test; 3B chains started
- `scripts/v5_mechanism.py`: new `--smoke` (donor without a freeze, refused on confirm5 / cross5) and `V5_MECH_COMPILE=0` (no torch.compile, CPU only). No effect on probe / donor computations.
- 88731 (CPU, 315 s) donor smoke test: 100M seed-0 screening checkpoints S256-v5, A4, R7c2, O50; receivers from dev5 (48), donors from stat5. Purpose: code path check only (the donor code had never run on a model). All four kinds run; outputs in `results/pilot_v5/mechanism/donor_smoke/`. 48 receivers at 100M are not evidence and are not used in any analysis. Disclosure: these means were printed and seen before the real donor run (S256 static-group swaps from a different token raised ΔNLL far more than dynamic-group swaps at this scale).
- TurnPrint GPU jobs 88697 / 88698 / 88707 finished 21:15; the waiting queue submitted 88741 `l5-3b-A` (R7c2 seeds 3–5 + R7c2 probes / time course + 1B probes) and 88742 `l5-3b-B` (A3-FM-S seeds 3–5 + probes of the reused v4 3B checkpoints + their time course), both 5 h limit, node01, started 21:16. The other project's next 2-GPU job (88744) depends on both (afterany), so the account stays ≤ 2 GPUs.

## 2026-12-21 21:35 — correction (append-only)
- The 17:00 and 19:40 entries say S256's best LR (1.5e-3) beats 1e-3 "by only 0.05 %". That number was ΔNLL / NLL, not relative PPL. Correct: ΔNLL = −0.0016 nat, relPPL = −0.16 % [−0.33, +0.01] (dev5, seed 0). It is still below the 0.3 % threshold of rule 5, so no decision changes.
- 88748 (CPU) `scripts/v5_iface.py`: learned interface parameters at 1B (`analysis/iface_1b.json`): HA-lc gates in [0.39, 0.56] (entropy 0.99 bits, none < 0.1 or > 0.9); R3 a ≈ 1.0, c ≈ 0.65–0.69; R7c2 B₀ ≈ −0.04, B₁ ≈ 0.52–0.56; no difference between the S256 static / dynamic halves. Exploratory (Q7).

## 2026-12-22 01:05 — 3B training complete; freeze 2 (milestone 7)
- 88741 / 88742: all six 3B runs COMPLETED. R7c2 seeds 3–5: 45,776 steps, 2,999,975,936 tokens, train 4,310–4,320 s each, peak 53.7 GB. A3-FM-S seeds 3–5: 57,867 steps, 3,792,371,712 tokens, train 4,393–4,402 s each, peak 45.9 GB. Model-only checkpoints saved as configured (R7c2: 300M / 1000M / 1500M / stable_end; A3-FM-S: 1000M / stable_end). Both chains continue with the Stage 32 probes (probe5 / sense5, no confirm5 / cross5 read).
- Selection-set sanity only (dev5, final): R7c2 2.9822 / 2.9822 / 2.9807 (s3 / s4 / s5; s3 from the training log), A3-FM-S-s5 2.9874. Not a decision input.
- 88863 (CPU) **freeze 2** `configs/pilot_v5/confirm.json`: 65 frozen final checkpoints (3B: S256 / A4 / B256 / A3-FM-B256 reused from v4 s24 + R7c2 / A3-FM-S new, seeds 3–5; 1B: v3 s18 A4 / A3 / A3-FM / B256 / A2, v4 s23 S256 seeds 0–2, every v5 train1b run), 36 time-course checkpoints, data and code sha256 (code includes the R6 change to `v5_analyze_confirm.py`), problems: none; `verify`: 111 files, 0 mismatches. Pushed before any job reads confirm5 / cross5.
- Budget at freeze 2: 21.76 GPU-h consumed (chains still running) + 2.49 reserved = 24.25 projected. The confirmation job (confirm5 / cross5 evaluation of the 65 models + donor interventions) is submitted once a 3B chain has left the queue, with a time limit that keeps the projection ≤ 24.5.

## 2026-12-22 01:15 — 3B interface coefficients; PLAN R7 (before any confirm5 read)
- Correction (append-only): the 01:05 entry gives R7c2-s3 final dev5 as 2.9822; the training log says 2.9820 (s4 2.9822, s5 2.9807). A3-FM-S s3 / s4 / s5: 2.9901 / 2.9890 / 2.9874.
- 88864 (CPU) `v5_iface.py` on 3B R7c2 (`analysis/iface_3b.json`, Q7, exploratory). Boundary weights of x' = y + Σ_j B_j ⊙ (h_{ℓ−j} − y): final B₀ mean −0.15 / −0.12 / −0.16 (s3 / s4 / s5; 5–95 % ≈ [−0.23, −0.03]), B₁ mean 0.65 / 0.61 / 0.63 (5–95 % ≈ [0.38, 0.84]). Unimodal, continuous, no S256 static / dynamic structure (|corr with the S256 mask| < 0.04). Time course (seed 3): B₁ 0.44 (300M) → 0.58 (1000M) → 0.61 (1500M) → 0.63 (stable_end) → 0.65 (final); B₀ +0.10 → −0.07 → −0.11 → −0.14 → −0.15. No drift towards {0, 1}.
- PLAN R7: four more report-only 3B context comparisons in `v5_analyze_confirm.py` (B256 vs A4, A3-FM-B256 vs A4, P0 vs A3-FM-S, P0 vs B256) and a 3B confirmation panel (c) in figure 2. No decision rule changes.

## 2026-12-22 01:45 — Stage 32 probes complete; probe-only analysis (no confirm5 read)
- 88741 (4:19:47) / 88742 (4:17:18) COMPLETED; every chain step rc = 0. Probes: 3B S256 / A4 / B256 / R7c2 seed 3 at all six stages with P6 sense, seeds 4–5 at b, y2, x2, h4 (with P6); time course (seed 3, no P6) R7c2 at 300M / 1000M / 1500M / stable_end, S256 / A4 / B256 at 1000M / stable_end; 1B S256 / A4 / O50 / O0 seeds 0–2 (no P6). Outputs `results/pilot_v5/mechanism/{probe,probe_tc,probe1b}/` (npz in the artifact manifest).
- Budget after the chains: 22.87 GPU-h consumed, 0 reserved.
- 88875 (CPU) `v5_analyze_mech.py` without donor files (`analysis/mechanism_probeonly.json`, `mechanism_1b_probeonly.json`, `mech_tc_*.json`). Decision E on 3B S256 (pre-registered, x2): **E1 holds** (static − dynamic on P1 current token +0.25 / +0.25 / +0.25 per seed, DiD vs A4 random halves the same; P2 +0.11–0.13); **E2 fails** (P3 next token dynamic − static −0.008 / −0.003 / −0.003, P6 −0.028 / −0.009 / −0.023; P6 base-capability check passed in all seeds); E4 fails (needs E2); E3 waits for the donor run. Depth-matched controls (PLAN R5a): S256 static@x2 vs A4 b (random half) on P1 −0.001 / 0.000 / 0.000, i.e. the static channels decode the current token exactly like any loop-1 output; S256 dynamic@x2 vs A4 y2 half: P1 −0.18, P3 −0.09 to −0.10 (all seeds).
- 1B (exploratory, P3 only, no P6): S256 E1, E2 (P3 dynamic − static +0.027 to +0.034, DiD the same) and E4 hold in all three seeds, but the depth-matched control again shows S256 dynamic@x2 is 0.055–0.062 below A4 y2 on P3 (static@x2 vs A4 b +0.017 to +0.028). Overlap series: P1 static − dynamic gap at x2 S256 0.17–0.19, O50 0.08–0.09, O0 0.004–0.006.
- Time course (seed 3): S256 dynamic@x2 P1 accuracy 0.81 (1000M) → 0.75 (stable_end) → 0.74 (final); R7c2 shows no difference between the reference halves at any point (0.996–0.998 both).
- New `scripts/v5_artifact_manifest.py` (manifest of uncommitted large files, sha256 + generator) and `logs/queue_analysis.sh` (final CPU analysis chain).
- Confirmation job queued (`logs/queue_confirm.sh 01:00:00`, projected 23.87 GPU-h); it waits for the account cap: another project's 2-GPU job 88744 started at 01:36 when my chains ended.

## 2026-12-22 02:15 — confirmation evaluation, donor interventions, statistics (milestone 8)
- 88877 `l5-confirm-eval` (1 GPU, 9:40, node01; waited for the account cap until the other project's 2-GPU job 88744 finished): (1) `v5_eval.py --freeze configs/pilot_v5/confirm.json --sets confirm5,cross5`: 65 frozen checkpoints re-hashed (0 mismatches), 222 s; (2) donor interventions 3B S256 / A4 / R7c2 / B256 seeds 3–5 (3,000 receivers from confirm5, donors from stat5), 172 s; (3) donor 1B S256 / A4 / O50 / O0 seeds 0–2, 182 s. All rc = 0. GPU total now 23.03 GPU-h (final unless a rerun is needed).
- 88881 / 88884 (CPU) `v5_analyze_confirm.py` (`analysis/confirm.json`): **A** S256 vs R7c2 (3B) +0.04 % [−0.03, +0.11], seeds −0.23 / +0.34 / −0.00 → Inconclusive (TOST ±0.3 %: CI inside, seed 4 outside; equivalent at ±0.5 %); cross5 +0.09 % [−0.01, +0.20]. **B** S256 vs HA-lc (1B) +0.43 % [+0.37, +0.50] (0/3; soft better), vs HE-tok +0.10 % (1 seed, equivalent ±0.3 %). **C** O100 vs O50 −0.37 %, vs O0 −1.07 % (3/3, Holm p < 0.001, cross5 −0.32 / −1.08 %, monotone) → confirmed. **D** robust (1e-3 three seeds −0.76 %; 5e-4 −0.35 %; best vs best −1.16 %). **F** S256 vs A3-FM-S (3B) −0.57 % [−0.65, −0.48], 3/3, cross5 −0.69 % → Strong. Context (3B): S256 / R7c2 / B256 vs A4 −1.03 / −1.06 / −1.06 %; R7c2 vs A3-FM-S −0.61 %; S256 vs B256 +0.04 %; R7c2 vs B256 0.00 %. 1B: S256 is behind R7c2 (+0.50 %), R5 (+0.40 %), R3 (+0.13 %), A3-FM (+0.51 %), B256 (+0.85 %).
- `v5_analyze_mech.py` (`analysis/mechanism.json`, 3B, Decision E): E1 holds, **E2 fails**, **E3 holds** (S256 static-group same-token coefficient −2.72 / −2.43 / −3.15 nats [CI < 0], A4 random-half −1.67 / −1.30 / −2.38), E4 fails. Donor means: S256 static same-token swap +0.33–0.42 nats vs different-token +4.8–5.1; dynamic group +1.5–1.8 in all four conditions (same-token coefficient +0.30 to +0.33, CI > 0); context similarity coefficient ≈ 0 (|sim| ≤ 0.08) in every group of every model. `mechanism_1b.json` (1B, exploratory), `mech_tc_*.json` (time course) as in the 01:45 entry (no change in the probe numbers).
- Figures 2–11 regenerated (none skipped); `budget.json`, `jobs.csv`; `manifests/pilot_v5/artifacts.json` (756 uncommitted files, 21.78 GB, sha256 + generator).
- 88885 (CPU) `scripts/v5_posthoc.py` (`analysis/posthoc.json`; **EXPLORATORY, chosen after the confirmation results were seen, no multiplicity correction**): R1-0.25 (x' = y + 0.25 b, zero parameters) vs S256 at 1B seed 0: +0.09 % [−0.03, +0.22] (cross5 +0.20 % [+0.03, +0.37]); S256@1.5e-3 vs S256@1e-3 (seed 0): −0.44 % [−0.56, −0.32] (cross5 −0.36 %) — on dev5 rule 5 had seen −0.16 %, so the pre-registered choice (1e-3) stands, but S256's 3B runs may be slightly under-tuned; HA-lc vs R7c2 (1B, 3 seeds) +0.07 % [−0.01, +0.14]; B256 vs R7c2 (1B) −0.34 %.
- 88886 (CPU) figure fixes: fig07 gets panel (b) (final confirm5 NLL at total training FLOPs), fig08 legend outside the panels, fig10 CI bars and label offsets.

## 2026-12-22 02:25 — final report (milestone 9)
- Correction (append-only) of the 02:15 entry: the context-similarity coefficient is ≤ 0.08 nats in absolute value for every model × group except A4-s4 (0.14, CI [0.02, 0.26]); 23 of 24 CIs include 0.
- `PILOT_V5_REPORT.md` completed: §0 summary, §5 confirmation, §6 mechanism (incl. depth-matched controls, donor, 1B / overlap, time course), §7 efficiency, §8 decisions A–G, §9 the 19 questions, §10 resources, §11 Not Run / limitations, §12 deliverables. Decision G: **No-Go** for scaling S256 as a method to 100M (Strong Go fails on condition 2: A is Inconclusive and not equivalent at the primary bound; Conditional Go lacks a clear distinction from existing anchoring / injection). No 100M training was started.
- 88888 (CPU): final `budget.json` / `jobs.csv` and `manifests/pilot_v5/artifacts.json`. GPU total 23.03 / 25 GPU-h (self-cap 24.5); disk 23.99 GB / 40 GB; 48 jobs (11 GPU); account-wide peak concurrent GPUs (sacct) = 2.
