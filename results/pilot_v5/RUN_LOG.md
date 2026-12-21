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
