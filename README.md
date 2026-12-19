# LoopRank

**How Much State Does a Looped Transformer Need?**

LoopRank asks whether a looped (weight-shared, recurrent-depth) Transformer's internal computation width can be
separated from the dimension of the *dynamic* state it carries across loops. Main model: `ByteDance/Ouro-1.4B`
(24 shared decoder layers × 4 loops, d = 2048), frozen; references: `ByteDance/Ouro-2.6B`, `Qwen/Qwen2.5-1.5B`.

## Pilot v1 (branch `cc/pilot-v1`)

* Plan with pre-registered decision rules (written before any experiment): [`PILOT_V1_PLAN.md`](PILOT_V1_PLAN.md)
* Model audit (Stage 0): [`MODEL_AUDIT.md`](MODEL_AUDIT.md)
* Report (Chinese): [`PILOT_V1_REPORT.md`](PILOT_V1_REPORT.md)
* Run log and GPU ledger: `results/pilot_v1/RUN_LOG.md`, `results/pilot_v1/budget.json`, `results/pilot_v1/submissions.tsv`
* Results: `results/pilot_v1/{explore,confirm}/` · Figures: `figures/v1/` (PDF + PNG)

**Outcome (frozen confirmation on held-out WikiText-test, D = 0.324 nats; 2.24 GPU-h used).**
Pre-registered rules: A Strong Go ✗, B Go ✗ (best: learned r128, +6.0 % PPL, R = 0.82), C Functional low rank ✓
(only via the learned projector, −58–76 % loss vs PCA; gradient bases ✗), D Shared subspace ✓, E Accumulated error ✓
(super-additive, ×2.4–4.7), F Weak frozen compressibility ✓, G Inconclusive ✗. A 3-loop full-width readout
(R = 0.947) beats every compressed 4-loop configuration. Details, the 15 questions, NOT RUN items and limitations:
[`PILOT_V1_REPORT.md`](PILOT_V1_REPORT.md).

## Pilot v2 (branch `cc/pilot-v2`)

* Plan + amendments A1–A7 (each pushed before the results it affects): [`PILOT_V2_PLAN.md`](PILOT_V2_PLAN.md)
* Frozen confirmation configuration: `configs/pilot_v2_confirm.json` (pushed in `a770c8a` before any confirmation job)
* Report (Chinese, 12 questions, decisions A–G): [`PILOT_V2_REPORT.md`](PILOT_V2_REPORT.md)
* Run log and GPU ledger: `results/pilot_v2/RUN_LOG.md`, `results/pilot_v2/budget.json`, `results/pilot_v2/jobs.csv`
* Results: `results/pilot_v2/{explore,confirm,hs_diag}/` · Figures: `figures/v2/` (PDF + PNG)

**Outcome (confirm2 = unseen WikiText, cross2 = C4; 5.55 of 8 GPU-h).**

| Decision | Outcome |
|---|---|
| A: more data + steps | ✓ (marginal): −20.6 % [19.0, 22.2] residual ΔNLL for M1 r128; not saturated; does not transfer to C4 |
| B: untied encoder/decoder | ✗: +1.3 % at T2, +6.1 % at 4000 steps; M3 r64 is worse than M1 r128 at equal parameters |
| C: scale-only explanation | ✓ at r128 (per-direction scale explains all of M3's gain) |
| D: depth-confounded super-additivity | ✓: zero update is 7–8× super-additive; projections are sub-additive, and loops contract their errors |
| E: geometric explanation of random projections | ✓: held-out R² 0.88; worst rank 768 |
| F: Architecture Go | Strong Go ✗; Go only as a point estimate on confirm2 (M3 r128: +4.3 % PPL, R 0.86, −1.9 pp downstream); not replicated on C4; still clearly worse than full 3 loops |

The HellaSwag anomaly is not a scoring bug: the scorer agrees 100 % with lm-eval-harness without BOS. PCA
selectively raises the likelihood of wrong endings.

## Layout

```
configs/            experiment + frozen confirmation configs (sha256-verified)
manifests/          data / model / run manifests
src/looprank/       loop runner (explicit Ouro loop), projections, statistics, data, bases
scripts/            stage entry points; scripts/slurm/ submit guard + job templates
tests/              unit tests (run through Slurm CPU jobs)
results/pilot_v1/   summaries (large per-sample files stay local; sha256 in manifests)
figures/v1/         figures
```

## Running

Every computation (including unit tests, analysis and plotting) runs through Slurm. Never submit directly with
`sbatch`; use the guard, which enforces the account-wide 2-GPU cap and the 10 GPU-hour Pilot v1 budget:

```bash
scripts/slurm/submit.sh --status                                   # budget + account-wide GPU usage
scripts/slurm/submit.sh --cpu --name tests --time 00:20:00 -- -m pytest -q tests
scripts/slurm/submit.sh --name stage0 --time 00:30:00 -- scripts/stage0_audit.py
```

Environment: `.venv` is a pip-less venv layered on `/dataset1/zailong/envs/peft-sft-lab` (torch 2.11 + CUDA 12.8)
with `transformers==4.54.1` (Ouro requires `<4.56`) installed only inside `.venv` (see `requirements.txt`).
