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
