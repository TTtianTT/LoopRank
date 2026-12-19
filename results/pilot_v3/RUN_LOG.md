# Pilot v3 run log

All times are local (UTC+8) on 2026-12-19 unless noted. GPU-hours = allocated GPUs × elapsed (sacct); every job,
including failed/cancelled ones, is listed in `jobs.csv` / `submissions.tsv`.

## Audit (login node: git, file inspection, downloads only)

| time | action | result |
|---|---|---|
| 21:40 | branch `cc/pilot-v3` from `01d8754` | ok |
| 21:41 | cluster check | B300q node02 idle (8 GPUs), node01/03 partly used; B200q node04 2 free; no GPU QOS limit (`sacctmgr show qos` empty) ⇒ the project submitter enforces the 2-GPU cap |
| 21:43 | tokenizer download (Llama-2 32K via TinyLlama/TinyLlama_v1.1@ff3c701f) | ok |
| 21:44 | FineWeb-Edu shard download into `data/raw/fineweb_edu` | **failed**: `curl (23)` = `Disk quota exceeded` on /dataset1 after 2.9 GB (the user's /dataset1 quota is full); partial files deleted, /dataset1 writable again |
| 21:50 | v3 large-file storage moved to `/export/home4/zailong/looprank_v3` (symlinks `data/raw/{fineweb_edu,lambada,blimp}`, `cache/pilot_v3`) | ok |
| 21:51 | FineWeb-Edu `sample/10BT/000_00000.parquet`, `001_00000.parquet` | ok, sha256 = HF LFS oids (`b1ba7b2c…`, `3fcf2dc6…`) |
| 21:53 | LAMBADA (EleutherAI/lambada_openai, en, 5153 items), BLiMP (nyu-mll/blimp@877fba08, 67 subsets) | ok |
| 21:55 | `scripts/slurm/submit.sh`: `--pilot v3` (prefix `l3-`, 20 GPU-h, B300q); `--wait-slot` releases the lock while waiting | ok (`bash -n`, `--status`) |

## v2 erratum (job count)

`PILOT_V2_REPORT.md` says 45 Slurm jobs (17 GPU, 28 CPU). That number is the `budget.json` snapshot written by job
87431 (`l2-an-final`, 17:25). Four CPU-only jobs followed (87432 `figs`, 87433 `figs`, 87434 `mc-table`,
87435 `budget`): final total 49 jobs (17 GPU + 32 CPU), GPU-hours unchanged at 5.5494. `jobs.csv` lists 87435 as
RUNNING because it recorded itself; sacct: COMPLETED in 3 s. The v2 report is left unchanged.
