# LoopRank Pilot v1 — run log

Generated from `sacct` (all `lr-*` jobs since 2026-12-19T00:00). GPU-h = allocated GPUs × elapsed; failed, cancelled and debug jobs are included. Total **2.240 GPU-h** of the 10.0 GPU-h budget.

| job | name | state | elapsed | GPUs | GPU-h | node |
|---|---|---|---|---|---|---|
| 87037 | lr-tests | CANCELLED by 2006 | 4m55s | 0 | 0.000 | node01 |
| 87038 | lr-prep | CANCELLED by 2006 | 4m54s | 0 | 0.000 | node01 |
| 87043 | lr-tests | FAILED | 0m08s | 0 | 0.000 | node02 |
| 87044 | lr-prep | FAILED | 0m17s | 0 | 0.000 | node02 |
| 87049 | lr-tests | FAILED | 0m10s | 0 | 0.000 | node02 |
| 87050 | lr-prep | COMPLETED | 1m20s | 0 | 0.000 | node02 |
| 87051 | lr-tests | COMPLETED | 0m14s | 0 | 0.000 | node02 |
| 87052 | lr-stage0 | COMPLETED | 1m09s | 1 | 0.019 | node02 |
| 87059 | lr-stage1 | COMPLETED | 1m54s | 1 | 0.032 | node02 |
| 87060 | lr-audit-md | COMPLETED | 0m02s | 0 | 0.000 | node02 |
| 87061 | lr-sweep-wtdev | COMPLETED | 4m15s | 1 | 0.071 | node02 |
| 87062 | lr-stage3-grads | FAILED | 1m51s | 1 | 0.031 | node02 |
| 87063 | lr-an-stage1 | COMPLETED | 1m44s | 0 | 0.000 | node02 |
| 87064 | lr-stage3-grads | COMPLETED | 2m05s | 1 | 0.035 | node02 |
| 87065 | lr-stage3-learn | COMPLETED | 13m37s | 1 | 0.227 | node02 |
| 87066 | lr-sweep-func | COMPLETED | 2m50s | 1 | 0.047 | node02 |
| 87067 | lr-an-sweep | COMPLETED | 0m06s | 0 | 0.000 | node02 |
| 87068 | lr-an-sweep | COMPLETED | 0m07s | 0 | 0.000 | node02 |
| 87069 | lr-sweep-c4dev | COMPLETED | 3m34s | 1 | 0.059 | node02 |
| 87070 | lr-learn-xA | COMPLETED | 25m13s | 1 | 0.420 | node02 |
| 87071 | lr-an-c4 | COMPLETED | 0m06s | 0 | 0.000 | node02 |
| 87072 | lr-sweep-learn | CANCELLED by 2006 | 0m04s | 1 | 0.001 | node02 |
| 87073 | lr-sweep-learn | COMPLETED | 0m57s | 1 | 0.016 | node02 |
| 87074 | lr-an-learn | COMPLETED | 0m05s | 0 | 0.000 | node02 |
| 87075 | lr-learn-xB | COMPLETED | 20m20s | 1 | 0.339 | node02 |
| 87076 | lr-pytest | COMPLETED | 0m13s | 0 | 0.000 | node02 |
| 87077 | lr-an-sweep | COMPLETED | 0m07s | 0 | 0.000 | node02 |
| 87079 | lr-figures | COMPLETED | 0m15s | 0 | 0.000 | node02 |
| 87092 | lr-prep-qwen | COMPLETED | 0m40s | 0 | 0.000 | node02 |
| 87094 | lr-prep-big | COMPLETED | 10m20s | 0 | 0.000 | node02 |
| 87105 | lr-sweep-learnX | COMPLETED | 0m45s | 1 | 0.013 | node02 |
| 87106 | lr-mc-smoke | COMPLETED | 1m56s | 1 | 0.032 | node02 |
| 87115 | lr-dbg-b1 | COMPLETED | 0m24s | 1 | 0.007 | node02 |
| 87116 | lr-learn-big | COMPLETED | 14m22s | 1 | 0.239 | node02 |
| 87117 | lr-dbg-mask | COMPLETED | 0m26s | 1 | 0.007 | node02 |
| 87118 | lr-an-sweep | COMPLETED | 0m07s | 0 | 0.000 | node02 |
| 87119 | lr-s6-audit | COMPLETED | 0m42s | 1 | 0.012 | node02 |
| 87120 | lr-audit-md | COMPLETED | 0m03s | 0 | 0.000 | node02 |
| 87121 | lr-s6-moments | FAILED | 1m23s | 1 | 0.023 | node02 |
| 87122 | lr-s6-grads | COMPLETED | 2m19s | 1 | 0.039 | node02 |
| 87123 | lr-s6-learn | COMPLETED | 6m18s | 1 | 0.105 | node02 |
| 87125 | lr-sweep-learnB | COMPLETED | 0m45s | 1 | 0.013 | node02 |
| 87126 | lr-an-sweep | COMPLETED | 0m06s | 0 | 0.000 | node02 |
| 87140 | lr-freeze | COMPLETED | 0m10s | 0 | 0.000 | node02 |
| 87143 | lr-confirm-lm | COMPLETED | 4m51s | 1 | 0.081 | node02 |
| 87144 | lr-confirm-mc | COMPLETED | 13m16s | 1 | 0.221 | node02 |
| 87153 | lr-s6-sweep | COMPLETED | 2m50s | 1 | 0.047 | node02 |
| 87154 | lr-an-confirm | COMPLETED | 0m10s | 0 | 0.000 | node02 |
| 87170 | lr-s6-sweepC | COMPLETED | 4m46s | 1 | 0.079 | node02 |
| 87171 | lr-an-s6 | COMPLETED | 0m03s | 0 | 0.000 | node02 |
| 87178 | lr-s6-dense | COMPLETED | 1m32s | 1 | 0.026 | node02 |
| 87179 | lr-an-confirm | FAILED | 0m05s | 0 | 0.000 | node02 |
| 87180 | lr-an-s6 | COMPLETED | 0m04s | 0 | 0.000 | node02 |
| 87182 | lr-an-confirm | COMPLETED | 0m37s | 0 | 0.000 | node02 |
| 87183 | lr-an-qwen | COMPLETED | 0m04s | 0 | 0.000 | node02 |
| 87186 | lr-figures | COMPLETED | 0m16s | 0 | 0.000 | node02 |
| 87187 | lr-runlog | COMPLETED | 0m02s | 0 | 0.000 | node02 |
| 87189 | lr-manifest | COMPLETED | 0m08s | 0 | 0.000 | node02 |
| 87190 | lr-figures | COMPLETED | 0m16s | 0 | 0.000 | node02 |
| 87191 | lr-figures | COMPLETED | 0m16s | 0 | 0.000 | node02 |
| 87195 | lr-s6-spec | COMPLETED | 0m15s | 0 | 0.000 | node02 |
| 87197 | lr-runlog | RUNNING | 0m03s | 0 | 0.000 | node02 |
