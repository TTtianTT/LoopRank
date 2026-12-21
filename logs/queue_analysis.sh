#!/bin/bash
# After the confirmation job (confirm5 / cross5 evaluation + donor interventions) has finished: every CPU analysis in
# one CPU allocation — Decisions A-D, F (v5_analyze_confirm), Decision E on the 3B models (v5_analyze_mech), the 1B
# overlap series and the probe time course (both exploratory), figures 2-11 and the budget / job table.
cd /dataset1/zailong/workspace/LoopRank
DEP=${1:+--dep $1}
TC=""
for t in t300M t1000M t1500M stable_end; do
  TC="$TC|scripts/v5_analyze_mech.py --probe-dir mechanism/probe_tc/$t --donor-dir mechanism/none --seeds 3 --others B256,R7c2 --out mech_tc_$t.json"
done
IFS='|' read -r -a TCA <<<"${TC#|}"
scripts/slurm/submit_v5.sh --cpu --cpus 16 $DEP --name an-final --time 01:00:00 -- scripts/v3_chain.py --keep-going \
  "scripts/v5_analyze_confirm.py" \
  "scripts/v5_analyze_mech.py --others B256,R7c2 --out mechanism.json" \
  "scripts/v5_analyze_mech.py --probe-dir mechanism/probe1b --donor-dir mechanism/donor1b --seeds 0,1,2 --others O50,O0 --out mechanism_1b.json" \
  "${TCA[@]}" \
  "scripts/v5_figures.py" \
  "scripts/v5_budget.py" \
  "scripts/v5_artifact_manifest.py"
