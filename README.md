# LoopRank

**How Much State Does a Looped Transformer Need?**

LoopRank asks whether a looped (weight-shared, recurrent-depth) Transformer's internal computation width
can be separated from the dimension of the *dynamic* state it carries across loops. Main model:
`ByteDance/Ouro-1.4B` (24 shared decoder layers × 4 loops, d = 2048), frozen.

Work happens on branches `cc/pilot-*`; see the branch README for the current pilot.
