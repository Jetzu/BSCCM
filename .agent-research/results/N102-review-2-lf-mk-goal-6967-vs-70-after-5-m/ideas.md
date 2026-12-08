# N102 ideas (synthesis; families: Codex ideas + red-team, Claude outsider / assumption breaker / literature; each critiqued here)
| # | idea (source) | scale | est. gain | cost | decision |
|---|---|---|---|---|---|
| 1 | Larger in-domain-pretrained encoder family (ConvNeXt-B 200-ep SSL) as new members (lit: capacity beats forced diversity; last gain N085) | module | +.002-.005 | ~30 GPU-h | N103 (running) |
| 2 | Input-view members (brightfield/DPC/phase only; darkfield only) - diversity by construction (lit: data/view diversity survives) | paradigm | +.001-.005 | ~3 GPU-h | N104 (running) |
| 3 | Drop rep0 pooled labels from b10 training (AB #2; inductive, never run) | knob | +.001-.004 | ~1 GPU-h screen | N105 |
| 4 | Bias vs label-noise reference: model trained on the TEST draw's training-split fields, scored on the GOAL cells (AB #1, outsider #1) | analysis | decides whether .70 is reachable inductively | ~2 GPU-h | N106 (measurement) |
| 5 | Same-init weight soups of existing members (lit #3) | knob | +.001-.004 (variance only; AB: variance headroom .0033 total) | CPU | parked (variance channel nearly used up) |
| 6 | Rare look-alike ranking pairs for CD123/CD19 (codex #1) | module | 0-.003 | 1-2 GPU-h | parked -> next if N103/N104 fail |
| 7 | Per-cell stability ensemble weighting (codex #2) | module | 0-.003 | 1 day | parked (AB: weighting gains do not transfer across directions) |
| 8 | Morphology-balanced assay weighting (codex #3) | module | 0-.002 | 1 day | parked |
| 9 | Fluorescence-aperture mis-pairing audit (codex #4) | module | 0-.002 | 1-2 days | parked |
| 10 | Pearson/CCC loss on CD19/HLA-DR/CD56 (AB #3) | knob | 0-.002 | 1.3 GPU-h | parked (N062 pearson head flat) |
| 11 | Training-only nuisance head (outsider #3) | module | 0-.004 | 1 run | parked (FOV-RE composite heads already in E8) |
| 12 | External multi-donor WBC data as a third domain (outsider #4, lit #4) | paradigm | +.005-.02 (high variance) | 2-3 days | needs a verified dataset; N081 ImageStream co-training did not transfer |
| R1 | Rep0 label-QC re-base (.7068 on unchanged E8) | re-scope | - | 0 | USER RULING |
| R2 | Report GOAL with FOV-bootstrap 95 % CI + paired-change accept rule (lit #2, outsider) | re-scope | - | 0 | USER RULING |
| R3 | Per-marker noise-ceiling-normalised score (lit #1) | re-scope | - | 0.5 day | USER RULING |
| R4 | Prospective evaluation on new isolations (codex re-scope #1) | re-scope | - | lab time | USER RULING |
Cross-critique: Claude on Codex's 5 ideas - each forecasts 0-.003 and targets cells/labels the AB shows are a shared bias, so they
rank below new information sources; Codex's red-team on Claude's diagnosis narrowed "unresolvable" to the absolute score only.
Portfolio: N103 module, N104 paradigm, N105 knob (+ N106 measurement). Parked -> notebook/TODO.md.
