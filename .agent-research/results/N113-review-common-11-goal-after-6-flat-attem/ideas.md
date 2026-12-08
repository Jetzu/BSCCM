# N113 ideas (synthesis; sources: agents/assumption_breaker.md (AB), lit_crossdonor.md (LC), lit_neighbours.md (LN), outsider.md (O),
# codex_ideas.md (CX), codex_diag_redteam.md (RT); first-hand checks: n113_verify_ab.txt, n113_lymph_ceiling.csv, web-fetch of 2 papers)
| # | idea (source) | scale | est. gain | cost | decision |
|---|---|---|---|---|---|
| 1 | Source-OOF cross-head stacked readout for HLA-DR / grp:CD45 / dim targets (AB 1, CX 1, O 3 as the cheap form of a joint decoder) | module | +.003-.008 (test-fitted ceiling +.016; sign flip of the HLA-DR gran bias) | ~1.2 GPU-h | N114 |
| 2 | DSU / ABRA feature-statistic uncertainty, single-source DG (LC 1, LN; ABRA RxRx1-WILDS 28.7 -> 39.6 verified) | module | +.000-.004 single; ensemble only if decorrelated | ~1.5 GPU-h | N115 |
| 3 | Lineage-specialist cascade, lymph at zoom 2 (AB 2, CX 3; ceiling: within-lymph r .5 -> +.005, .7 -> +.034) | paradigm | P ~.15, up to +.01-.03 | ~4 GPU-h | N116 (wild bet) |
| 4 | --w-cls 0 on b01 (direction-asymmetric gate supervision; CX 4) | knob | 0-+.005 b01 (low confidence) | ~.7 GPU-h | N117 (only knob) |
| 5 | Physics acquisition augmentation (LN A, O 2) | knob/module | <= +.0025 (N041 measured) | - | rejected: refuted by N041; lit: input-space aug closes ~8 % of batch gaps |
| 6 | Early-layer invariance front-end / instance norm (LN B) | module | +.003-.01, risk of losing intensity signal | ~1 GPU-h | parked (TODO); after N115 (same mechanism family, cheaper first) |
| 7 | C-Mixup label-distance mixup (LN C) | knob | +.002-.008 (low-data evidence) | ~1 GPU-h | parked (TODO) |
| 8 | Marker-positive balanced sampling (LC 2) | knob | +.003-.008, CD123/CD19 trade-off seen in N041 | ~1 GPU-h | parked (N041 tail05 already failed to transfer) |
| 9 | Slide-conditional nuisance heads / slide pseudo-domains (O 1, O 2) | module | +.002-.006 | ~1 GPU-h | rejected for now: one slide per single-marker target per draw (AB) -> no within-target slide variation to learn; FOV-RE readout already in the composite members |
| 10 | Predict withheld high-angle darkfield energy as auxiliary (CX 5) | paradigm | ~+.005 (CD123) | ~1 GPU-h + build | parked (TODO; overlaps parked reconstructive SSL H) |
| 11 | External joint marker prior / joint-labelled optics-matched specimens / same-cell reacquisitions (O 3, CX 2, CX 6) | paradigm | +.005-.015 | lab time | USER (needs new acquisitions or a ruling on external co-expression priors) |
| 12 | V-REx / GroupDRO over slides or FOVs (LC 4, LN) | knob | <= +.003 | - | rejected (overlaps N060-N065, N100) |
| 13 | Neighbour / field context input (AB 5) | knob | low (K029: FOV offsets not image-visible) | - | rejected |
| R1 | Paired field-bootstrap acceptance rule (LN D, AB 3, RT): all-19 vs E8 +.0050 [+.0011, +.0096] | re-scope | - | 0 | USER RULING |
| R2 | Replicate-QC scoring (b01 grp targets on rep1 only: .7138; N095 rep0 QC .7068) | re-scope | - | 0 | USER RULING |
| R3 | Noise-ceiling / within-FOV normalised score (within-FOV mean r .743/.740) | re-scope | - | .5 d | USER RULING |
Portfolio (rule: >= 3 exp, >= 1 paradigm, >= 1 module, <= 1 knob): N116 paradigm (wild bet), N114 + N115 modules, N117 knob. All
pre-registered against the record bar .7021 with the current best ensemble as baseline; screen 1 seed; total ~8 GPU-h (+ N110 B400 ~4).
Cross-critique: the red-team's simpler explanation (correlated members + absolute bar) predicts N114-N117 all FLAT unless they add
information the members lack: N114 (other heads' labels), N116 (lineage-specific features), N115 (invariance) are chosen because each
adds something the 19 members do not share; N117 removes a direction-specific signal.
