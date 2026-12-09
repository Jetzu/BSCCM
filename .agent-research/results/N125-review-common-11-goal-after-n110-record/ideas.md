# N125 ideas and portfolio (Claude synthesis, 2026-12-09)
Inputs: agents/outsider.md, assumptions.md (+ .80 addendum), redteam.md, lit_neighbours.md, scout_data.md, lit_crossdonor.md (pending at
draft time); first-hand checks verify_slide_offsets.md, label_agreement.md.

## What changed in our understanding
1. Diagnosis "donor/draw shift, cure = more donors" BREAKS in its specific form (redteam F1/F2/F11, reproduced): one slide per marker per
   draw, within-draw replicate slides differ more than draws (grp:CD45 .881 vs .578); the N106/N109 oracle trained on the test slide.
   Draw/slide shift is worth at most ~.018 of the .097 gap to the new .80 target (best-of-arms .7208).
2. Label uncertainty caps the weak targets: CD19 labels from equally defensible background models agree r .24-.43; CD56 .67-.76;
   draw-1 HLA-DR .76 (label_agreement.md). These targets sit at .36-.63 under every arm. .80 on the current metric is very likely
   unreachable -> user ruling requested (labels / target set / external multi-marker goal).
3. Literature (lit_neighbours.md): single-source loss/readout changes stay in one error class (D'Amour underspecification; Gontijo-Lopes;
   Mehra 2024: only different pretraining data or head init diversify); extra sources help only with explicit per-source modelling
   (CellPainTR source tokens; Khosla shared + per-dataset bias); CLIP alignment loses to baseline encoders under patient splits (HESCAPE).

## Ranked ideas (P(success) x gain / cost)
| # | idea | source | scale | cost | expected | rank |
| 1 | Label-reliability ceiling per target: null-label variance on unstained slides 2/17/19 through the v10 extraction; ceiling r = sqrt(rel) | assumptions (a), redteam I5 | analysis | CPU ~1 d | decides if .80 is possible | 1 (gate) |
| 2 | Learned external co-expression prior (Cleanet 26-marker FCS ~500k PBMC events, S-BIAD452 9 markers) applied in MARKER space to E14 head outputs: E[HLA-DR, CD19 | other heads] -> routes B-vs-T identity (K051) | outsider 1, assumptions I1, redteam I2 | module | CPU <1 d | +.002-.005 | 2 |
| 3 | Source-decomposed multi-source training: shared head w0 + per-source delta (L2) + instrument adapter; sources = BSCCM slides (slide-as-environment) + S-BIAD452 donors + Cleanet; predict with w0. Falsifier first: leave-one-donor-out inside S-BIAD452 (single vs pooled vs decomposed), which is also diagnosis falsifier (b) | lit_neighbours A, outsider 2 | paradigm | ~12 GPU-h falsifier, ~30 GPU-h BSCCM | +0-.006 (ceiling ~.015) | 3 |
| 4 | SSL corpus diversification: ConvNeXt-B SSL on BSCCM source draw + S-BIAD505 BF/oblique/phase + S-BIAD452 BF + Cleanet light-loss (never test-draw images) as a decorrelated member; keep only if residual r vs E14 < .85 | lit_neighbours B, assumptions I3 | module | ~40 GPU-h | +.002-.006 | 4 |
| 5 | N117 follow-up: rebuild all b01 members with --w-cls 0 (pre-registered) | N117 | knob | ~12 GPU-h | +.002-.004 | 5 |
| 6 | Per-slide error decomposition + slide-bootstrap noise (metric hygiene) | redteam I4, assumptions A5 | analysis | CPU 2 h | measurement | with 1 |
| 7 | Oracle without test slides (N106 rerun excluding test-slide fields) | redteam I1 | analysis | ~6 GPU-h | measurement | parked |
| 8 | Generative inversion p(image emb | markers, slide code) | outsider 4 | paradigm | ~6 GPU-h + 1 wk | -.02..+.02 | parked |
| 9 | Physics-based LED-array augmentation after a draw-classifier test | outsider 3 | module | 3-4 d | +.005-.015 if instrumental | parked |
| 10 | CLIP / BLEEP image<->profile contrastive alignment | outsider 5 | paradigm | 15 GPU-h | 0..+.01; HESCAPE negative | rejected |

## Portfolio (>= 3 exp: paradigm + module + <= 1 knob) + gate analysis
- N126 analysis: label-reliability ceiling + per-slide decomposition (ideas 1+6). Gate for the .80 discussion; runs first on CPU.
- N127 exp module: external marker co-expression prior on E14 outputs (idea 2). CPU.
- N128 exp paradigm: source-decomposed multi-source training, S-BIAD452 leave-one-donor-out falsifier first, then BSCCM (idea 3).
- N129 exp module: SSL corpus diversification member (idea 4), after S-BIAD505/Cleanet downloads and segmentation.
- N130 exp knob: N117 follow-up, all b01 members --w-cls 0 (idea 5).
Compute: ~12 + 30 + 40 + 12 ~= 95 GPU-h (~24 node-h on dc-hwai) > 25 GPU-h -> covered by the user's standing 2026-12-04 instruction
"go on with as much compute as you need to progress fast"; mentioned to the user. Unchosen ideas 7-9 -> TODO.md.
