# N095 ideas (synthesis; ranked by P(success) x gain / cost)
Sources: agents/lit_sota.md, agents/lit_neighbours.md, agents/assumption_breaker.md (+ ab_data/), agents/outsider.md, codex/ideas.md,
codex/diag_redteam.md. All gains are GOAL (two-direction mean) planning estimates; record bar > .7021.

| # | idea (source) | scale | targets | est. gain | cost | decision |
|---|---|---|---|---|---|---|
| 1 | E8-teacher noisy student on v10: dense pseudo-labels for every unmeasured target of every source cell (outsider #3, AB #3; K033 was the only model-side gain, N040 +.0103 single / +.0037 ensemble with a .6527 teacher) | knob | coverage | +.002-.004 as E8 member | ~3 GPU-h | PORTFOLIO (knob) |
| 2 | Field-balanced supervision: equal loss weight per (slide, FOV) per target, i.e. more independent fields per unit of label budget (codex #1) | module | coverage / FOV-shared label error | 0-.004 | ~2.6 GPU-h + small code | PORTFOLIO (module) |
| 3 | Wright-morphology auxiliary: teach the LF encoder continuous nucleus/granule descriptors measured on the paired Wright images of the source draw (codex #5; N092 showed LF<->Giemsa cell identity is real) | paradigm | within-type information (new training signal) | 0-.004 | 0-GPU falsifier first, 2-3 days build | PORTFOLIO (paradigm, falsifier first) |
| 4 | Down-weight rep0 pooled labels in b10 training (AB #2; inductive) | knob | label artefact | +.001-.004 | 1.5 GPU-h | parked (second knob not allowed) |
| 5 | Tobit/censored loss alone at 10 epochs (lit_neighbours #2) | knob | censored targets | ≤ +.002 | 1.3 GPU-h | parked (AB refuted censoring as the limit) |
| 6 | Single-marker outputs supervise the pooled residual, source out-of-fold (codex #2) | paradigm | joint output information | 0-.004 | 1-2 GPU-h | parked: AB measured cross-direction stacker -.06/-.07, blend +.0005 |
| 7 | Field-randomised background views (codex #3) | module | LF background response | 0-.003 | 2 days | parked (N041 physics aug flat) |
| 8 | Gradient-conflict projection for the draw-0-only gate head (codex #4) | module | aux-head asymmetry | 0-.003 | ≤ .2 GPU-h screen | parked |
| 9 | Per-slide label likelihood (scale/offset/noise per slide, FOV random effect) (outsider #1, lit) | module | label noise | +.001-.003 | 2M | parked: FOV-RE head already an E8 member (N062/N065) |
| 10 | Rep0 label-QC re-base (AB #1: E8 -> .7068/.7090) | re-scope | measurement | n/a (not progress) | 0 | USER RULING needed |
| 11 | Report GOAL with a FOV-bootstrap 95 % CI (± .018) (AB #4) | re-scope | measurement | n/a | 0 | USER RULING needed |
| 12 | Re-unmix fluorescence with shared spectra + autofluorescence term (lit_sota I4) | re-scope | label definition | possibly > .0054 | 1-2 days | USER RULING needed (re-base) |

Chosen portfolio (one each scale): #1 knob, #2 module, #3 paradigm (falsifier first). Sum of GPU ~6 GPU-h (< 25).
Declined/refuted directions respected (declined.md). Parked ideas -> notebook/TODO.md.
