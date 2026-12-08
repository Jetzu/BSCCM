# N103 · Scale the encoder that gave the last ensemble gain: ConvNeXt-B 200-epoch in-domain SSL (source draw only) + plain/composite fine-tunes as 2 new E8 members

type: exp · date: 2026-12-04 · status: done
goal_effect: flat · scale: module · value: 0.6993

## Goal
Review N102 (open): the only ensemble gain since N053 came from a new, longer-pretrained encoder (N085 ConvNeXt-S 120-ep members,
+.0038); ninth members built from E8's own signal add <= +-.0015 (Codex paired field-bootstrap, N102 codex/diag_redteam.md). Test whether
a larger in-domain-pretrained encoder adds diversity. User 12-04: "go on with as much compute as you need to progress fast".

## Plan
PRE-REGISTERED 2026-12-04 before any N103 run. SSL: scripts/train_ssl_lf.py --arm aug --arch convnext_base --epochs 200 --bs 512
--views 2 --lr 0.002 --lam 0.05 --proj-dim 256 --rows all --exclude-batch <test draw> --seed 0 (= the n085_ssl_cnxs_120 recipe with
arch convnext_base and 200 epochs), one run per direction (ex0 for b10, ex1 for b01). Fine-tunes per direction, recipes = the N085
ConvNeXt-S members with --arch convnext_base and the new encoder: plain s0 + s1 (member cnxb_plain = mean), composite tpfov s0 +
panel s0 (member cnxb_comp = tpfov singles + panel pooled). PRIMARY: GOAL(E8 + cnxb_plain + cnxb_comp, 10 equal members) > .7021.
Secondary: E8 with the two ConvNeXt-S members replaced by the ConvNeXt-B ones; cnxb plain single vs cnxs plain single; MM3; paired
field-bootstrap CI of the change vs E8. Kill: E10 <= .6967. Estimate ~30 H100-h (SSL ~13 + ~6.5 h, 8 fine-tunes ~10 h); approved by the
user's 12-04 instruction.

## Changes
No code change (train_ssl_lf.py / train_lf.py with --arch convnext_base). n103_score.py written 2026-12-07 before any fine-tune finished.

## Evidence
SSL: 1545122 (ex0, draw-1 rows, for b10) and 1545123 (ex1, draw-0 rows, for b01), preempted once each and resumed from ckpt as
1546265 (ex0, from epoch 72) / 1546266 (ex1, from epoch 148); both reached epoch 200 (encoder_final.pt 2026-12-04 20:20 / 15:17).
ex0: loss .126 -> .079 and effective rank 33.1 -> 46.3 over epochs 72-200; ex1: loss .105 -> .095, rank 37.4 -> 40.3 over 148-200.
Fine-tunes 1566955-1566962 (n103_ft.sbatch, 1 GPU each, preempt; runs n103_cnxb_{plain_s0,plain_s1,tpfov_s0,panel_s0}_{b10,b01}).
n103_scores.csv (GOAL = mean of b10/b01; paired field bootstrap 2000 resamples per direction, independent streams):
  E8 .69673 (b10 .70657 / b01 .68689)
  E10 = E8 + cnxb_plain + cnxb_comp (PRIMARY) .69931 (.70962 / .68900): +.00258, 95% [+.00126, +.00409]
  E8-swap (ConvNeXt-S members -> ConvNeXt-B) .69848: +.00175, 95% [-.00002, +.00359]
  single plain, seed means: ConvNeXt-B .67435 vs ConvNeXt-S .66893 (+.0054), direction-dependent: b10 .69006 vs .67822 (+.0118),
  b01 .65863 vs .65963 (-.0010); per seed (mean of directions) s0 .6774 vs .6677, s1 .6713 vs .6702 (plot_single_seeds.csv).
n103_per_target.csv: E10 - E8 positive on 21 of 22 target x direction cells (largest CD123 b01 +.010, CD19 b10 +.009, CD3 b10 +.009;
only CD19 b01 -.001); broad and small, not concentrated on the b01 deficit markers (HLA-DR +.002/+.003, grp:CD45 +.000/+.001).
Plots: plots/goal-ensembles-n103_2026-12-07_0906.png (one value per set; the CI is in n103_scores.csv),
plots/goal-single-cnxb_2026-12-07_0906.png (seeds 0/1).

## Outcome
PRIMARY FLAT: GOAL(E10) .6993 is above the kill (.6967) and below the pre-registered bar .7021. The gain vs E8 (+.0026) is resolvable
by the paired field bootstrap (CI excludes 0) but below 2 x seed noise, so it is not a record under the project rule. Highest GOAL
measured so far. What changed is the SSL encoder recipe as a whole: architecture (ConvNeXt-S -> B) AND SSL length (120 -> 200 epochs)
together, so N103 does not isolate encoder size (gate 8ad4aca3 XF2/AF1). The ensemble gain also includes two extra members (10 vs 8):
at equal size (E8-swap) it is +.0018 with a CI touching 0. The single-model gain is b10-only (+.0118; b01 -.0010). The gain is broad
across targets, not a fix of the b01 HLA-DR / grp:CD45 deficit.
<!-- then (registered projects with paper/): paper.sh si-add N103  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->

## Outputs
results/N103-*/: n103_ssl.sbatch, n103_ft.sbatch, n103_submit_ft.sh, jobs.txt, n103_score.py, n103_scores.csv, n103_per_target.csv,
n103_single_by_seed_dir.csv, plot_single_seeds.csv, plot_goal_ensembles.csv.
Runs: /hnvme/workspace/v181bb10-bsccm/runs/n103_ssl_cnxb_200_ex{0,1}/ (encoder_final.pt, ckpt.pt), runs/n103_cnxb_*_{b10,b01}/.

## Next
