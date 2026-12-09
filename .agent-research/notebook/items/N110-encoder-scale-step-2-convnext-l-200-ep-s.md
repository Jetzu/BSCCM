# N110 · Encoder scale step 2: ConvNeXt-L 200-ep SSL members + ConvNeXt-B SSL continued to 400 ep, added to E10 (E14 vs .7021)

type: exp · date: 2026-12-08 · status: done
goal_effect: improved · scale: knob · value: 0.70325

## Goal
Push the SSL encoder recipe (the change behind the N085 and N103 ensemble gains; architecture and SSL length confounded there, see N103
Outcome) one step further and test whether E10 + the new members clears the record bar .7021.

## Plan
Verbatim copy of results/N110-encoder-scale-step-2-convnext-l-200-ep-s/PREREG_N110.md. Timing evidence: file mtime 2026-12-07 09:08:49.56 CET; job 1567256 Submit
2026-12-07T09:08:49 (sacct, 1-s resolution); the file was written earlier in the same shell command that then called sbatch.
Note: its first line calls encoder scale 'the one lever'; N103's gate review showed size and SSL length are confounded, so read it as
'the SSL encoder recipe'.

# N110 PRE-REGISTRATION (written 2026-12-07 09:08:49 CET before any N110 run; to be copied verbatim into the N110 item Plan)
Encoder scale, bundled (stall 4/5; the one lever that moved single models and the ensemble twice: N085, N103).
Arm L: ConvNeXt-L in-domain SSL = the N103 recipe with --arch convnext_large (200 ep, bs 512, 2 views, lr .002, lam .05, proj 256,
  rows all, --exclude-batch <test draw>, seed 0), one per direction (ex0 for b10, ex1 for b01), 1 H200 each (B peak 54 GB -> L ~90 GB).
  Fine-tunes per direction = the N103 four (plain s0, plain s1, tpfov s0, panel s0) with arch convnext_large and the L encoder
  -> members cnxl_plain (seed mean), cnxl_comp (tpfov singles + panel pooled).
Arm B400: ConvNeXt-B SSL continued from the N103 epoch-200 weights for 200 more epochs (weights-only init, fresh optimizer, 2-epoch
  warmup, cosine to 0; needs a small train_ssl_lf.py --init-from change, gated before launch), same four fine-tunes -> cnxb4_plain, cnxb4_comp.
PRIMARY: GOAL(E10 + cnxl_plain + cnxl_comp + cnxb4_plain + cnxb4_comp, 14 equal members) > .7021 (record .6967 + 2 x .0027).
  If arm B400 fails to launch or finish, PRIMARY = E12 = E10 + the two L members (same bar).
Kill: E14 (or E12) <= .6993 (= E10, N103).
Secondary: E12 (E10 + L), E12' (E10 + B400); best-12 swap (E10 with cnxs members replaced); single plain L vs B vs S (seed means,
  seeds as replicates); per-target deltas; paired field-bootstrap CI vs E8 and vs E10 (n103_score.py logic).
Budget: L SSL ~23 + ~11 H200-h, L fine-tunes ~18 GPU-h, B400 SSL ~15 h + fine-tunes ~8 h => ~75 GPU-h, under the user's 12-04
  instruction "go on with as much compute as you need to progress fast".

## Changes
B400 status 2026-12-08: SSL ex0 job 1579971 COMPLETED (runs/n110_ssl_cnxb_400_ex0/encoder_final.pt, 351 MB); the b01 fine-tunes
1583739-1583742 were CANCELLED before start (deliberate: cluster move) and the b10 fine-tunes (n110_submit_ft_B4.sh lines 8-11) were
never submitted. E12' is unscored; resubmit with n110_submit_ft_B4.sh on the new cluster (HANDOFF Part C).
scripts/train_ssl_lf.py --init-from PATH: weights-only start (model + projector) from an SSL ckpt.pt with the same arch / proj-dim /
excluded draws / rows policy AND identical saved training rows (leakage guard), SIGReg only (refused with --objective dino: the DINO
teacher would stay random); fresh optimizer, 2-epoch warmup and cosine; ignored once out/ckpt.pt exists; kept out of the resume
config (legacy checkpoints and preempt-resumes compare equal). Arm B400 uses --seed 1000: batch permutations are seeded by
seed + epoch, so its seeds 1000-1199 are disjoint from N103's 0-199 (seed 1 would have replayed 199 of them, gate 7713b3e7 AF2). tests/test_train_ssl_lf.py InitFromTest (warm start changes the first loss, resume ignores the flag value,
exclusion / row / DINO guards raise): plus projector restored and optimizer/schedule counters fresh; all trainer tests pass (tests_train_ssl_lf_1208.txt). Needed only for arm B400 (arm L uses --arch convnext_large, no code change).

## Evidence
Arm L SSL: 1567256 (ex0) / 1567257 (ex1), n110_ssl_L.sbatch, 1 H200 each (peak 75 GB), preempted and resumed by preempt-run.sh
(1567256 -> 1572465 -> 1575655 -> 1576692; 1567257 -> 1572543), both epoch 200 (ex1 2026-12-07 16:17, ex0 2026-12-08 03:21;
final loss .078 / .087, effective rank 69.8 / 37.4).
Arm L fine-tunes: 1579074-1579081 (n110_ft.sbatch, 1 GPU each, ~35 min), runs n110_cnxl_{plain_s0,plain_s1,tpfov_s0,panel_s0}_{b10,b01}.
INTERIM (n110_score.py --interim: L arm only, secondary sets, no verdict; every member's result.json arch + init_ssl checked,
  recipe identical to its N103 twin except arch/encoder, no --init-full, predictions not an affine copy of N103's):
  E10 .69931; E12 = E10 + cnxl_plain + cnxl_comp .70084 (b10 .71077 / b01 .69091): vs E10 +.00153 [+.00026, +.00292],
  vs E8 +.00411 [+.00197, +.00652] (paired field bootstrap); swap10-L (E10 with the ConvNeXt-S members replaced by L, 10 members)
  .70093, vs E10 +.00162 [+.00008, +.00321]. First ensembles with GOAL >= .70 (the project target); below the record bar .7021.
  single plain seed means: L .68017 (s0 .6768 / s1 .6835), B .67435, S .66893.
  Calibration boundary (K048): like every GOAL since N005, these use per-slide input scales fitted on each test slide's own background
  pixels (no labels); whether that is allowed under the inductive rule is an open user ruling.

FINAL (JURECA dc-hwai, N123 jobs 15984134 (b10) / 15984135 (b01), 2026-12-09): arm B400 fine-tunes n110_cnxb4_{plain_s0,plain_s1,
tpfov_s0,panel_s0}_{b10,b01}, recipe = n110_submit_ft_B4.sh, encoders restored from HF Jetzu77/BSCCM ssl_encoders/convnext_b_ssl400_trained_on_draw{1,0};
provenance checked: HF config exclude_batch [0] -> runs/n110_ssl_cnxb_400_ex0 (b10), [1] -> ex1 (b01); all 342 encoder tensors of each
restored encoder_final.pt torch.equal to its own HF file and not to the other. Scored with `python3 -I n110_score.py` (n110_scores.csv, n110_per_target.csv).
PRIMARY: E14 = E10 + cnxl_plain + cnxl_comp + cnxb4_plain + cnxb4_comp GOAL .70325 (b10 .71288 / b01 .69363, MM3 .78752) > bar .7021 -> PASS.
vs E8 +.00652 [+.00335, +.01007]; vs E10 +.00394 [+.00168, +.00658] (paired field bootstrap). Secondary: E12' = E10 + B400 .70294;
best-12 swap (E10, ConvNeXt-S -> L + B400) .70383 (post hoc, not the primary); single plain seed means: B400 .68341 (s0 .69045 / s1 .67636),
L .68017, B .67435, S .66893 -> longer SSL (B400) beats a larger encoder (L) per single model.

## Outcome
<!-- on close: bin/effect.sh N110 improved|flat|worse --value V | --void  (n/a --why infra|measurement) [--scale knob|module|paradigm] -->
<!-- then (registered projects with paper/): paper.sh si-add N110  = the SI_detailed entry, <= 1 page, one figure; state.sh lists "SI DUE" -->
IMPROVED (pre-registered): E14 .70325 > .7021 = new record (E8 .6967 -> +.0065, CI excludes 0) and the first pre-registered
ensemble above the user's .70 target. Mechanism: the SSL encoder recipe (longer in-domain SSL on the source draw), not size alone.
Caveats: (1) one fine-tune seed per composite member; (2) the K048 calibration boundary (per-slide input scales fitted on each test slide's
own background pixels, no labels) applies as to every GOAL since N005 and awaits a user ruling; (3) the B400 fine-tunes ran on JURECA
(H100, torch 2.9.1) while all other members ran at FAU; E8 and E12 reproduce exactly on JURECA (N123), so the platform does not shift scores.

## Outputs
Plot: .agent-research/plots/common-11-r_2026-12-09_0848.png (data: .agent-research/results/N110-encoder-scale-step-2-convnext-l-200-ep-s/n110_plot.csv; b10/b01 as paired points)
<!-- files in .agent-research/results/N110-slug/ + external absolute paths -->

## Next
