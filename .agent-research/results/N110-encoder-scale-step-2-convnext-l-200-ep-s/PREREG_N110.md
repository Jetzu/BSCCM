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
