"""Origin: cc (Claude Code, 2026-12-13) - Merge 3-fold strictly out-of-fold source predictions for N143.
Purpose: Combine oof_preds.npz from splits 0, 1, 2 across ConvNeXt-B400 and ConvNeXt-L200
into strict source-OOF dense teacher files `n143_oof_teacher_{b10,b01}.npz` covering 100% of tr.
"""
import os
import numpy as np

W = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")
OUT_DIR = f"{W}/runs/n143_oof_teachers"
os.makedirs(OUT_DIR, exist_ok=True)

for d in ("b10", "b01"):
    gs, ps = [], []
    names = None
    for f in (0, 1, 2):
        zb = np.load(f"{W}/runs/n143_oof_cnxb_f{f}_{d}/oof_preds.npz")
        zl = np.load(f"{W}/runs/n143_oof_cnxl_f{f}_{d}/oof_preds.npz")
        # Sort by G to align identically even if loader order differed
        ob, ol = np.argsort(zb["G"]), np.argsort(zl["G"])
        gb, gl = zb["G"][ob], zl["G"][ol]
        assert np.array_equal(gb, gl), f"G mismatch on fold {f} {d}"
        gs.append(gb)
        ps.append(0.5 * (zb["P"][ob] + zl["P"][ol]))
        if names is None:
            names = zb["names"]
    G_all = np.concatenate(gs)
    P_all = np.concatenate(ps, axis=0)
    ord_all = np.argsort(G_all)
    G_all, P_all = G_all[ord_all], P_all[ord_all].astype(np.float32)
    out_p = f"{OUT_DIR}/n143_oof_teacher_{d}.npz"
    np.savez(out_p, G=G_all, P=P_all, names=names)
    print(f"Wrote {out_p}: N={len(G_all)}, P={P_all.shape}, finite={np.isfinite(P_all).all()}")
