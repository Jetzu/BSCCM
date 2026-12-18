"""Origin: cc (Claude Code, 2026-12-18) - Export N171 matched-stem b10 Stage-1 ablation CSV & plot-compare CSV."""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
sys.path.insert(0, str(ROOT))
from bsccm.lineage import gmm_valley_threshold

W = Path(os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm"))
OUT = Path(__file__).resolve().parent
P85 = sorted(glob.glob(str(ROOT / ".agent-research/results/N085-*/n085_score.py")))[0]

src = open(P85).read()
src = src[: src.index("SETS = {")]
ns: dict = {}
exec(compile(src, P85, "exec"), ns)
Y, M, names = ns["Y"], ns["M"], [str(x) for x in ns["names"]]
SINGLE8 = ["CD45", "CD123", "CD19", "CD56", "CD14", "CD16", "HLA-DR", "CD3"]
S8_IDX = [names.index("single:" + m) for m in SINGLE8]
BS_LIN = [("T", "CD3"), ("B", "CD19"), ("NK", "CD56"), ("Mono", "CD14"), ("Neutro", "CD16"), ("Baso/pDC", "CD123")]
T_NPZ = np.load(W / "targets_v5cx_v10.npz", allow_pickle=False)
SLIDE, FOV = T_NPZ["slide"], T_NPZ["fov"]


def build_clean_gates(G: np.ndarray):
    fk = SLIDE[G].astype(np.int64) * 100000 + FOV[G].astype(np.int64)
    pos_c = {}
    for nm, mk in BS_LIN:
        j = names.index("single:" + mk)
        s = np.where(M[G, j] & np.isfinite(Y[G, j]))[0]
        y = Y[G[s], j]
        tu = gmm_valley_threshold(y, apply_mad_guard=(mk != "CD16"), seed=0)
        if mk in ("CD14", "CD16"):
            pos_c[nm] = s[y > tu]
        else:
            df = pd.DataFrame({"f": fk[s], "y": y})
            med = df.groupby("f")["y"].transform("median").to_numpy()
            cnt = df.groupby("f")["y"].transform("count").to_numpy()
            yw = y - med
            tw = gmm_valley_threshold(yw[cnt >= 3], apply_mad_guard=True, seed=0)
            pos_c[nm] = s[(y > tu) & (cnt >= 3) & (yw > tw)]
    y_true = np.concatenate([np.full(len(pos_c[nm]), i) for i, (nm, _) in enumerate(BS_LIN)])
    idx_all = np.concatenate([pos_c[nm] for nm, _ in BS_LIN])
    return y_true, idx_all


def main():
    arms = [
        ("n171_ab1_bs_ifc", "2-Corpus CNN (BSCCM+IFC)", 2, "ConvNeXt-B", ["n171_ab1_bs_ifc_s0_b10", "n171_ab1_bs_ifc_s1_b10"]),
        ("n171_ab2_bs_ifc_cl", "3-Corpus CNN (+Cleanet)", 3, "ConvNeXt-B", ["n171_ab2_bs_ifc_cl_s0_b10", "n171_ab2_bs_ifc_cl_s1_b10"]),
        ("n159_s1_cnxb", "4-Corpus CNN (+LymphoMNIST)", 4, "ConvNeXt-B", ["n159_s1_cnxb_s0_b10", "n159_s1_cnxb_s1_b10"]),
        ("n164_s1_cnxb", "5-Corpus CNN (+BBBC045, Ref)", 5, "ConvNeXt-B", ["n164_s1_cnxb_s0_b10", "n164_s1_cnxb_s1_b10"]),
        ("n161_s1_sbl_lymph", "4-Corpus SuperBloom-L (avg)", 4, "SuperBloom-L", ["n161_s1_sbl_lymph_s0_b10", "n161_s1_sbl_lymph_s1_b10"]),
        ("n170_s1_sbl_tok", "4-Corpus SuperBloom-L (CLS)", 4, "SuperBloom-L", ["n170_s1_sbl_tok_s0_b10", "n170_s1_sbl_tok_s1_b10"]),
        ("n163_s1_dbl_lymph", "5-Corpus DinoBloom-L (Ref)", 5, "DinoBloom-L", ["n163_s1_dbl_lymph_s0_b10", "n163_s1_dbl_lymph_s1_b10"]),
    ]

    G_ref = None
    y_true, idx_all = None, None
    rows = []
    for key, label, n_corp, arch, runs in arms:
        ps, ls = [], []
        ext_vals = {k: [] for k in ("ifc_r", "ifc_bal5", "cl_r", "cl_bal5", "lympho_bal2", "bbbc_bal4")}
        for r in runs:
            z = np.load(W / "runs" / r / "eval_preds.npz")
            if G_ref is None:
                G_ref = z["G"]
                y_true, idx_all = build_clean_gates(G_ref)
            else:
                assert np.array_equal(z["G"], G_ref)
            ps.append(z["P"].astype(np.float64))
            ls.append(z["L"].astype(np.float64))
            fin = json.load(open(W / "runs" / r / "result.json"))["final"]
            if "ifc" in fin:
                ext_vals["ifc_r"].append(fin["ifc"]["r_mean"])
                ext_vals["ifc_bal5"].append(fin["ifc"]["lin5_bal_acc"])
            if "cleanet_eval" in fin:
                ext_vals["cl_r"].append(fin["cleanet_eval"]["r_mean"])
                ext_vals["cl_bal5"].append(fin["cleanet_eval"]["lin5_bal_acc"])
            if "lymphomnist_eval" in fin:
                ext_vals["lympho_bal2"].append(fin["lymphomnist_eval"]["bal_acc"])
            if "bbbc045_eval" in fin:
                ext_vals["bbbc_bal4"].append(fin["bbbc045_eval"]["bal_acc"])

        P = np.mean(ps, 0)
        L = np.mean(ls, 0)
        rs8 = []
        for j in S8_IDX:
            k = M[G_ref, j] & np.isfinite(Y[G_ref, j])
            rs8.append(float(np.corrcoef(P[k, j], Y[G_ref[k], j])[0, 1]))
        pred6 = np.argmax(L[idx_all], axis=1)
        cbal = float(balanced_accuracy_score(y_true, pred6))
        m3 = y_true < 3
        cbal3 = float(balanced_accuracy_score(y_true[m3], np.argmax(L[idx_all][m3, :3], axis=1)))
        row = {
            "key": key,
            "arm": label,
            "n_corpora": n_corp,
            "arch": arch,
            "bsccm_b10_min8": float(min(rs8)),
            "bsccm_b10_mean8": float(np.mean(rs8)),
            "bsccm_b10_cbal": cbal,
            "bsccm_b10_cbal3": cbal3,
            "ifc_r9": float(np.mean(ext_vals["ifc_r"])) if ext_vals["ifc_r"] else np.nan,
            "ifc_bal5": float(np.mean(ext_vals["ifc_bal5"])) if ext_vals["ifc_bal5"] else np.nan,
            "cleanet_r7": float(np.mean(ext_vals["cl_r"])) if ext_vals["cl_r"] else np.nan,
            "cleanet_bal5": float(np.mean(ext_vals["cl_bal5"])) if ext_vals["cl_bal5"] else np.nan,
            "lymphomnist_bal2": float(np.mean(ext_vals["lympho_bal2"])) if ext_vals["lympho_bal2"] else np.nan,
            "bbbc045_bal4": float(np.mean(ext_vals["bbbc_bal4"])) if ext_vals["bbbc_bal4"] else np.nan,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = OUT / "BSCCM_n171_matched_stem_ablation.csv"
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))

    # Also write BSCCM_n171_plot.csv for work-log plot-compare (strict Zero-Shot BBBC045_All13 + unmatched reference)
    zs = pd.read_csv(OUT / "BSCCM_n171_zeroshot_ablation.csv")
    bb = zs[(zs["dataset"] == "BBBC045_All13") & (zs["film_mode"] == "ifc_film") & (zs["seen"] == "Zero-Shot")].copy()
    plot_df = pd.DataFrame(
        {
            "arm": bb["arm"].tolist(),
            "bbbc045_zs_bal4": bb["bal_acc"].tolist(),
            "tb_auroc": bb["tb_auroc"].tolist(),
            "rec_Neutro": bb["rec_Neutro"].tolist(),
        }
    )
    plot_csv = OUT / "BSCCM_n171_plot.csv"
    plot_df.to_csv(plot_csv, index=False)
    print("\nWrote", out_csv, "and", plot_csv)


if __name__ == "__main__":
    main()
