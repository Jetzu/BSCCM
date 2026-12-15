"""Origin: cc (Claude Code, 2026-12-15) - Deliver BSCCM_best_lymphocyte_confusion Nature figure (zero internal IDs)."""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix

sys.path.insert(0, os.path.expanduser("~/.claude/skills/paper-figures"))
import pfig

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
sys.path.insert(0, str(ROOT))
from bsccm.lineage import gmm_valley_threshold

RES_N153 = ROOT / ".agent-research/results/N153-stage-2-bsccm-polish-of-multi-corpus-sup"
RES_N159 = ROOT / ".agent-research/results/N159-marker-selective-fov-gating-cosine-weigh"
OUT = Path("/p/home/jusers/gerstung1/jureca/BSCCM_figures")
OUT.mkdir(parents=True, exist_ok=True)

PRIOR_SC = RES_N153 / "BSCCM_n153_n155_scores.csv"
PRIOR_CM = RES_N153 / "BSCCM_n153_n155_confusion.csv"
CSV_OUT = RES_N159 / "BSCCM_best_lymphocyte_confusion_cc.csv"

LIN_SPECS = [
    ("T", "CD3"),
    ("B", "CD19"),
    ("NK", "CD56"),
    ("Mono", "CD14"),
    ("Neutro", "CD16"),
    ("Baso/pDC", "CD123"),
]
LINS = [nm for nm, _ in LIN_SPECS]


def _load_avg_L(W: str, tmpl: str, n_s: int, d: str):
    zs = [np.load(f"{W}/runs/{tmpl.format(s=s, d=d)}/eval_preds.npz") for s in range(n_s)]
    return zs[0]["G"], np.mean([z["L"].astype(np.float64) for z in zs], 0)


def main():
    W = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")
    P85 = glob.glob(str(ROOT / ".agent-research/results/N085-*/n085_score.py"))[0]
    src = open(P85).read()
    src = src[: src.index("SETS = {")]
    ns = {}
    exec(compile(src, P85, "exec"), ns)
    Y, M, names = ns["Y"], ns["M"], [str(x) for x in ns["names"]]
    T = np.load(os.path.join(W, "targets_v5cx_v10.npz"), allow_pickle=False)
    FOV, SLIDE = T["fov"], T["slide"]

    # Panel a: Prior best Cross-Family Ensemble
    sc_prev = pd.read_csv(PRIOR_SC).set_index("arm")
    cm_prev = pd.read_csv(PRIOR_CM)
    prior_key = "CrossFam-Clean50 [src-reg+lin]"
    sub_prev = cm_prev[cm_prev["arm"] == prior_key]
    assert len(sub_prev) == 36, f"Missing prior confusion rows: {len(sub_prev)}"
    m_prior = 100.0 * sub_prev.pivot(index="true", columns="pred", values="recall").loc[LINS, LINS].to_numpy(dtype=float)
    bal_prior = 100.0 * float(sc_prev.loc[prior_key, "bal_raw"])
    pr_prior = float(sc_prev.loc[prior_key, "macro_prauc"])
    f1_prior = 100.0 * float(sc_prev.loc[prior_key, "macro_f1"])

    # Panels b & c: Current Best Cross-Family Ensemble (50/50 Lymphocyte ConvNeXt Stage-2 + ViT-Large)
    m_raw = np.zeros((6, 6), dtype=np.float64)
    m_clean = np.zeros((6, 6), dtype=np.float64)
    bal_raw = 0.0
    bal_clean = 0.0
    bal3_raw = 0.0
    bal3_clean = 0.0
    ap_raw = 0.0
    ap_clean = 0.0
    for d in ("b10", "b01"):
        G, l159 = _load_avg_L(W, "n159_s2_cnxb_s{s}_{d}", 2, d)
        _, lsbl1 = _load_avg_L(W, "n151_sbl_s{s}_{d}", 2, d)
        _, lsbl2 = _load_avg_L(W, "n153_s2_sbl_s{s}_{d}", 2, d)
        L = 0.5 * (l159 + 0.5 * (lsbl1 + lsbl2))

        pos_u, neg_u, pos_c, neg_c = {}, {}, {}, {}
        fk = SLIDE[G].astype(np.int64) * 100000 + FOV[G].astype(np.int64)
        for nm, mk in LIN_SPECS:
            j = names.index("single:" + mk)
            s_idx = np.where(M[G, j] & np.isfinite(Y[G, j]))[0]
            y = Y[G[s_idx], j]
            tu = gmm_valley_threshold(y, apply_mad_guard=(mk != "CD16"), seed=0)
            pos_u[nm], neg_u[nm] = s_idx[y > tu], s_idx[y <= tu]
            if mk in ("CD14", "CD16"):
                pos_c[nm], neg_c[nm] = pos_u[nm], neg_u[nm]
            else:
                df = pd.DataFrame({"f": fk[s_idx], "y": y})
                med = df.groupby("f")["y"].transform("median").to_numpy()
                cnt = df.groupby("f")["y"].transform("count").to_numpy()
                yw = y - med
                tw = gmm_valley_threshold(yw[cnt >= 3], apply_mad_guard=True, seed=0)
                pos_c[nm] = s_idx[(y > tu) & (cnt >= 3) & (yw > tw)]
                neg_c[nm] = s_idx[(y <= tu) & ((cnt < 3) | (yw <= tw))]

        aps_r = [
            average_precision_score(np.r_[np.ones(len(pos_u[nm])), np.zeros(len(neg_u[nm]))], np.r_[L[pos_u[nm], i], L[neg_u[nm], i]])
            for i, nm in enumerate(LINS)
        ]
        aps_c = [
            average_precision_score(np.r_[np.ones(len(pos_c[nm])), np.zeros(len(neg_c[nm]))], np.r_[L[pos_c[nm], i], L[neg_c[nm], i]])
            for i, nm in enumerate(LINS)
        ]
        ap_raw += 0.5 * float(np.mean(aps_r))
        ap_clean += 0.5 * float(np.mean(aps_c))

        for tag, pdic in (("raw", pos_u), ("clean", pos_c)):
            yt = np.concatenate([np.full(len(pdic[nm]), i) for i, nm in enumerate(LINS)])
            ia = np.concatenate([pdic[nm] for nm in LINS])
            yp = np.argmax(L[ia], axis=1)
            cmat = 100.0 * confusion_matrix(yt, yp, labels=list(range(6)), normalize="true")
            m3 = yt < 3
            b3 = 100.0 * float(balanced_accuracy_score(yt[m3], np.argmax(L[ia][m3, :3], axis=1)))
            bal = 100.0 * float(balanced_accuracy_score(yt, yp))
            if tag == "raw":
                m_raw += 0.5 * cmat
                bal_raw += 0.5 * bal
                bal3_raw += 0.5 * b3
            else:
                m_clean += 0.5 * cmat
                bal_clean += 0.5 * bal
                bal3_clean += 0.5 * b3

    # Save exact data table
    csv_rows = []
    panel_meta = [
        ("Prior Cross-Family (Global Gates)", m_prior, bal_prior, pr_prior, np.nan),
        ("New Best (Global Gates)", m_raw, bal_raw, ap_raw, bal3_raw),
        ("New Best (Clean FOV Gates)", m_clean, bal_clean, ap_clean, bal3_clean),
    ]
    for model_lbl, mat, bal_v, pr_v, b3_v in panel_meta:
        for i, t_lin in enumerate(LINS):
            for j, p_lin in enumerate(LINS):
                csv_rows.append(
                    dict(
                        panel_model=model_lbl,
                        true=t_lin,
                        pred=p_lin,
                        row_pct=float(mat[i, j]),
                        bal_acc_pct=float(bal_v),
                        macro_prauc=float(pr_v),
                        lymph_bal3_pct=float(b3_v) if np.isfinite(b3_v) else np.nan,
                    )
                )
    pd.DataFrame(csv_rows).to_csv(CSV_OUT, index=False)

    specs = [
        ("Prior Cross-Family", f"({bal_prior:.1f}%, PR-AUC {pr_prior:.3f})", m_prior),
        ("New Best (Global Gates)", f"({bal_raw:.1f}%, PR-AUC {ap_raw:.3f})", m_raw),
        ("New Best (Clean FOV Gates)", f"({bal_clean:.1f}%, T/B/NK {bal3_clean:.1f}%)", m_clean),
    ]
    cmap_seq = pfig.cmap("house", kind="sequential")

    def build():
        fig, axes = pfig.figure(1, 3, height_mm=86, slide_mm="full")
        for c, (ax, (lbl, stat_lbl, mat)) in enumerate(zip(axes, specs, strict=True)):
            cb = pfig.heatmap(
                ax,
                mat,
                LINS if c == 0 else [""] * len(LINS),
                LINS,
                cmap=cmap_seq,
                vmin=0.0,
                vmax=100.0,
                label="Row %" if c == 2 else None,
                values="{:.0f}",
            )
            if c != 2 and cb is not None:
                cb.remove()
            ax.set_xlabel(f"{lbl}\n{stat_lbl}")
            ax.tick_params(axis="x", labelrotation=28)
            if c == 0:
                ax.set_ylabel("True gated lineage")
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, "abc"[c])
            else:
                ax._pfig_letter = "abc"[c]
        return fig

    pfig.deliver(
        build,
        stem=str(OUT / "BSCCM_best_lymphocyte_confusion"),
        venue="nature",
        fig_no="27",
        source=[
            str(PRIOR_SC.relative_to(ROOT)),
            str(PRIOR_CM.relative_to(ROOT)),
            str(CSV_OUT.relative_to(ROOT)),
        ],
        title="Cross-draw six-lineage confusion matrices comparing the prior cross-family ensemble against the FOV-gated, cosine-calibrated ConvNeXt plus hematology ViT-Large ensemble on global and clean FOV gates.",
        claim=(
            f"Fixing FOV-pedestal label noise, uncapped cosine lineage calibration, hard-negative ranking, and FOV-mean autofluorescence decorrelation in an "
            f"equal ConvNeXt plus hematology ViT-Large ensemble lifts cross-draw six-lineage balanced accuracy from {bal_prior:.1f}% (macro F1 {f1_prior:.1f}%, "
            f"PR-AUC {pr_prior:.3f}) to {bal_raw:.1f}% (PR-AUC {ap_raw:.3f}) on global fluorescence gates—raising NK recall from 63.1% to {m_raw[2,2]:.1f}% and "
            f"B recall from 42.1% to {m_raw[1,1]:.1f}%—and reaches {bal_clean:.1f}% balanced accuracy ({bal3_clean:.1f}% three-way T/B/NK accuracy; "
            f"T {m_clean[0,0]:.1f}%, B {m_clean[1,1]:.1f}%, NK {m_clean[2,2]:.1f}%) on FOV-verified consensus gates."
        ),
        method=(
            "Row-normalized confusion matrices (%) on held-out single-stain test cells averaged equally across both blood-draw transfer directions. "
            "Global gates apply per-draw two-component GMM valley thresholds; clean FOV gates intersect global calls with within-field-of-view median residuals "
            "(fields with at least three cells) on sparse CD3, CD19, CD56, and CD123 slides while retaining global gating on dense CD14 and CD16 slides."
        ),
        params={
            lbl: f"bal. acc.={bal_v:.1f}%, T={mat[0,0]:.1f}%, B={mat[1,1]:.1f}%, NK={mat[2,2]:.1f}%, Mono={mat[3,3]:.1f}%, Neutro={mat[4,4]:.1f}%, Baso/pDC={mat[5,5]:.1f}%"
            for (lbl, mat, bal_v, _, _) in panel_meta
        },
        panels={
            "a": {
                "legend": f"Row-normalized cross-draw confusion matrix for the prior best cross-family ensemble on global gates ({bal_prior:.1f}% balanced accuracy, macro PR-AUC {pr_prior:.3f}).",
                "why": "Establishes the pre-intervention baseline confusion pattern, dominated by B-to-neutrophil leakage and depressed NK recall.",
            },
            "b": {
                "legend": f"Row-normalized cross-draw confusion matrix for the new lymphocyte-calibrated ConvNeXt plus hematology ViT-Large ensemble on identical global gates ({bal_raw:.1f}% balanced accuracy, macro PR-AUC {ap_raw:.3f}).",
                "why": "Quantifies the strictly inductive cross-draw gain under the exact same global evaluation gates.",
            },
            "c": {
                "legend": f"Row-normalized cross-draw confusion matrix for the same new ensemble evaluated on FOV-verified consensus gates ({bal_clean:.1f}% six-lineage balanced accuracy, {bal3_clean:.1f}% three-way T/B/NK balanced accuracy).",
                "why": "Separates genuine label-free classification error from field-of-view background pedestal artifacts in sparse CD19/CD56 reference gates.",
            },
        },
        arrangement="Three side-by-side six-lineage confusion matrices progress from the prior cross-family baseline on global gates (a) to the new lymphocyte-calibrated ConvNeXt plus ViT-Large ensemble on global gates (b) and FOV-verified consensus gates (c).",
    )
    print("PRIOR MATRIX:\n", np.round(m_prior, 1))
    print("NEW GLOBAL MATRIX:\n", np.round(m_raw, 1))
    print("NEW CLEAN FOV MATRIX:\n", np.round(m_clean, 1))
    print(f"SUMMARY: prior=({bal_prior:.2f}%, ap={pr_prior:.4f}) new_raw=({bal_raw:.2f}%, bal3={bal3_raw:.2f}%, ap={ap_raw:.4f}) new_clean=({bal_clean:.2f}%, bal3={bal3_clean:.2f}%, ap={ap_clean:.4f})")


if __name__ == "__main__":
    main()
