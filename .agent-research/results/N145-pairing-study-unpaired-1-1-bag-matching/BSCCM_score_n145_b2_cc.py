"""Origin: cc (Claude Code, 2026-12-13) - Score N145 Scenario B2 (S-BIAD452 LODO cross-aliquot unpaired matching).
Purpose: Aggregate all 21 result.json and eval_preds.npz outputs across 3 held-out donors (d0, d1, d2) x 7 arms
(paired, unpaired K=1,4,16,64, K=16+1% anchor, K=16+5% anchor) into BSCCM_n145_b2_{summary,per_donor,cm5}.csv.
"""
import json
import os
import numpy as np
import pandas as pd

W = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")
HERE = os.path.dirname(os.path.abspath(__file__))

ARMS = [
    ("paired", "Paired LODO"),
    ("k1", "K=1 aliquot (unpaired)"),
    ("k4", "K=4 aliquots (unpaired)"),
    ("k16", "K=16 aliquots (unpaired)"),
    ("k64", "K=64 aliquots (unpaired)"),
    ("k16_a1", "K=16 + 1% anchor"),
    ("k16_a5", "K=16 + 5% anchor"),
]
LIN5_NAMES = ["T", "B", "NK", "Mono", "Neutro"]


def main():
    per_donor, cm_rows = [], []
    for arm, label in ARMS:
        cm_sum = np.zeros((5, 5), dtype=np.int64)
        for d in (0, 1, 2):
            rp = os.path.join(W, f"runs/n145_b2_{arm}_d{d}/result.json")
            assert os.path.exists(rp), f"Missing {rp}"
            meta = json.load(open(rp))
            m = meta["metrics"]
            cm = np.asarray(m["cm5"], dtype=np.int64)
            cm_sum += cm
            row = {
                "arm": arm,
                "label": label,
                "donor": f"sample{d}",
                "macro_r": float(m["macro_r"]),
                "mean_rec5": float(m["mean_rec5"]),
                "bal_acc5": float(m["bal_acc5"]),
                "macro_prauc5": float(m["macro_prauc5"]),
            }
            for mk, rv in m["per_marker_r"].items():
                row[f"r_{mk}"] = float(rv)
            for li, lnm in enumerate(LIN5_NAMES):
                row[f"rec_{lnm}"] = float(m["rec5"][li])
            per_donor.append(row)

        rsums = cm_sum.sum(1).clip(min=1)
        for i, ti in enumerate(LIN5_NAMES):
            for j, pj in enumerate(LIN5_NAMES):
                cm_rows.append({
                    "arm": arm,
                    "label": label,
                    "true": ti,
                    "pred": pj,
                    "count": int(cm_sum[i, j]),
                    "n_row": int(cm_sum[i].sum()),
                    "row_pct": 100.0 * float(cm_sum[i, j]) / float(rsums[i]),
                })

    df_d = pd.DataFrame(per_donor)
    num_cols = [c for c in df_d.columns if c not in ("arm", "label", "donor")]
    df_s = df_d.groupby(["arm", "label"], sort=False)[num_cols].mean().reset_index()

    df_d.to_csv(os.path.join(HERE, "BSCCM_n145_b2_per_donor.csv"), index=False)
    df_s.to_csv(os.path.join(HERE, "BSCCM_n145_b2_summary.csv"), index=False)
    pd.DataFrame(cm_rows).to_csv(os.path.join(HERE, "BSCCM_n145_b2_cm5.csv"), index=False)

    show = df_s.set_index("arm")[["macro_r", "mean_rec5", "bal_acc5", "macro_prauc5", "r_CD19", "r_CD3", "r_CD14", "r_CD15", "r_CD56"]]
    print(show.round(4).to_string())


if __name__ == "__main__":
    main()
