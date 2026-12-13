"""Origin: cc (Claude Code, 2026-12-11) - N143 Part 2 S-BIAD452 LODO scorer.
Purpose: Score N143 S-BIAD452 LODO comparison between bare ResNet50 and regularized ConvNeXt-B
(--drop-path 0.3 --ema 0.995) on cross-donor marker Pearson r (`r_other_donor`) and
source-frozen 5-lineage balanced accuracy (`lin5_bal_acc`) & macro PR-AUC (`lin5_macro_prauc`).
Writes BSCCM_n143_lodo_{summary,per_marker}.csv.
"""
import json, os
import numpy as np
import pandas as pd

W = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")
HERE = os.path.dirname(os.path.abspath(__file__))

RUNS = [
    ("resnet50", "sample1_early", "n143_lodo_r50_s1e", ["sample0", "sample2_early", "sample2_late"], "sample1_late"),
    ("resnet50", "sample2_early", "n143_lodo_r50_s2e", ["sample0", "sample1_early", "sample1_late"], "sample2_late"),
    ("cnxb_reg", "sample1_early", "n143_lodo_cnxb_reg_s1e", ["sample0", "sample2_early", "sample2_late"], "sample1_late"),
    ("cnxb_reg", "sample2_early", "n143_lodo_cnxb_reg_s2e", ["sample0", "sample1_early", "sample1_late"], "sample2_late"),
]

sum_rows, pm_rows = [], []
for arch, train_samp, run, other_samps, same_other_sess in RUNS:
    p = f"{W}/runs/{run}/result.json"
    assert os.path.exists(p), f"missing {p}"
    fin = json.load(open(p))["final"]
    in_sess = fin[f"heldout:{train_samp}"]
    same_d = fin[f"test:{same_other_sess}"]
    other_d = [fin[f"test:{s}"] for s in other_samps]
    r_in = float(in_sess["macro_r"])
    r_sess = float(same_d["macro_r"])
    r_donor = float(np.mean([x["macro_r"] for x in other_d]))
    bal_in = in_sess.get("lin5_bal_acc")
    bal_sess = same_d.get("lin5_bal_acc")
    bal_donor = float(np.mean([x["lin5_bal_acc"] for x in other_d if x.get("lin5_bal_acc") is not None]))
    ap_donor = float(np.mean([x["lin5_macro_prauc"] for x in other_d if x.get("lin5_macro_prauc") is not None]))
    sum_rows.append(dict(
        arch=arch, train=train_samp, run=run,
        r_in_session=r_in, r_other_session=r_sess, r_other_donor=r_donor,
        lin5_bal_in=bal_in, lin5_bal_sess=bal_sess, lin5_bal_other_donor=bal_donor,
        lin5_prauc_other_donor=ap_donor,
    ))
    for mk in in_sess["per_marker_r"]:
        pm_rows.append(dict(
            arch=arch, train=train_samp, marker=mk,
            r_in_session=in_sess["per_marker_r"][mk],
            r_other_session=same_d["per_marker_r"][mk],
            r_other_donor=float(np.mean([x["per_marker_r"][mk] for x in other_d if x["per_marker_r"].get(mk) is not None])),
        ))

df_s = pd.DataFrame(sum_rows)
df_p = pd.DataFrame(pm_rows)
df_s.to_csv(HERE + "/BSCCM_n143_lodo_summary.csv", index=False)
df_p.to_csv(HERE + "/BSCCM_n143_lodo_per_marker.csv", index=False)
print("=== N143 S-BIAD452 LODO SUMMARY ===")
print(df_s.round(4).to_string(index=False))
print("\n=== ARCH MEAN ACROSS BOTH DONORS ===")
print(df_s.groupby("arch")[["r_in_session", "r_other_session", "r_other_donor", "lin5_bal_in", "lin5_bal_other_donor", "lin5_prauc_other_donor"]].mean().round(4).to_string())
