"""Render held-out marker correlations, label ceilings and the N136 ensemble comparison."""

import numpy as np
import pandas as pd

from common import (
    MARKERS, ROOT, ensemble_scores, goal_targets, grouped_bars, legend, output_dir,
    pfig, result, shades, source, table,
)

MODEL = "E14-wcls0"
SUMMARY = ("min8", "mean8")


def compile_tables():
    n125 = result("N125", "e14_per_marker_r.csv")
    n126 = result("N126", "BSCCM_per_marker_ceiling_cc.csv")
    n130 = result("N130", "n130_per_marker.csv")
    n136, scores = ensemble_scores()
    keys = [f"single:{m}" for m in MARKERS]
    e14 = pd.read_csv(n125).set_index("target").loc[keys]
    ceilings = pd.read_csv(n126).set_index("target").loc[keys]
    means = pd.read_csv(n130).set_index("set").loc[MODEL, keys].astype(float)
    means = means.to_numpy()
    n136_pm = result("N136", "BSCCM_n136_per_marker.csv")
    measured = pd.read_csv(n136_pm).query("arm == @MODEL").set_index("marker").loc[list(MARKERS)]
    b10 = measured["b10"].to_numpy(dtype=float)
    b01 = measured["b01"].to_numpy(dtype=float)
    # cross-checks: N125 b10, N130 mean, and the old 2 x mean - b10 reconstruction
    np.testing.assert_allclose(b10, e14["b10"].to_numpy(dtype=float), rtol=0, atol=1e-9)
    np.testing.assert_allclose((b10 + b01) / 2, means, rtol=0, atol=1e-9)
    np.testing.assert_allclose(means, scores.loc[MODEL, list(MARKERS)].astype(float), rtol=0, atol=1e-14)
    for marker, col in [("CD19", "CD19"), ("CD123", "CD123"), ("HLA-DR", "HLADR")]:
        j = MARKERS.index(marker)
        np.testing.assert_allclose(
            [b10[j], b01[j]], scores.loc[MODEL, [f"{col}_b10", f"{col}_b01"]].astype(float),
            rtol=0, atol=1e-14,
        )
    markers = pd.DataFrame({
        "marker": MARKERS, "b10": b10, "b01": b01, "mean": means, "ceiling": ceilings.rmax_mean_primary.to_numpy(),
        "ceiling_nodetrend": ceilings.rmax_mean_nodetrend.to_numpy(),
        "source": [
            f"{source(n136_pm, f'arm={MODEL}, marker={m}, b10 and b01')} + {source(n130, f'set={MODEL}, {k}')} "
            f"+ {source(n126, f'target={k}, rmax_mean_primary and rmax_mean_nodetrend')}"
            for m, k in zip(MARKERS, keys)
        ],
    })
    a_file = table("per_marker", markers)

    cols = list(MARKERS + SUMMARY)
    data = scores.loc[~scores.index.str.fullmatch(r"(?:ctrl|n136)_s\d+"), cols]
    np.testing.assert_allclose(data.loc[:, list(MARKERS)].min(axis=1), data["min8"], rtol=0, atol=1e-14)
    np.testing.assert_allclose(data.loc[:, list(MARKERS)].mean(axis=1), data["mean8"], rtol=0, atol=1e-14)
    long = data.reset_index().melt(id_vars="arm", var_name="metric", value_name="pearson_r")
    long["source"] = [source(n136, f"arm={arm}, {metric}") for arm, metric in zip(long.arm, long.metric)]
    b_file = table("per_marker_ensembles", long)
    return markers, data, [a_file, b_file], [n125, n126, n130, n136]


def main():
    out = output_dir(__doc__)
    markers, ensembles, compiled, upstream = compile_tables()
    target, _ = goal_targets()
    fills = shades([MODEL, "Label ceiling"], primary=MODEL, baseline=["Label ceiling"])
    cd19_nodetrend = markers.loc[markers.marker.eq("CD19"), "ceiling_nodetrend"].item()

    def build():
        fig, (a, b) = pfig.figure(2, 1, height_mm=136, slide_mm="full", height_ratios=(0.95, 1.05))
        grouped_bars(
            a, MARKERS, markers["mean"], markers["ceiling"], fills, (MODEL, "Label ceiling"),
            "The two draw directions are not replicates.",
        )
        centers = np.array([bar.get_x() + bar.get_width() / 2 for bar in a.patches[::2]])
        for direction, offset, side in (("b10", -0.08, "left"), ("b01", 0.08, "right")):
            a.scatter(centers + offset, markers[direction], s=21 * pfig.K**2,
                      facecolors="none", edgecolors="black", linewidths=0.65 * pfig.K,
                      zorder=5, label=f"{direction} ({side})")
        pfig.threshold(a, y=target)
        a.set(ylabel="Pearson r", ylim=(0, 1.18), yticks=np.arange(0, 1.01, 0.2))
        legend(a, loc="upper center", ncols=4)
        row_labels = [name.replace("ctrl_ens3", "Control ens3").replace("n136_ens3", "N136 ens3")
                      .replace("n134", "N134").replace("n136", "N136") for name in ensembles.index]
        pfig.heatmap(b, ensembles.to_numpy(), row_labels, list(MARKERS) + ["Min", "Mean"],
                     vmin=0.3, vmax=1, label="Pearson r", values="{:.4f}")
        b.tick_params(axis="x", labelrotation=0)
        for label in b.get_xticklabels():
            label.set_ha("center")
        return fig

    pfig.deliver(
        build, stem=str(out / "BSCCM_per_marker"), venue="nature", fig_no="2",
        source=[str(p.relative_to(ROOT)) for p in compiled + upstream],
        title="CD19 has the lowest held-out correlation in every ensemble shown.",
        claim="CD19 limits all eight ensemble comparisons, and the estimated v10 label ceilings for CD19 and CD56 lie below 0.80.",
        method=(
            "N136 BSCCM_n136_per_marker.csv provides the measured E14-wcls0 b10 and b01 correlation "
            "for each marker. Their means equal N130 n130_per_marker.csv and the b10 values equal N125 "
            "e14_per_marker_r.csv to within 1e-9. N126 "
            "BSCCM_per_marker_ceiling_cc.csv gives rmax_mean_primary from variance of unstained-slide "
            "measurements through the v10 extraction. K041 documents background-model error separately, "
            "and K054 records the partial additive-noise bounds. N136 supplies all eight ensemble rows."
        ),
        params={
            "label version": "v10",
            "metric": "Per-marker Pearson r over labelled test cells, arithmetically averaged across draw directions",
            "target Pearson r": target,
            "ceiling column": "rmax_mean_primary",
            "matrix range and rounding": "0.30–1.00, four decimal places",
            "extended legacy reference": f"Common-11 Pearson r = {ensemble_scores()[1].loc[MODEL, 'GOAL']:.5f} for E14-wcls0",
        },
        panels={
            "a": {
                "legend": (
                    f"Pearson correlation across eight single markers. Blue bars show the mean over "
                    f"2 held-out directions, and grey bars show estimated label-reliability upper bounds. "
                    f"The ceilings account only for additive null-label noise and exclude background-model error, "
                    f"with lower conservative estimates such as {cd19_nodetrend:.3f} for CD19 without detrending. "
                    f"Left rings show b10 (test draw 0). Right rings show b01 (test draw 1). "
                    f"The dashed line marks the {target:.2f} target. The two directions are fixed holdouts, "
                    f"with no standard deviations or hypothesis tests."
                ),
                "why": "Bars with one ring per direction show draw variation and its distance from the estimated ceiling.",
            },
            "b": {
                "legend": (
                    "Mean correlations by ensemble and marker in N136. Min and Mean summarize the eight marker values "
                    "in each row. Plain-5 is the five-member plain-model ensemble. Control ens3 and N136 ens3 combine "
                    "three control and three experimental seeds, respectively. N134 denotes the within-field-loss models "
                    "and N136 denotes optical invariance and tail-stratified sampling. Individual seeds are omitted."
                ),
                "why": "A labelled matrix shows marker-specific changes and aggregate scores in their original units.",
            },
        },
        arrangement="The first panel places the reference on the measurement scale. The matrix compares it with seven other ensembles.",
        repeat_ok="The E14-wcls0 mean for each marker anchors the N136 matrix to the direction and ceiling comparison in panel a.",
    )


if __name__ == "__main__":
    main()
