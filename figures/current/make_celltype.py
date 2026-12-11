"""Render held-out-field gate classification and held-out-draw lineage separability."""

from itertools import combinations
import json

import numpy as np
import pandas as pd

from common import DRAWS, ROOT, TARGETS, WORK, output_dir, pfig, result, shades, source, table

# Select the full-budget N106 v10 reference recipe and both of its seeds.
REFERENCE_RUNS = ("n106_ref_fov_s0", "n106_ref_fov_s1")
GATE_NAMES = {
    "CD3_hi_CD_16_lo": "CD3 high · CD16 low",
    "CD16_hi_CD45_mid": "CD16 high · CD45 mid",
    "CD16_hi_CD45_lomid": "CD16 high · CD45 low–mid",
    "CD16_hi_CD45_lo": "CD16 high · CD45 low",
    "CD16_lo_CD45_lo": "CD16 low · CD45 low",
    "CD16_none_CD45_mid_and_hi": "CD16 absent · CD45 mid/high",
    "CD45_mid_CD_16_mid": "CD45 mid · CD16 mid",
    "CD45_hi_CD_16_lo": "CD45 high · CD16 low",
    "CD45_hi_CD_16_mid": "CD45 high · CD16 mid",
    "CD45_hi_CD_16_hi": "CD45 high · CD16 high",
}
LINEAGES = {
    "T": ("T (CD3)", "T"),
    "B": ("B (CD19)", "B"),
    "NK": ("NK (CD56)", "NK"),
    "monocyte": ("Mono (CD14)", "Mono"),
    "neutrophil": ("Neutro (CD16)", "Neutro"),
    "basophil/pDC": ("Baso/pDC (CD123)", "Baso/pDC"),
}
E8_ARMS = ("E8 regression", "E8 heads")
TOL = 1e-12


def compile_withindraw():
    fields = ("cls3", "cls10", "cls3_names", "gates", "batch", "slide", "slide_names",
              "fov", "split", "mask", "hist_row")
    with np.load(TARGETS) as archive:
        t = {field: archive[field] for field in fields}
    classes = [str(x).capitalize() for x in t["cls3_names"]]
    gates = [str(x) for x in t["gates"]]
    assert set(gates) == set(GATE_NAMES) and len(classes) == 3
    coverage = []
    for draw in DRAWS.values():
        for label in ("cls3", "cls10"):
            ids = (t[label] >= 0) & (t["batch"] == draw)
            slides = t["slide_names"][np.unique(t["slide"][ids])].tolist()
            assert slides == (["antibodies_all/batch_0/slide_replicate_0"] if draw == 0 else [])
            coverage.append(dict(draw=draw, label=label, n=int(ids.sum()), slides="; ".join(slides),
                                 source=source(TARGETS, f"{label} >= 0; batch={draw}; slide and slide_names")))
    coverage = pd.DataFrame(coverage)

    # Recreate train_lf eligibility before checking that train and test image fields are disjoint.
    eligible = (t["mask"].any(axis=1) | (t["cls3"] >= 0)) & (t["hist_row"] < 0)
    train = (t["split"] == 0) & eligible
    test = (t["split"] == 2) & eligible
    expected = np.flatnonzero(test)
    field = np.rec.fromarrays([t["slide"], t["fov"]])
    assert not np.intersect1d(field[train], field[test]).size and set(t["batch"][train]) == {0, 1}

    conf_rows, recall_rows, run_rows = [], [], []
    reference_args = None
    for seed, name in enumerate(REFERENCE_RUNS):
        meta = WORK / "runs" / name / "result.json"
        pred = meta.with_name("eval_preds.npz")
        run = json.loads(meta.read_text())
        args, metrics = run["args"], run["final"]
        assert args["protocol"] == "fov" and args["targets"] == TARGETS.name
        assert args["include_gs"] == args["max_train"] == 0 and args["seed"] == seed
        assert run["n_train"] == train.sum() and run["n_eval"] == test.sum()
        recipe = {k: v for k, v in args.items() if k not in ("seed", "out")}
        if reference_args is None:
            reference_args = recipe
        assert reference_args == recipe

        with np.load(pred) as archive:
            rows, pred3 = archive["G"], archive["C3"]
        np.testing.assert_array_equal(rows, expected)
        true3 = t["cls3"][rows]
        gated3 = true3 >= 0
        assert set(t["batch"][rows[gated3]]) == {0}
        assert np.isin(pred3[gated3], np.arange(len(classes))).all()
        counts = np.zeros((len(classes), len(classes)), dtype=int)
        np.add.at(counts, (true3[gated3], pred3[gated3]), 1)
        n3 = counts.sum(axis=1)
        np.testing.assert_allclose(counts.trace() / n3.sum(), metrics["cls3_acc"], rtol=0, atol=TOL)
        counts_source = f"{source(pred, 'G and C3')} + {source(TARGETS, 'cls3, batch, slide and split')}"
        for i, truth in enumerate(classes):
            for j, prediction in enumerate(classes):
                conf_rows.append(dict(run=name, seed=seed, truth=truth, prediction=prediction,
                                      n=int(counts[i, j]), n_truth=int(n3[i]),
                                      row_percent=100 * counts[i, j] / n3[i], source=counts_source))

        true10 = t["cls10"][rows]
        gated10 = true10 >= 0
        assert set(t["batch"][rows[gated10]]) == {0}
        n10 = np.bincount(true10[gated10], minlength=len(gates))
        recalls = metrics["fine/cls10_recall"]
        assert set(recalls) == {str(j) for j in np.flatnonzero(n10 > 5)} == set(map(str, range(len(gates))))
        np.testing.assert_allclose(np.mean(list(recalls.values())), metrics["fine/cls10_balanced_acc"], rtol=0, atol=TOL)
        for j, gate in enumerate(gates):
            recall_rows.append(dict(
                run=name, seed=seed, gate_id=j, gate=gate, label=GATE_NAMES[gate], n=int(n10[j]),
                recall=recalls[str(j)],
                source=f"{source(meta, f'final.fine/cls10_recall.{j}')} + "
                       f"{source(pred, 'G')} + {source(TARGETS, f'cls10 == {j}')}",
            ))
        run_rows.append(dict(
            run=name, seed=seed, n_train=int(train.sum()), n_eval=len(rows), n_cls3=int(n3.sum()),
            cls3_accuracy=metrics["cls3_acc"], n_cls10=int(n10.sum()),
            cls10_balanced_accuracy=metrics["fine/cls10_balanced_acc"],
            source=source(meta, "args, n_train, n_eval, final.cls3_acc and final.fine/cls10_balanced_acc"),
        ))

    conf, recall, runs = map(pd.DataFrame, (conf_rows, recall_rows, run_rows))
    compiled = [table(f"celltype_{key}", frame) for key, frame in (
        ("gate_coverage", coverage), ("confusion", conf), ("recall", recall), ("fov_runs", runs)
    )]
    return classes, gates, coverage, conf, recall, runs, compiled


def compile_newdraw():
    sep = result("N097", "sep_bsccm.csv")
    published = result("N097", "auroc_matrix_bsccm.csv")
    ensemble = result("N098", "n098_ensemble_pairs.csv")
    tb_plot_file = result("N098", "plot_tb_auroc.csv")
    separated = pd.read_csv(sep).set_index(["direction", "A", "B"])
    archived_matrix = pd.read_csv(published, index_col=0)
    archived_matrix = archived_matrix[archived_matrix["matrix"] == "mean"].drop(columns="matrix")
    pairs = list(combinations(LINEAGES, 2))
    names = [name for name, _ in LINEAGES.values()]
    rounded = archived_matrix.loc[names, names].replace("-", np.nan).astype(float).to_numpy()

    frame = pd.read_csv(ensemble)
    assert set(frame.arm) == set(E8_ARMS) and set(frame.direction) == set(DRAWS)
    keys = ["direction", "A", "B"]
    for arm in E8_ARMS:
        subset = frame.loc[frame.arm.eq(arm)]
        assert set(map(tuple, subset[keys].to_numpy())) == {(d, a, b) for d in DRAWS for a, b in pairs}
        assert not subset.duplicated(keys).any()
    regression = frame.loc[frame.arm.eq(E8_ARMS[0])].set_index(keys)
    cols = ["n_A", "n_B", "auroc", "slide_control"]
    np.testing.assert_allclose(regression[cols], separated.loc[regression.index, cols], rtol=0, atol=TOL)
    tb = frame.loc[frame.A.eq("T") & frame.B.eq("B")].set_index(["arm", "direction"]).auroc
    tb_check = pd.read_csv(tb_plot_file).rename(columns={"seed": "direction"}).set_index(["arm", "direction"]).value
    np.testing.assert_allclose(tb, tb_check.loc[tb.index], rtol=0, atol=TOL)

    matrix_rows = []
    values = np.full((len(LINEAGES), len(LINEAGES)), np.nan)
    for i, (a, (name_a, _)) in enumerate(LINEAGES.items()):
        for j, (b, (name_b, _)) in enumerate(LINEAGES.items()):
            if a == b:
                continue
            b10, b01 = [separated.loc[(d, a, b), "auroc"] for d in DRAWS]
            mean = (b10 + b01) / 2
            values[i, j] = mean
            matrix_rows.append(dict(lineage_a=name_a, lineage_b=name_b, b10=b10, b01=b01, mean_auroc=mean,
                                    source=source(sep, f"A={a}, B={b}, both directions, auroc") + " + "
                                           + source(published, f"matrix=mean, {name_a} × {name_b}")))
    np.testing.assert_allclose(np.round(values, 2), rounded, rtol=0, atol=TOL)
    np.testing.assert_allclose(values, values.T, rtol=0, atol=TOL)

    means = frame.groupby(["A", "B", "arm"], sort=False)[["auroc", "slide_control"]].mean().reset_index()
    index = means.set_index(["A", "B", "arm"])
    comparison = np.array([
        [index.loc[(a, b, arm), col] for col in ("auroc", "slide_control") for arm in E8_ARMS]
        for a, b in pairs
    ])
    pair_labels = [f"{LINEAGES[a][1]} vs {LINEAGES[b][1]}" for a, b in pairs]
    means["source"] = [source(ensemble, f"A={a}, B={b}, arm={arm}, both directions, auroc and slide_control")
                       for a, b, arm in zip(means.A, means.B, means.arm)]
    frame["source"] = [source(ensemble, f"direction={d}, A={a}, B={b}, arm={arm}, auroc, slide_control, n_A and n_B")
                       for d, a, b, arm in zip(frame.direction, frame.A, frame.B, frame.arm)]
    compiled = [table("celltype_lineage_matrix", pd.DataFrame(matrix_rows)),
                table("celltype_lineage_pairs", frame), table("celltype_lineage_pair_means", means)]
    return pair_labels, comparison, frame, compiled


def render(out, within, newdraw):
    classes, gates, coverage, conf, recall, runs, within_files = within
    pairs, comparison, directions, newdraw_files = newdraw
    tb = directions.loc[directions.A.eq("T") & directions.B.eq("B")].set_index(["direction", "arm"])
    b10_reg, b01_reg = [tb.loc[(d, E8_ARMS[0]), "auroc"] for d in DRAWS]
    ctrl_lo, ctrl_hi = float(directions.slide_control.min()), float(directions.slide_control.max())
    b10_head, b01_head = [tb.loc[(d, E8_ARMS[1]), "auroc"] for d in DRAWS]
    reference = conf.loc[conf.seed.eq(0)]
    confusion = reference.pivot(index="truth", columns="prediction", values="row_percent").loc[classes, classes]
    counts = reference.pivot(index="truth", columns="prediction", values="n").loc[classes, classes]
    recalls = recall.pivot(index="gate", columns="seed", values="recall").loc[gates]
    gate_counts = recall.loc[recall.seed.eq(0)].set_index("gate").loc[gates, "n"]
    n3, n10 = coverage.loc[coverage.draw.eq(0), "n"]
    accuracy = runs.loc[runs.seed.eq(0), "cls3_accuracy"].item()
    class_sizes = counts.sum(axis=1)
    majority = class_sizes.idxmax().lower()
    majority_n = int(class_sizes.max())
    coarse_n = int(class_sizes.sum())
    mean10 = runs.cls10_balanced_accuracy.mean()
    fill, = shades(["N106 reference"], primary="N106 reference")

    def build():
        fig, placeholder = pfig.figure(height_mm=153, slide_mm="full")
        placeholder.remove()
        grid = fig.add_gridspec(2, 2, width_ratios=(1.1, 1), height_ratios=(1, 1.15))
        a = fig.add_subplot(grid[0, 0])
        b = fig.add_subplot(grid[1, 0])
        c = fig.add_subplot(grid[:, 1])
        pfig.heatmap(a, confusion, classes, classes, vmin=0, vmax=100, label="Row %", values="{:.1f}")
        a.set(xlabel="Predicted class", ylabel="Author gate class", aspect="equal", anchor="N")
        for tick in a.get_xticklabels():
            if pfig.PAGE == "slide":
                tick.set(rotation=25, ha="right", rotation_mode="anchor")
            else:
                tick.set(rotation=0, ha="center")
        x = np.arange(len(gates))
        b.barh(x, recalls.mean(axis=1), height=0.56, color=fill, edgecolor=pfig.stroke(fill),
               linewidth=0.5 * pfig.K)
        for seed, offset in ((0, -0.13), (1, 0.13)):
            b.scatter(recalls[seed], x + offset, s=12 * pfig.K**2, facecolors="none", edgecolors="black",
                      linewidths=0.6 * pfig.K, zorder=4)
        pfig.threshold(b, x=1 / len(gates))
        b.set(xlabel="Recall", xlim=(-0.025, 1), yticks=x, ylim=(len(gates) - 0.45, -0.55),
              xticks=np.linspace(0, 1, 6))
        b.set_yticklabels([GATE_NAMES[gate] for gate in gates])
        pfig.heatmap(c, comparison, pairs, ["Regression", "Heads", "Reg. slide", "Head slide"],
                     vmin=0.35, vmax=1, label="AUROC", values="{:.2f}")
        for tick in c.get_xticklabels():
            tick.set(rotation=0, ha="center")
        for letter, ax in zip("abc", (a, b, c), strict=True):
            if pfig.PAGE == "letter":
                pfig.panel_label(ax, letter)
            else:
                ax._pfig_letter = letter
        return fig

    raw_counts = ", ".join(f"{label.lower()} {tuple(map(int, row))}" for label, row in zip(classes, counts.to_numpy()))
    gate_ns = ", ".join(map(str, gate_counts.tolist()))
    pfig.deliver(
        build, stem=str(out / "BSCCM_celltype"), venue="nature", fig_no="5",
        source=[str(path.relative_to(ROOT)) for path in within_files + newdraw_files],
        title=f"Coarse gate classification reaches {accuracy:.1%} accuracy on held-out fields in draw 0.",
        claim=f"The N106 seed-0 model reaches {accuracy:.1%} accuracy on three coarse gates, and the two N106 seeds average "
              f"{mean10:.1%} balanced accuracy on the ten fluorescence gates. E8 T-versus-B separation gives "
              f"AUROC {b10_reg:.2f} on test draw 0 and {b01_reg:.2f} on test draw 1.",
        method=(
            "N106 seed 0 is the pre-specified full-budget v10 reference for the confusion matrix. "
            "Both archived seeds of the same ResNet-50, masked MSE and auxiliary cross-entropy recipe form "
            "the recall cohort. Seed is the only recipe difference. Fine-tuning used split-0 cells from both "
            "draws, and all gated evaluation cells are from draw 0 split 2. G and C3 in eval_preds.npz were "
            "joined to targets_v5cx_v10.npz, with train/evaluation separation checked by slide and field of view. "
            "Fine-gate recall comes from result.json. Cell-level predictions were saved for the coarse head only. "
            "In the across-draw assessment, the N097 scorer subtracts paired E8 marker z scores. "
            "N098 fits class-balanced logistic heads on frozen E8 constituent features with source-slide "
            "positives and negatives, standardises test logits before averaging and contrasts them by pair. "
            "The N098 regression scores and slide controls match the N097 direction-level archive. "
            "The symmetric AUROC matrix remains available in celltype_lineage_matrix.csv."
        ),
        params={
            "reference run": REFERENCE_RUNS[0],
            "recall runs": list(REFERENCE_RUNS),
            "gate labels by draw": f"Draw 0 pooled-antibody slide, {n3:,} coarse labels and {n10:,} fine labels. Draw 1, zero for both.",
            "confusion counts": f"Predicted class order lymphocyte, granulocyte, monocyte. {raw_counts}.",
            "recall sample sizes": f"In gate order, n = {gate_ns} in each run.",
            "chance reference": "Uniform prediction across ten gates, recall = 0.10.",
            "held-out directions": "b10 trains on draw 1 and tests draw 0. b01 trains on draw 0 and tests draw 1.",
            "lineage benchmark": "E8. Positive subsets are defined by the measured single-antibody marker "
                                 "using a Gaussian-mixture valley with a robust floor for rare-positive markers.",
            "head recipe": "N098 fit() and run_logits(), source-only class-balanced logistic heads with C = 0.001.",
            "lineage abbreviations": "NK, natural killer. Mono, monocyte. Neutro, neutrophil. Baso/pDC, basophil or plasmacytoid dendritic cell.",
            "colour scale in c": "Area under the receiver operating characteristic curve (AUROC) from 0.35 to 1.00.",
            "T-vs-B sample sizes": (
                f"b10 n = {int(tb.loc[('b10', E8_ARMS[0]), 'n_A'])} T and {int(tb.loc[('b10', E8_ARMS[0]), 'n_B'])} B. "
                f"b01 n = {int(tb.loc[('b01', E8_ARMS[0]), 'n_A'])} T and {int(tb.loc[('b01', E8_ARMS[0]), 'n_B'])} B."
            ),
        },
        panels={
            "a": {
                "legend": (
                    f"Row-normalised confusion matrix for n = {int(runs.n_cls3.iloc[0]):,} held-out draw-0 cells in "
                    f"n106_ref_fov_s0. Raw counts in predicted column order are {raw_counts}. "
                    f"Predicting the majority class ({majority}) for every cell yields "
                    f"{majority_n}/{coarse_n:,} correct ({majority_n / coarse_n:.1%}). "
                    "N106 fine-tunes on both draws. CD16, CD45 and CD3 fluorescence define the author gates, "
                    "which occur only on the draw-0 pooled-antibody slide."
                ),
                "why": "Row normalisation shows error patterns across classes with unequal cell counts.",
            },
            "b": {
                "legend": (
                    f"Recall for ten author fluorescence gates using n = {int(runs.n_cls10.iloc[0]):,} draw-0 cells "
                    f"per run. Bars give means over the two N106 seeds, and rings give individual runs. The dashed "
                    f"line marks uniform chance recall of {1 / len(gates):.2f}. In plotted order, gate sample "
                    f"sizes are n = {gate_ns} in each run."
                ),
                "why": "A common recall scale shows how large differences among gates persist across seeds.",
            },
            "c": {
                "legend": (
                    "Mean AUROC across b10 (test draw 0) and b01 (test draw 1) for E8 marker regression "
                    "and source-trained classification heads. A measured single-marker threshold defines each "
                    "lineage proxy on its own slide. The two slide-control columns apply each score to all "
                    "evaluated cells on the corresponding pair of slides. "
                    f"For T versus B, regression yields {b10_reg:.2f} in b10 and {b01_reg:.2f} in b01, "
                    f"and heads yield {b10_head:.2f} and {b01_head:.2f}, respectively. "
                    f"Each b01 pair involving B cells has {int(tb.loc[('b01', E8_ARMS[0]), 'n_B'])} "
                    "CD19-positive cells and receives equal weight with b10. "
                    f"Slide-control AUROCs range from {ctrl_lo:.2f} to {ctrl_hi:.2f}. Values below 0.50 indicate "
                    "that the score orders the slides opposite to the lineage pair."
                ),
                "why": "Matched method columns and their slide controls reveal differences specific to each lineage pair.",
            },
        },
        arrangement="The left column shows coarse and fine author-gate performance on held-out fields in draw 0. "
                    "The right column shows marker-defined lineage separability on held-out draws.",
    )


def main():
    out = output_dir(__doc__)
    render(out, compile_withindraw(), compile_newdraw())


if __name__ == "__main__":
    main()
