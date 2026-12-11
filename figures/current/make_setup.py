"""Render the blood-draw protocol, model and label coverage."""

import json
from pathlib import Path
import shlex

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import StrMethodFormatter

from common import (
    DRAWS, MARKERS, NOTEBOOK, ROOT, TARGETS, WORK, goal_targets, grouped_bars, legend,
    load_targets, marker_indices, output_dir, pfig, result, shades, source, table, test_rows,
)
from pfig.diagram import Diagram

MODEL_FAMILIES = {
    "n048_v9_base": "ResNet-50",
    "n048_v9_zoom2": "ResNet-50",
    "n053_cytoland": "Cytoland ConvNeXtV2-T",
    "comp_base": "ResNet-50",
    "comp_z2": "ResNet-50",
    "comp_cyto": "Cytoland ConvNeXtV2-T",
    "cnxs_plain": "ConvNeXt-S",
    "cnxs_comp": "ConvNeXt-S",
    "n103_cnxb_plain": "ConvNeXt-B",
    "n103_cnxb_comp": "ConvNeXt-B",
    "n110_cnxl_plain": "ConvNeXt-L",
    "n110_cnxl_comp": "ConvNeXt-L",
    "n110_cnxb4_plain": "ConvNeXt-B400",
    "n110_cnxb4_comp": "ConvNeXt-B400",
}


def member_components(direction):
    def plain(*runs):
        return [(run, "all outputs") for run in runs]

    def composite(*pairs):
        return [(run, role) for pair in pairs for run, role in zip(pair, ("single", "pooled"), strict=True)]

    short = {
        "n048_v9_base": plain("n048_v9_base"),
        "n048_v9_zoom2": plain("n048_v9_zoom2"),
        "n053_cytoland": plain("n053_cytoland"),
        "comp_base": composite(*[(f"n063_tpfov_s{s}", f"n063_panel_s{s}") for s in (2, 3)]),
        "comp_z2": composite(("n065_tpfov_z2", "n065_panel_z2")),
        "comp_cyto": composite(("n065_tpfov_cyto", "n065_panel_cyto")),
        "cnxs_plain": plain(*(
            ("n085_cnxs120_plain_s0", "n085_cnxs120_plain_s1") if direction == "b10"
            else ("n083_cnxs120_s0", "n084_cnxs120_s1")
        )),
        "cnxs_comp": composite(("n085_cnxs120_tpfov_s0", "n085_cnxs120_panel_s0")),
    }
    for prefix in ("n103_cnxb", "n110_cnxl", "n110_cnxb4"):
        short[f"{prefix}_plain"] = plain(f"{prefix}_plain_s0", f"{prefix}_plain_s1")
        short[f"{prefix}_comp"] = composite((f"{prefix}_tpfov_s0", f"{prefix}_panel_s0"))
    assert set(short) == set(MODEL_FAMILIES)
    return short


def rebuild_class_weights(submissions):
    weights = {}
    for path in sorted((submissions.parent / "cmds").glob("BSCCM_node*.txt")):
        for line_num, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            args = shlex.split(line)
            run = Path(args[args.index("--out") + 1]).name
            assert args[args.index("--protocol") + 1] == "b0to1"
            assert run not in weights
            weights[run] = float(args[args.index("--w-cls") + 1]), source(path, f"line {line_num}, --w-cls")
    expected = {f"n130_{name}_wcls0_b01" for parts in member_components("b01").values() for name, _ in parts}
    assert weights.keys() == expected
    assert {weight for weight, _ in weights.values()} == {0.0}
    return weights


def compile_head_recipes(n085, n110, submissions, labelled):
    rebuilt_weights = rebuild_class_weights(submissions)
    rows = []
    for direction in DRAWS:
        for i, (member, components) in enumerate(member_components(direction).items()):
            scorer = n085 if i < 8 else n110
            for name, role in components:
                run = f"{name}_{direction}"
                native_file = WORK / "runs" / run / "result.json"
                if native_file.is_file():
                    recipe_path = native_file
                    evidence = "archived result.json"
                else:
                    assert name.startswith("n110_cnxb4_"), native_file
                    twin = run.replace("n110_cnxb4_", "n103_cnxb_", 1)
                    recipe_path = WORK / "runs" / twin / "result.json"
                    evidence = "N103 recipe twin per N110 check()"
                cfg = json.loads(recipe_path.read_text())
                args = cfg["args"]
                assert args["channels"] == "all" and args["phase"] == 1
                assert len(cfg["targets"]) == 13
                head = args.get("head", "mse")
                panel = bool(args.get("panel_head", False))
                fov = float(args.get("fov_re", 0))
                assert ((head, bool(fov), panel) == {
                    "all outputs": ("mse", False, False),
                    "single": ("twopart", True, False),
                    "pooled": ("mse", False, True),
                }[role]), (run, role, head, fov, panel)
                source_draw = 1 - DRAWS[direction]
                assert args["protocol"] == ("b1to0" if direction == "b10" else "b0to1")
                assert args.get("dann", 0) == 0
                provenance = source(recipe_path, "targets, args.arch/head/fov_re/panel_head/w_cls/init_ssl")
                provenance += " + " + source(scorer, "member composition" if i < 8 else "pair() and check()")
                if direction == "b01":
                    w_cls, weight_source = rebuilt_weights[f"n130_{name}_wcls0_b01"]
                    provenance += " + " + weight_source
                    evidence += " (E12 stand-in for architecture/head/targets); class weight from the N130 command, wcls0 twin result.json not on Helma"
                else:
                    w_cls = args["w_cls"]
                provenance += " + " + source(TARGETS, f"batch={source_draw}, cls3 and cls10")
                class_loss_active = w_cls != 0 and labelled[source_draw]["cls3"] > 0
                assert not class_loss_active
                rows.append(dict(direction=direction, member=member, run=run, columns_used=role,
                                 architecture=args["arch"], head=head, targets=len(cfg["targets"]),
                                 fov_re=fov, panel_head=panel, class_weight=w_cls,
                                 source_draw=source_draw, source_draw_cls3_labels=labelled[source_draw]["cls3"],
                                 source_draw_cls10_labels=labelled[source_draw]["cls10"],
                                 class_loss_active=class_loss_active, evidence=evidence, source=provenance))
    return pd.DataFrame(rows)


def compile_tables():
    t = load_targets()
    index_file = WORK / "bsccm_index.parquet"
    meta_file = WORK / "cellmeta.npz"
    index = pd.read_parquet(index_file, columns=["global_index", "batch"]).sort_values("global_index")
    np.testing.assert_array_equal(index.global_index, np.arange(len(t["batch"])))
    np.testing.assert_array_equal(index.batch, t["batch"])
    with np.load(meta_file, allow_pickle=True) as meta, np.load(TARGETS) as labels:
        np.testing.assert_array_equal(meta["slide"], labels["slide"])
        gates = {key: labels[key] for key in ("cls3", "cls10")}
        assert all(np.all(values[t["batch"] == 1] == -1) for values in gates.values())
    labelled = {
        draw: {key: int((values[t["batch"] == draw] >= 0).sum()) for key, values in gates.items()}
        for draw in DRAWS.values()
    }

    j = marker_indices(t)
    surface_cols = [i for i, name in enumerate(t["names"]) if name.startswith(("single:", "grp:"))]
    rr, model_rows = [], []
    outputs = {}
    for direction, draw in DRAWS.items():
        g = test_rows(t, draw)
        measured = t["mask"][g] & np.isfinite(t["Y"][g])
        predfile = WORK / f"runs/n110_cnxl_plain_s0_{direction}/eval_preds.npz"
        run = predfile.with_name("result.json")
        info = json.loads(run.read_text())
        with np.load(predfile) as pred:
            np.testing.assert_array_equal(g, pred["G"])
        if info["n_eval"] != len(g):
            raise ValueError(f"{direction} row count does not match {run}")
        outputs[direction] = info
        filters = f"batch={draw}, split=2, eligible rows verified against {predfile}:G"
        for k, count, basis in (
            ("all LF cells", int((index.batch == draw).sum()), source(index_file, f"batch={draw}, count(global_index)")),
            ("split-2 cells", int(((t["batch"] == draw) & (t["split"] == 2)).sum()),
             source(TARGETS, f"batch={draw} and split=2")),
            ("evaluated cells", len(g), source(run, "n_eval") + " + " + source(TARGETS, filters)),
            ("cells with any single marker", int(measured[:, j].any(axis=1).sum()),
             source(TARGETS, f"{filters}, union of finite masked Y single:*")),
            ("cells with any surface marker", int(measured[:, surface_cols].any(axis=1).sum()),
             source(TARGETS, f"{filters}, union of finite masked Y single:* or grp:*")),
        ):
            rr.append(dict(direction=direction, draw=draw, metric=k, value=count, source=basis))
        for marker, col in zip(MARKERS, j, strict=True):
            rr.append(dict(direction=direction, draw=draw, metric=marker, value=int(measured[:, col].sum()),
                           source=source(TARGETS, f"{filters}, names[{col}]=single:{marker}, mask and finite Y")))
        src = 1 - draw
        for key in ("train_rows", "holdout_split", "train_panel", "max_train"):
            assert not info["args"].get(key), (run, key)
        assert info["args"]["include_gs"] == 0
        eligible = (t["mask"].any(axis=1) | (t["cls3"] >= 0)) & (t["hist_row"] < 0)
        tr = np.flatnonzero((t["batch"] == src) & eligible)
        if info["n_train"] != len(tr):
            raise ValueError(f"{direction} training rows {len(tr)} != n_train {info['n_train']} in {run}")
        train_measured = t["mask"][tr] & np.isfinite(t["Y"][tr])
        tfilters = (f"batch={src}, any mask or cls3>=0, hist_row<0 (scripts/train_lf.py tr), "
                    f"row count = {run.parent.name}/result.json:n_train")
        rr.append(dict(direction=direction, draw=src, metric="training cells", value=len(tr),
                       source=source(run, "n_train") + " + " + source(TARGETS, tfilters)))
        for marker, col in zip(MARKERS, j, strict=True):
            rr.append(dict(direction=direction, draw=src, metric=f"train:{marker}",
                           value=int(train_measured[:, col].sum()),
                           source=source(TARGETS, f"{tfilters}, names[{col}]=single:{marker}, mask and finite Y")))
        for key in ("arch", "channels", "phase", "epochs", "head", "init_ssl", "w_cls"):
            model_rows.append(dict(direction=direction, setting=key,
                                   value=info["args"][key], source=source(run, f"args.{key}")))
        model_rows.append(dict(direction=direction, setting="regression outputs", value=len(info["targets"]),
                               source=source(run, "length of targets")))
    a = outputs["b10"]
    assert a["args"]["channels"] == "all" and a["args"]["phase"] == 1
    assert a["args"]["head"] == "mse" and a["args"]["arch"] == "convnext_large"
    assert list(a["targets"]) == t["names"].tolist()

    n110 = result("N110", "n110_score.py")
    n085 = result("N085", "n085_score.py")
    n130 = result("N130", "n130_members_b01.csv")
    submissions = result("N130", "BSCCM_submit_wcls0_cc.sh")
    members = pd.read_csv(n130)["member"]
    assert set(members) == set(MODEL_FAMILIES) and members.is_unique
    cytoland_code = ROOT / "bsccm/cytoland.py"
    member_rows = [
        dict(member=member, family=family, source=(
            source(n130, f"member={member}") + " + " +
            source(n085 if i < 8 else n110,
                   "members(), comp()" if i < 8 else "ARMS, pair(), E14 set") +
            (" + " + source(cytoland_code, "lines 1–5,12–13") if member in ("n053_cytoland", "comp_cyto") else "")
        ))
        for i, (member, family) in enumerate(MODEL_FAMILIES.items())
    ]
    dataset_code = ROOT / "bsccm/data.py"
    training_code = ROOT / "scripts/train_lf.py"
    for direction in DRAWS:
        cytoland_run = WORK / f"runs/n053_cytoland_{direction}/result.json"
        cytoland_args = json.loads(cytoland_run.read_text())["args"]
        assert cytoland_args["arch"] == "cytoland" and not cytoland_args["init_ssl"]
        assert cytoland_args["channels"] == "all" and cytoland_args["phase"] == 1
        model_rows.append(dict(
            direction=direction, setting="Cytoland encoder input channels", value=24,
            source=source(cytoland_run, "args.arch, args.init_ssl, args.channels, args.phase")
            + " + " + source(training_code, "lines 552–560,741–748"),
        ))
    model_rows.extend(
        dict(direction=d, setting=k, value=v, source=source(p, ref))
        for d, k, v, p, ref in (
            ("both", "LED patterns", 23, dataset_code, "lines 2,10, led_array and CHSETS['all']"),
            ("both", "spatial crop", "128 × 128", dataset_code, "lines 2,26–29, led_array and dpc"),
            ("both", "LF input channels", 24, dataset_code, "lines 2,10, 23 LEDs plus phase"),
            ("BSCCM SSL", "encoder input channels with presence", 48, training_code, "lines 552–560,741–748"),
            ("both", "class head outputs", "3, 10", training_code, "line 577, c3 and c10"),
            ("b01", "E14-wcls0 class loss weight", 0, submissions, "w_cls=0 override"),
        )
    )
    counts = pd.DataFrame(rr)
    heads = compile_head_recipes(n085, n110, submissions, labelled)
    return counts, pd.DataFrame(member_rows), heads, [
        table("setup", counts), table("setup_model", pd.DataFrame(model_rows)),
        table("setup_members", pd.DataFrame(member_rows)), table("setup_head_recipes", heads),
    ]


def diagram_panel(fig, bounds):
    """Attach the house Diagram to one panel of the common canvas before adding nodes."""
    panel_height = bounds[3] * fig.get_figheight() * 25.4
    diagram = Diagram(height_mm=panel_height, letter=None)
    plt.close(diagram.fig)
    diagram.fig = fig
    diagram.ax = fig.add_axes(bounds)
    diagram.ax.set(xlim=(0, diagram.W), ylim=(panel_height, 0))
    diagram.ax.axis("off")
    return diagram


def count_member_types(heads):
    plain_rows = heads.loc[heads.columns_used.eq("all outputs"), ["direction", "member"]]
    pooled_rows = heads.loc[heads.columns_used.eq("pooled"), ["direction", "member"]]
    plain = plain_rows.groupby("direction").member.nunique()
    composite = pooled_rows.groupby("direction").member.nunique()
    expected = heads.groupby("direction").member.nunique()
    assert (plain + composite).equals(expected)
    assert plain.nunique() == composite.nunique() == 1
    return int(plain.iloc[0]), int(composite.iloc[0])


def draw_model(d, members, heads, plain, composite):
    """Four compact groups share one horizontal data-flow axis."""
    sx = d.W / 215.9
    sy = d.H / 59

    def group(title, x, y, w, h):
        return d.group(title, x * sx, y * sy, w * sx, h * sy)

    def box(parent, label, x, y, w, h, sub=None):
        return d.box(label, x * sx, y * sy, w * sx, h * sy, sub=sub, parent=parent, bold=True)

    def pill(parent, label, x, y, w):
        return d.tag(label, x * sx, y * sy, w * sx, h=5.0 * sy, parent=parent)

    inputs = group("Label-free input", 5, 14, 31, 31)
    box(inputs, "Cell crop", 7, 22, 27, 13, ["23 LED patterns", "Phase image"])
    pill(inputs, "[B, 24, 128, 128]", 7, 37, 27)

    encoder = group("Encoder", 43, 5, 60, 49)
    box(encoder, "Convolutional encoder", 45, 13, 56, 13, "Fine-tuned · source SSL or Cytoland")
    sizes = members.value_counts()
    families = [
        ("ResNet-50", "ResNet-50"),
        ("Cytoland ConvNeXtV2-T", "ConvNeXtV2-T"),
        ("ConvNeXt-S", "ConvNeXt-S"),
        ("ConvNeXt-B", "ConvNeXt-B"),
        ("ConvNeXt-L", "ConvNeXt-L"),
        ("ConvNeXt-B400", "ConvNeXt-B400"),
    ]
    for i, (family, label) in enumerate(families):
        pill(encoder, f"{label} ×{sizes[family]}", 45 + 28 * (i % 2), 30 + 7 * (i // 2), 27)

    readouts = group("Marker regression", 120, 5, 49, 49)
    targets = heads["targets"].unique().item()
    box(readouts, "Plain masked MSE", 122, 13, 45, 13, f"{plain} members · all targets")
    box(readouts, f"Composite · {composite} members", 122, 28, 45, 22,
        ["Two-part + FOV offsets · singles", "Panel head · pooled groups"])

    ensemble = group("E14-wcls0", 185, 14, 26, 31)
    box(ensemble, "Equal-weight\nmean", 187, 22, 22, 14, f"{len(MARKERS)} markers / cell")
    pill(ensemble, f"{len(members)} members", 187, 37, 22)

    d.arrow(inputs, encoder, route="h")
    d.arrow(encoder, readouts, route="h", label="[B, D]", label_w=10 * sx, label_at=0.43)
    d.arrow(readouts, ensemble, route="h", label=f"[B, {targets}]", label_w=11 * sx, label_at=0.40)

def main():
    out = output_dir(__doc__)
    counts, members, heads, compiled = compile_tables()
    count = counts.set_index(["draw", "metric"]).value
    goal, _ = goal_targets()
    plain, composite = count_member_types(heads)
    scale_audit = result("N113", "xf1/xf1_sc_by_draw.csv")
    ratios = pd.read_csv(scale_audit)[["ratio_d0", "ratio_d1"]]
    max_scale_change = float((ratios - 1).abs().to_numpy().max())
    colors = shades(["Draw 0", "Draw 1"], primary="Draw 0")

    def build():
        fig, unused = pfig.figure(height_mm=119, slide_mm="full")
        unused.remove()
        fig.set_layout_engine(None)
        diagram = diagram_panel(fig, [0.0, 0.455, 1.0, 0.545])
        draw_model(diagram, members.family, heads, plain, composite)
        ax = fig.add_axes([0.085, 0.11, 0.40, 0.30])
        axc = fig.add_axes([0.585, 0.11, 0.40, 0.30])
        if pfig.PAGE == "letter":
            pfig.panel_label(diagram.ax, "a", dx_mm=1.6, dy_mm=-5.0)
            pfig.panel_label(ax, "b", dx_mm=-15, dy_mm=3)
            pfig.panel_label(axc, "c", dx_mm=-15, dy_mm=3)
        grouped_bars(ax, MARKERS, count.loc[0].loc[list(MARKERS)], count.loc[1].loc[list(MARKERS)],
                     colors, ("Draw 0", "Draw 1"), "counts, not replicates")
        ax.set(ylabel="Labelled test cells", ylim=(0, 4350), yticks=np.arange(0, 4000, 1000))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        legend(ax, loc="upper left", ncols=2)
        train = [count.loc[d].loc[[f"train:{m}" for m in MARKERS]].to_numpy() for d in (0, 1)]
        grouped_bars(axc, MARKERS, train[0], train[1], colors, ("Draw 0", "Draw 1"), "counts, not replicates")
        top = 1.12 * max(float(v.max()) for v in train)
        axc.set(ylabel="Labelled training cells", ylim=(0, top))
        axc.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        legend(axc, loc="upper left", ncols=2)
        for a_ in (ax, axc):
            a_.tick_params(axis="x", labelsize=6 * pfig.KF)
        diagram._check()
        return fig

    labelled = [count.loc[draw, "cells with any single marker"] for draw in (0, 1)]
    train_total = [count.loc[draw, "training cells"] for draw in (0, 1)]
    evaluated = [count.loc[draw, "evaluated cells"] for draw in (0, 1)]
    pfig.deliver(
        build, stem=str(out / "BSCCM_setup"), venue="nature", fig_no="1",
        source=[str(p.relative_to(ROOT)) for p in compiled + [scale_audit]],
        title="Label-free marker prediction is evaluated across two held-out blood draws.",
        claim=(
            "Each evaluation exchanges source and test draws. Single-marker coverage varies between draws, "
            f"with CD19 measured in {count.loc[1, 'CD19']:,} cells in test draw 1."
        ),
        method=(
            "Draw counts come from bsccm_index.parquet (global_index and batch), cross-checked against "
            "targets_v5cx_v10.npz (batch, split, mask, Y, cls3, cls10 and hist_row) and cellmeta.npz (slide). "
            "The evaluated split-2 rows are verified against the G column of Helma "
            "n110_cnxl_plain_s0_b10/b01 eval_preds.npz. The member roster is established by the N085 and N110 "
            "scorers and N130 n130_members_b01.csv. Helma provides the E12 component result.json arguments. "
            "The eight ConvNeXt-B400 component recipe entries use their N103 twins following the N110 "
            "recipe-matching check. The B400 SSL schedule continues the 200-epoch N103 checkpoint for "
            "another 200 epochs, as configured in n110_ssl_B400.sbatch. "
            "The cf150 and v10 builds both derive gate labels independently of the fluorescence cofactor "
            "in scripts/make_targets_v3.py. The N130 archived b01 commands specify a zero class-loss weight. "
            "The Cytoland architecture and pretraining provenance follow bsccm/cytoland.py. "
            "In-domain SSL excludes the test draw. LED normalisation follows scripts/led_norm_stats.py and K048. "
            "N113 xf1_sc_by_draw.csv reports the per-channel comparison with single-draw scaling. "
            "Training rows follow scripts/train_lf.py: every source-draw cell with any marker mask or coarse gate label, "
            "all splits, Giemsa-paired cells excluded; their number equals n_train in the n110_cnxl_plain_s0 result.json "
            "of each direction. The masked loss uses a marker only where it is measured. "
            "Panels b and c report counts without standard deviations or hypothesis tests."
        ),
        params={
            "current goal": f"GOAL.md, min across {len(MARKERS)} single-marker Pearson correlations, target {goal:.2f}",
            "labels": "Scored on v10. Thirteen regression targets comprise eight single markers, four pooled spectral groups and autofluorescence. "
                      "The two n048 ResNet-50 members (v9_base, v9_zoom2) were fine-tuned on cofactor-150 targets "
                      "(targets_v5cx_cf150.npz) in both directions; the other 12 members on v10.",
            "input zoom": "Three ResNet-50 component runs (n048_v9_zoom2, n065_tpfov_z2, n065_panel_z2) crop the central "
                          "64 x 64 pixels and upsample them bilinearly to 128 x 128 (--zoom 2); all other runs use the full crop.",
            "auxiliary class loss": "Inactive in both directions. In b10 both gate arrays are −1 on every source-draw "
                                    "cell. In b01 all 27 N130 commands specify --w-cls 0.",
            "tensor shapes": "[B, D] denotes the pooled feature with encoder-dependent width. "
                             "[B, 13] denotes the marker-regression outputs before the single-marker selection.",
            "evaluated cells by test draw": f"Draw 0: {evaluated[0]:,}. Draw 1: {evaluated[1]:,}.",
            "family construction": "Plain members can average seeds. Composite members take the single-marker "
                                   "and pooled-group columns from separate runs following the scorer.",
        },
        panels={
            "a": {
                "legend": (
                    "Inductive in-domain SSL uses source-draw images only; Cytoland ConvNeXtV2-T uses external "
                    f"pretraining. {plain} plain members use masked mean squared error (MSE) for all targets. "
                    f"{composite} composite members use two-part regression and training-only field-of-view (FOV) "
                    "offsets for single markers, plus a panel head for pooled groups. Auxiliary class heads contribute "
                    "zero loss because b10 has no source gate labels and b01 uses zero class weight. "
                    "Normalisation uses the authors’ global backgrounds_p50 map, a scale from each slide’s background "
                    f"pixels (including test slides), and per-channel scales from both draws. The N113 single-draw "
                    f"estimates differed by at most {max_scale_change:.1%} per channel. "
                    "Two ResNet-50 members were fine-tuned on cofactor-150 targets and the other 12 on v10. "
                    f"E14-wcls0 averages {len(members)} member predictions equally per direction. "
                    "B denotes the batch dimension and D the "
                    "encoder-dependent embedding width."
                ),
                "why": "One row follows the prediction flow and places training variants beside the corresponding component.",
            },
            "b": {
                "legend": (
                    "Labelled split-2 cells tested in b10 (train draw 1, test draw 0) and b01 (train draw 0, "
                    "test draw 1). Marker fine-tuning uses source-draw labels. For each of eight single "
                    f"markers, Pearson r is averaged over both directions, and GOAL is the minimum of those "
                    f"means (target {goal:.2f}). The split contains {labelled[0]:,} cells with any single "
                    f"marker in draw 0 and {labelled[1]:,} in draw 1. Bar height gives n = the number of "
                    "cells with finite, observed v10 labels per marker and draw; bars are counts, without "
                    "standard deviations or hypothesis tests."
                ),
                "why": "Grouped counts expose small evaluation groups that would be obscured by a draw-wide sample size.",
            },
            "c": {
                "legend": (
                    "Labelled training cells per single marker in the source draw (draw 1 trains b10, draw 0 trains b01; "
                    f"{train_total[1]:,} and {train_total[0]:,} training cells in total). Bar height gives n = labelled "
                    "cells per marker and draw; bars are counts, without standard deviations or hypothesis tests. "
                    "Colours match panel b."
                ),
                "why": (
                    f"Test coverage tracks each draw’s own label coverage. Draw-0 CD19 has {count.loc[0, 'CD19']:,} "
                    f"split-2 cells out of {count.loc[0, 'train:CD19']:,} labelled draw-0 cells "
                    f"({count.loc[0, 'CD19'] / count.loc[0, 'train:CD19']:.1%}). Each direction trains on the opposite draw. "
                    f"CD19 has more training labels in draw 0 than in draw 1 ({count.loc[0, 'train:CD19']:,} versus "
                    f"{count.loc[1, 'train:CD19']:,}), while CD3 has fewer ({count.loc[0, 'train:CD3']:,} versus "
                    f"{count.loc[1, 'train:CD3']:,})."
                ),
            },
        },
        arrangement="The prediction flow and its training variants precede the labelled coverage of the held-out tests (b) and of the source-draw training sets (c).",
    )


if __name__ == "__main__":
    main()
