"""Reconstruct the archived Helma E12 predictions and render held-out per-cell densities."""

import json
import os

import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator
from scipy.stats import pearsonr

from common import (
    DRAWS, MARKERS, ROOT, TARGETS, WORK, marker_indices, output_dir, pfig, result,
    source, table, test_rows,
)

E12 = "E12 = E10 + L"
EXPECTED = 0.70084
TOLERANCE = 1e-4
QUANTILES = (0.002, 0.998)
GRIDSIZE = 31
PANEL_MARKERS = ("CD16", "HLA-DR", "CD19")


def load_e12():
    n085 = result("N085", "n085_score.py")
    n110 = result("N110", "n110_score.py")
    archived_scores = result("N110", "n110_scores_interim.csv")
    archived = pd.read_csv(archived_scores).set_index("set")
    b400_parts = ("plain_s0", "plain_s1", "tpfov_s0", "panel_s0")
    b400_present = sum((WORK / f"runs/n110_cnxb4_{p}_{d}/eval_preds.npz").is_file()
                       for p in b400_parts for d in DRAWS)

    # Read only the definition blocks, following N110's own reuse of N085.
    ns = {}
    prefix = n085.read_text().split("SETS = {", 1)[0]
    os.environ["BSCCM_WORK"] = str(WORK)
    exec(compile(prefix, str(n085), "exec"), ns)
    labels = ns["T"]
    rows = {d: test_rows(labels, draw) for d, draw in DRAWS.items()}
    manifest = []

    def loader(run, direction):
        path = WORK / f"runs/{run}_{direction}/eval_preds.npz"
        with np.load(path) as archive:
            prediction, row_ids = archive["P"], archive["G"]
        np.testing.assert_array_equal(row_ids, rows[direction], err_msg=str(path))
        assert prediction.shape == (len(row_ids), len(ns["names"])) and np.isfinite(prediction).all(), path
        metadata = path.with_name("result.json")
        class_weight = float(json.loads(metadata.read_text())["args"]["w_cls"])
        manifest.append(dict(direction=direction, run=f"{run}_{direction}", n=len(row_ids),
                             class_weight=class_weight,
                             source=source(path, "G and P") + " + " + source(metadata, "args.w_cls")))
        return {"P": prediction, "G": row_ids}

    ns["L"] = loader
    n110_code = n110.read_text()
    n110_ns = {**ns, "R": f"{WORK}/runs/", "EX": DRAWS, "json": json}
    begin = n110_code.index("ARMS = {")
    end = n110_code.index("nb4 =")
    definitions = "\n" * n110_code.count("\n", 0, begin) + n110_code[begin:end]
    begin = n110_code.index("SRC = {")
    end = n110_code.index("rows, bE8")
    definitions += "\n" * (n110_code.count("\n", 0, begin) - definitions.count("\n")) + n110_code[begin:end]
    exec(compile(definitions, str(n110), "exec"), n110_ns)

    values, checks = {}, []
    for direction, draw in DRAWS.items():
        members, g = ns["members"](direction)
        np.testing.assert_array_equal(g, rows[direction])
        base = list(members.values())
        b = n110_ns["pair"]("n103_cnxb", direction, g)
        l = n110_ns["pair"]("n110_cnxl", direction, g)
        for variant, x, y in zip(("plain", "composite"), l, b, strict=True):
            n110_ns["not_a_copy"](x, y, f"L {variant} {direction}")
        for set_name, predictions in (("E8", base), ("E10", base + b), (E12, base + b + l)):
            p = np.mean(predictions, axis=0)
            r, _ = ns["score"](p, g)
            reference = archived.loc[set_name, direction]
            np.testing.assert_allclose(r, reference, rtol=0, atol=TOLERANCE)
            checks.append(dict(set=set_name, direction=direction, members=len(predictions), test_draw=draw,
                               n_eval=len(g), recomputed=r, archived=reference, tolerance=TOLERANCE,
                               source=source(archived_scores, f"set={set_name}, {direction}")))
            if set_name == E12:
                values[direction] = (p, g, r)
    score = float(np.mean([r for _, _, r in values.values()]))
    checks.append(dict(set=E12, direction="mean", members=12, test_draw="both",
                       n_eval=sum(len(g) for _, g, _ in values.values()),
                       recomputed=score, archived=archived.loc[E12, "GOAL"], tolerance=TOLERANCE,
                       brief_expected=EXPECTED, difference=score - EXPECTED, b400_runs_present=b400_present,
                       source=source(archived_scores, f"set={E12}, GOAL") + " + N138 brief"))
    check = pd.DataFrame(checks)
    check["passed"] = (check["recomputed"] - check["archived"]).abs().le(TOLERANCE)
    check.loc[check.direction.eq("mean"), "passed"] &= abs(score - EXPECTED) <= TOLERANCE
    table("e12_check", check)
    if not check.passed.all():
        raise ValueError(f"E12 provenance check failed. Common-11 GOAL {score:.8f}, expected {EXPECTED:.5f}")
    member_table = pd.DataFrame(manifest)
    b01_weight = member_table.loc[member_table.direction.eq("b01"), "class_weight"].unique().item()
    assert b01_weight == 0.5
    table("e12_members", member_table)
    print(f"E12 common-11 GOAL {score:.12f} (expected {EXPECTED:.5f}, tolerance {TOLERANCE:g})", flush=True)
    return values, labels, score, b01_weight


def compile_per_cell(values, targets):
    n136_scores = result("N136", "BSCCM_n136_per_marker.csv")
    e14 = pd.read_csv(n136_scores).query("arm == 'E14-wcls0'").set_index("marker")
    data = {}
    summaries = []
    stack = []
    for direction, (pred, g, _) in values.items():
        for marker, j in zip(MARKERS, marker_indices(targets), strict=True):
            y = targets["Y"][g, j]
            keep = targets["mask"][g, j] & np.isfinite(y)
            x, p = y[keep], pred[keep, j]
            assert len(x) > 2 and np.isfinite(p).all()
            r = float(np.corrcoef(x, p)[0, 1])
            data[direction, marker] = x, p
            provenance = (
                "targets_v5cx_v10.npz[Y,mask;row=global_index,col=target_col] "
                "+ e12_members.csv[direction,source]"
            )
            e14_r = float(e14.loc[marker, direction])
            comparison = source(n136_scores, f"arm=E14-wcls0 marker={marker}, {direction}")
            summaries.append(dict(marker=marker, direction=direction, n=len(x), pearson_r=r,
                                  e14_wcls0_pearson_r=e14_r, absolute_gap=abs(e14_r - r),
                                  shown=marker in PANEL_MARKERS, source=provenance + " + " + comparison))
            stack.append(pd.DataFrame(dict(marker=marker, direction=direction, global_index=g[keep],
                                           target_col=j, measured=x, predicted=p, source=provenance)))
    summary = pd.DataFrame(summaries)
    for _, scores in summary.groupby("direction"):
        assert scores.loc[scores.pearson_r.idxmax(), "marker"] == "CD16"
        assert scores.loc[scores.pearson_r.idxmin(), "marker"] == "CD19"
    b01 = summary.loc[summary.direction.eq("b01")]
    largest_gap = b01.loc[b01.absolute_gap.idxmax()]
    points_file = table("percell", pd.concat(stack, ignore_index=True))
    summary_file = table("percell_summary", summary)
    return data, points_file, summary_file, largest_gap


def main():
    out = output_dir(__doc__)
    values, targets, score, b01_weight = load_e12()
    data, point_file, summary_file, largest_gap = compile_per_cell(values, targets)
    comparison = (
        f"E12 b01 members used auxiliary class-loss weight {b01_weight:g}. "
        f"The largest b01 correlation difference from E14-wcls0 is {largest_gap.absolute_gap:.3f} "
        f"({largest_gap.marker}, {largest_gap.pearson_r:.3f} versus {largest_gap.e14_wcls0_pearson_r:.3f})."
    )
    limits = {}
    for marker in PANEL_MARKERS:
        axis_limits = []
        for k in (0, 1):   # 0 = measured (x), 1 = predicted (y), pooled over both directions
            values_both = np.concatenate([data[direction, marker][k] for direction in DRAWS])
            lo, hi = np.quantile(values_both, QUANTILES)
            margin = 0.04 * (hi - lo)
            axis_limits.append((lo - margin, hi + margin))
        limits[marker] = tuple(axis_limits)

    for direction, draw in DRAWS.items():
        render(out, direction, draw, data, limits, score, point_file, summary_file, comparison)


def render(out, direction, draw, data, limits, score, point_file, summary_file, comparison):
    stem = f"BSCCM_percell_{direction}"

    def build():
        fig, axes = pfig.figure(1, len(PANEL_MARKERS), height_mm=90, slide_mm="full")
        norm = LogNorm(vmin=1)
        densities = []
        for i, (ax, marker) in enumerate(zip(axes, PANEL_MARKERS, strict=True)):
            x, p = data[direction, marker]
            (xlo, xhi), (ylo, yhi) = limits[marker]
            # cells beyond the axis range are drawn in the edge bins, not dropped
            bins = ax.hexbin(np.clip(x, xlo, xhi), np.clip(p, ylo, yhi), gridsize=GRIDSIZE,
                             extent=(xlo, xhi, ylo, yhi), cmap=pfig.SEQ, norm=norm, mincnt=1,
                             linewidths=0.15 * pfig.K, edgecolors="white")
            densities.append(bins)
            pfig.corr_note(ax, x, p)
            lo, hi = max(xlo, ylo), min(xhi, yhi)
            ax.plot([lo, hi], [lo, hi], color=pfig.BASELINE, lw=0.6 * pfig.K,
                    linestyle=(0, (3, 2)), zorder=1)
            ax.set(xlim=(xlo, xhi), ylim=(ylo, yhi),
                   xlabel=f"Measured {marker} (v10)", ylabel=f"Predicted (test draw {draw})" if i == 0 else None)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
        norm.vmax = max(float(bins.get_array().max()) for bins in densities)
        shrink = 0.47 if pfig.PAGE == "slide" else 0.63
        bar = fig.colorbar(densities[0], ax=axes, fraction=0.04, pad=0.023, shrink=shrink)
        bar.ax.set_gid(pfig.NO_LETTER)
        bar.outline.set_linewidth(0.6 * pfig.K)
        bar.ax.tick_params(labelsize=6 * pfig.KF, width=0.6 * pfig.K, length=2 * pfig.K)
        bar.set_label("Cells per bin")
        pfig.log_axis(bar.ax)
        return fig

    labels = {}
    for i, marker in enumerate(PANEL_MARKERS):
        x, p = data[direction, marker]
        (xlo, xhi), (ylo, yhi) = limits[marker]
        clipped = int(np.sum((x < xlo) | (x > xhi) | (p < ylo) | (p > yhi)))
        r, pval = pearsonr(x, p)
        ptxt = "P < 0.0001" if pval < 1e-4 else f"P = {pval:.2g}"
        clip_txt = ("All cells lie within the axis range." if clipped == 0 else f"{clipped} cell beyond the axis range is drawn in an edge bin." if clipped == 1
                    else f"{clipped} cells beyond the axis range are drawn in the edge bins.")
        labels["abc"[i]] = {
            "legend": (
                f"Measured and predicted {marker} in test draw {draw}. "
                f"Pearson correlation r = {r:.2f} (two-sided {ptxt}; n = {len(x):,} cells). "
                "The dashed line marks equal measured and predicted values. "
                + clip_txt
            ),
            "why": "Binned density retains overlapping observations and the agreement diagonal reveals prediction compression.",
        }
    labels["a"]["legend"] += (
        " All panels share a logarithmic colour scale showing cells per hexagonal bin. "
        "Axes span the 0.2nd to 99.8th percentiles of each marker's measured and predicted values over both "
        "directions, so measured and predicted axes differ in range. "
        "P values are nominal two-sided Pearson tests. Cells may share imaging fields. "
        "E12 (2026-12-08) is shown because E14-wcls0 per-cell predictions reside on the other cluster. "
        + comparison
    )
    highest = np.corrcoef(*data[direction, "CD16"])[0, 1]
    lowest = np.corrcoef(*data[direction, "CD19"])[0, 1]
    figure_number = "3a" if direction == "b10" else "3b"
    pfig.deliver(
        build, stem=str(out / stem), venue="nature", fig_no=figure_number,
        source=[str(point_file.relative_to(ROOT)), str(summary_file.relative_to(ROOT)),
                str(point_file.with_name("e12_check.csv").relative_to(ROOT)),
                str(point_file.with_name("e12_members.csv").relative_to(ROOT))],
        title=f"E12 correlations span {lowest:.2f} for CD19 to {highest:.2f} for CD16 on test draw {draw}.",
        claim=f"CD16 has the highest and CD19 the lowest E12 Pearson correlation on test draw {draw}.",
        method=(
            "Cells have a finite measured v10 label and the corresponding observed target mask. "
            "N085 members() and N110 pair() provide the E8, ConvNeXt-B and ConvNeXt-L parts of E12. "
            "The definition blocks were reused without running either scoring script's output or bootstrap code. "
            "Each component's eval_preds.npz G rows matched the eligible draw and split exactly. "
            "The scorer's equal member weights and v10 common-11 calculation were reproduced and checked "
            "against n110_scores_interim.csv and the preregistered B400-failure composition."
        ),
        params={
            "E12 legacy common-11 Pearson r": f"{score:.8f}",
            "evaluation": f"{direction}, source draw {1 - draw}, test draw {draw}, split 2",
            "predictions": "E12 as of 2026-12-08, 12 members. E14-wcls0 per-cell predictions reside on the other cluster.",
            "measurement": f"{TARGETS}, Y and mask, v10 marker-specific asinh intensity units",
            "density": f"Matplotlib hexbin, gridsize {GRIDSIZE}, bins with at least one cell",
            "colour scale": "Shared logarithmic raw count scale, from one cell to the largest bin count across the three panels",
            "limits": "Per marker, measured (x) and predicted (y) axes each span the 0.2nd to 99.8th percentile over both directions, with 4% margins; cells beyond are clipped into the edge bins",
        },
        panels=labels,
        arrangement=(
            "The panels show the highest agreement (CD16), low agreement (HLA-DR) and the lowest agreement (CD19). "
            "The measured and predicted axis limits for each marker match between the two figures."
        ),
        notes="E12 (2026-12-08) is shown because E14-wcls0 per-cell predictions reside on the other cluster.",
    )


if __name__ == "__main__":
    main()
