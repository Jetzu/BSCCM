"""Render N139 paper and slide figures from the provenance CSVs."""

import os
import re
import sys

# Keep Matplotlib and bytecode caches off the home filesystem.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/n139_codex")
sys.dont_write_bytecode = True

import matplotlib
import numpy as np
import pandas as pd
import scipy
from matplotlib.container import ErrorbarContainer
from matplotlib.ticker import MaxNLocator

from collect import CAL, CLASSES, DRAWS, E12, E14, FAMILIES, HERE, KEY, MARKERS
from collect import MEMBERS, POOLED, R50, SEED, BOOT, VITS, save
from common import NOTEBOOK, ROOT, legend, output_dir, pfig, shades, source

DRAW_LABELS = {"b10": "Test draw 0", "b01": "Test draw 1"}

def colour_map(names, **kwargs):
    names = tuple(names)
    return dict(zip(names, shades(names, **kwargs), strict=True))


# Allocate family colours in a fixed order so that every panel uses the same mapping
# even on a checkout without a project colours file.
FAMILY_COLOURS = colour_map((*FAMILIES, E12, E14), baseline=(R50,), primary=E14)
VIT_COLOUR = next(c for c in pfig.PALETTE if c not in {FAMILY_COLOURS[f] for f in FAMILIES})
DRAW_COLOURS = colour_map(DRAW_LABELS.values(), primary=DRAW_LABELS["b10"])
VERSIONS = f" NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__}, Matplotlib {matplotlib.__version__}."
E12_METHOD = ("N138 reconstructed E12 from the archived N085 and N110 recipes using equal weights over 12 members. "
              "Prediction row IDs were verified against split 2 of the held-out draw and joined to finite masked v10 values.")
STAR_KEY = ("Significance thresholds are *P < 0.05, **P < 0.01, ***P < 0.001 and ****P < 0.0001. "
            "The symbol ns denotes P ≥ 0.05.")
DIRECTION_NOTE = "Each model trained on the opposite draw. Both directions use split 2 of the test draw."


def read(name):
    return pd.read_csv(HERE / f"data/{name}.csv")


def deliver(out, name, number, build, tables, title, method, params, panels, arrangement=None):
    caption_panels = {k: {"legend": legend_text, "why": why}
                      for k, (legend_text, why) in zip("abc", panels, strict=False)}
    stem = "BSCCM_" + name
    pfig.deliver(build, stem=str(out / stem), venue="nature", fig_no=number,
                 source=[str((HERE / f"data/{t}.csv").relative_to(ROOT)) for t in tables],
                 title=title, claim=title, method=method + VERSIONS, params=params,
                 panels=caption_panels, arrangement=arrangement)
    print(f"Delivered {stem}", flush=True)


def grouped(ax, categories, series, values, colors, *, reason, rings=False, intervals=None):
    """Use pfig bars with grouped positions and optional external percentile intervals."""
    ticks = np.arange(len(categories))
    width = 0.83 / len(series)
    centers = ticks[:, None] + (np.arange(len(series)) - (len(series) - 1) / 2) * width
    labels = [" ".join(category.splitlines()) for category in categories]
    names = [f"{label} · {key}" for label in labels for key in series]
    groups = [np.atleast_1d(group) for category in zip(*(values[key] for key in series), strict=True)
              for group in category]
    if intervals is not None:
        # External intervals apply to one estimate per bar. pfig records their type
        # and skips its own t intervals because these groups each contain one estimate.
        assert all(len(group) == 1 for group in groups)
    pfig.bar(ax, groups, [colors[key] for key in series] * len(categories), names=names,
             width=width * 0.91, err="ci95" if intervals is not None else "sd")
    if intervals is None:
        # pfig requires an error-bar mode for multi-seed groups. Retain the
        # seed data and bar bookkeeping while rendering just the seed rings.
        for artist in list(ax.containers):
            if isinstance(artist, ErrorbarContainer):
                artist.remove()
        ax._pfig["err"] = None
    for i, (bar, points, center, group) in enumerate(
            zip(ax.patches, list(ax.collections), centers.ravel(), groups, strict=True)):
        bar.set_x(center - bar.get_width() / 2)
        bar.set_label(series[i] if i < len(series) else "_nolegend_")
        if rings and len(group) > 1:
            shift = np.linspace(-width * 0.23, width * 0.23, len(group))
            points.set_offsets(np.column_stack((center + shift, group)))
            points.set_sizes([6 * pfig.K**2])
            points.set_linewidths(0.45 * pfig.K)
        else:
            points.remove()
    if intervals is not None:
        cap = width * 0.25
        for column, key in enumerate(series):
            x = centers[:, column]
            low, high = intervals[key]
            ax.vlines(x, low, high, color="black", lw=0.65 * pfig.K, zorder=4)
            ax.hlines(low, x - cap, x + cap, color="black", lw=0.65 * pfig.K, zorder=4)
            ax.hlines(high, x - cap, x + cap, color="black", lw=0.65 * pfig.K, zorder=4)
    ax.set_xticks(ticks, categories, rotation=0, ha="center")
    ax.set_xlim(-0.55, len(categories) - 0.45)
    pfig.no_stats(ax, reason)


def ring_line(ax, x, y, colour, **kwargs):
    pfig.line(ax, x, y, colour, marker=None, **kwargs)
    ax.scatter(x, y, facecolors="none", edgecolors="black", s=9 * pfig.K**2,
               lw=0.5 * pfig.K, zorder=4)


def ensemble(out):
    data = read("encoder_marker")
    frame = data.loc[(data.family != R50) | (data.variant == "v9")]
    per_seed = frame.groupby(["family", "seed", "marker"]).r.mean()
    families = (*FAMILIES, E12, E14)
    groups = {f: [per_seed.xs((f, m), level=("family", "marker")).to_numpy()
                  for m in MARKERS] for f in families}
    q = read("ensemble_quartiles")
    residual = read("ensemble_residual_correlations")
    order = list(MEMBERS.values())
    matrix = residual.pivot_table(index="member_a", columns="member_b", values="r").loc[order, order]
    off = matrix.to_numpy()[np.triu_indices(12, 1)]
    min_curve = q.query("metric == 'min8'").set_index("k")
    single, five, full = min_curve.loc[[1, 5, 12], "median"]
    tail_counts = [int(n) for n in min_curve.loc[[10, 11, 12], "n"]]
    metrics = {"min8": "Minimum across 8", "mean8": "Mean across 8"}
    colors = colour_map(metrics.values(), primary=metrics["min8"])

    def build():
        fig, (a, b) = pfig.figure(2, 1, height_mm=136, slide_mm="full")
        grouped(a, MARKERS, families, groups, FAMILY_COLOURS, rings=True,
                reason="The marker-specific ensemble comparison has one estimate per ensemble. "
                       "The replicated single-family tests use common-11 in Fig. S3.")
        a.set(ylabel="Pearson r", ylim=(0, 1.12), yticks=(0, 0.25, 0.5, 0.75, 1))
        legend(a, loc="upper center", ncols=7, columnspacing=0.85)
        for key, label in metrics.items():
            series = q.loc[q.metric == key]
            err = np.vstack([series["median"] - series.q1, series.q3 - series["median"]])
            ring_line(b, series.k, series["median"], colors[label], label=label, err=err)
        b.set(xlabel="E12 members averaged", ylabel="Pearson r", xticks=range(1, 13), ylim=(0.24, 0.71))
        legend(b, loc="center right")
        return fig

    deliver(out, "ensemble_size", "S1", build, ("encoder_marker", "ensemble_quartiles", "ensemble_subsets", "ensemble_components"),
            f"Median worst-marker correlation rises from {single:.3f} with one E12 member to {five:.3f} with five and {full:.3f} with twelve.",
            E12_METHOD + " Unweighted subsets used the same member indices in both directions. "
            "N136 supplied the E14-wcls0 marker scores. Single-model predictions were rescored on v10.",
            {"directions": DIRECTION_NOTE, "subsets": "All distinct subsets when at most 200, otherwise 200 sampled uniformly without replacement per k",
             "subset seed": SEED, "size range": "1–12 E12 members", "score": "Average directions per marker first, then take the minimum or mean across eight markers"},
            [("Bars show mean Pearson r across directions and, for single models, across seeds. Rings mark individual scores "
              "for the plain models. There are n = 2 seeds each for v9-trained ResNet-50, Cytoland, ConvNeXt-S and ConvNeXt-B "
              "and n = 8 for ConvNeXt-L. Seed s.d. is tabulated in the panel description. Each ensemble contributes one estimate. "
              "E14-wcls0 uses additional members and a changed class-loss recipe.",
              "Grouped bars and rings preserve marker-specific performance and seed spread. A single score would conceal weak markers."),
             (f"Points and whiskers show the median and interquartile range across up to 200 distinct subsets at each size "
              f"from the archived N085/N110 E12 composition. Worst-marker r changes by {full - five:.3f} from five members to "
              f"the full pool. The interquartile range narrows near twelve as subsets share more members. "
              f"Only {tail_counts[0]}, {tail_counts[1]} and {tail_counts[2]} distinct subsets exist at sizes ten, eleven and twelve, respectively.",
              "Subset-size curves preserve the ordering of ensemble sizes. Whiskers identify composition variability without implying a confidence interval.")],
            "The marker comparison benchmarks individual architectures. The subset curve isolates size within the E12 pool and leaves the incremental contribution of the E14-wcls0 recipe unresolved.")

    def residual_build():
        fig, ax = pfig.figure(height_mm=153, slide_mm="full")
        pfig.heatmap(ax, matrix.to_numpy(), order, order, vmin=0.85, vmax=1, values="{:.2f}",
                     label="Residual Pearson r")
        return fig

    deliver(out, "ensemble_size_residuals", "S2", residual_build,
            ("ensemble_residual_correlations", "ensemble_components"),
            f"Pairwise E12 residual correlations span {off.min():.2f}–{off.max():.2f}.",
            E12_METHOD + " Each member residual equals prediction minus measurement. For each marker and direction, "
            "the correlation used the common labelled cells of both members. The 16 correlations were averaged equally.",
            {"members": MEMBERS, "unit": "12 archived E12 members, including composites",
             "range": "0.85–1.00 for display", "directions": DIRECTION_NOTE},
            [("Cells show Pearson correlations of prediction errors for pairs of E12 members, averaged over eight "
              "markers and two directions. Rows and columns group members by encoder family. The unit diagonal shows autocorrelation.",
              "A labelled heatmap exposes family blocks and individual pairs. The mean alone would obscure pairwise structure.")])


def stats_records(panel, names, groups, csv, value_col, paired=False):
    tests = pfig.compare(groups, [(0, i) for i in range(1, len(groups))], test="auto", paired=paired)
    return [dict(panel=panel, reference=names[test["i"]], group=names[test["j"]], **test,
                 source=source(HERE / f"data/{csv}.csv",
                               f"{names[test['i']]} vs {names[test['j']]}, {value_col}")) for test in tests]


def encoders(out):
    frame = read("encoder_legacy").groupby(["family", "seed"]).common11.mean()
    cnn, vit = FAMILIES, (R50, *VITS)
    tests = []
    for panel, names in (("a", cnn), ("b", vit)):
        tests.extend(stats_records(panel, names, [frame.loc[n].to_numpy() for n in names],
                                   "encoder_legacy", "common11, seed means of directions"))
    save("encoder_tests", tests)
    data = read("encoder_marker").query("variant == 'v10'")
    order = [*cnn, *VITS]
    matrix = data.pivot_table(index="family", columns="marker", values="r").loc[order, list(MARKERS)]
    means = frame.groupby(level=0).mean()
    winning = means.loc[list(cnn)].idxmax()
    best_vit = means.loc[list(VITS)].max()

    def build():
        fig, unused = pfig.figure(height_mm=154, slide_mm="full")
        unused.remove()
        grid = fig.add_gridspec(2, 2, height_ratios=(0.83, 1.17))
        a, b, c = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
        for ax, names in ((a, cnn), (b, vit)):
            groups = [frame.loc[n].to_numpy() for n in names]
            colors = [FAMILY_COLOURS[n] if n in FAMILIES else VIT_COLOUR for n in names]
            pfig.bar(ax, groups, colors, names=names)
            ax.set(ylim=(0, 0.80), ylabel="Common-11 Pearson r" if ax == a else "")
            if ax == a:
                pfig.stats_vs_ref(ax, R50)
            else:
                pfig.no_stats(ax, "Each ViT has only one seed, so a comparison to the two-seed reference is untestable.")
        pfig.heatmap(c, matrix.to_numpy(), order, MARKERS, vmin=0.2, vmax=1.0, label="Pearson r")
        return fig

    deliver(out, "encoders", "S3", build, ("encoder_legacy", "encoder_tests", "encoder_marker"),
            f"{winning} reaches mean common-11 correlation {means[winning]:.3f}, compared with {best_vit:.3f} for the highest-scoring ViT.",
            "Archived N053, N103, N108 and N110–N112 single-model scores were verified against the Helma predictions. "
            "V10 predictions were scored on masked values with verified global test row IDs. Comparisons across projects include training-recipe differences.",
            {"reference": "V10 SSL ResNet-50, seeds 0 and 1", "metric": "Legacy v10 common-11 means eight single markers and three group readouts",
             "heatmap": "Unweighted directions and seeds", "test": "Two-sided Welch t test with Holm correction within each panel where estimable"},
            [("CNN models. Bars show seed means with s.d. whiskers and one ring per seed. ResNet-50, Cytoland, ConvNeXt-S "
              "and ConvNeXt-B each have n = 2 seeds and ConvNeXt-L has n = 8. Symbols compare each family with SSL ResNet-50 "
              "using two-sided Welch tests with Holm correction within the panel. Few seeds limit inference. " + STAR_KEY,
              "Bars and rings display the supported seed counts and their spread. Ranking only the means would obscure this."),
             ("Vision transformers (ViTs). Bars show means, s.d. whiskers where defined and one ring per seed. "
              "Each ViT has n = 1 seed. The SSL ResNet-50 reference has n = 2 seeds.",
              "A separate panel keeps model names readable and shares the CNN panel’s reference and vertical scale."),
             ("Pearson r for each single marker, averaged over both directions and the available seeds. "
              "The heatmap uses held-out predictions of all eight encoder families.",
              "A marker-by-family matrix exposes differences obscured by the common-11 ranking.")],
            "The two aggregate panels compare architecture groups on the same legacy metric. Marker scores identify which targets underlie the aggregate performance.")


def dynamics(out):
    frame = read("training_epochs").groupby(["family", "seed", "epoch", "marker"]).r.mean()
    series = {m: frame.xs(m, level="marker") for m in KEY}
    by_seed = frame.groupby(["family", "seed", "epoch"])
    series["mean8"] = by_seed.mean()
    series["min8"] = by_seed.min()
    matrix = {key: {family: data.xs(family, level="family").unstack("epoch")
                    for family in FAMILIES} for key, data in series.items()}
    means = {key: values.groupby(["family", "epoch"]).mean().unstack("epoch")
             for key, values in series.items()}
    delta = {key: values[10] - values[8] for key, values in means.items()}
    mean_late = delta["mean8"].abs().max()
    mean_from_seven = (means["mean8"][10] - means["mean8"][7]).abs().max()
    min_late = delta["min8"]
    cd19_late, hladr_late, cd56_late = [delta[m] for m in KEY]
    cd56_seeds = series["CD56"].unstack("epoch")
    cd56_change = cd56_seeds[10] - cd56_seeds[8]
    declines = cd56_change.lt(0).groupby("family").agg(["sum", "count"])
    decline_counts = ", ".join(f"{row['sum']}/{row['count']} for {family}" for family, row in declines.iterrows())
    goal_text = (NOTEBOOK / "GOAL.md").read_text()
    min8_seed_sd = float(re.search(r"^noise:\s*([0-9.]+)", goal_text, re.M)[1])
    cd56_seed_sd = float(re.search(r"^noise_source:.*CD56\s+(\.[0-9]+)", goal_text, re.M)[1])
    ylabels = {"mean8": "Mean Pearson r across 8", "min8": "Minimum Pearson r across 8"}
    notes = {
        "mean8": (
            "Means over the eight single markers were calculated after averaging directions per seed and marker. "
            f"The largest absolute family change from epoch 7 to 10 is {mean_from_seven:.4f}."
        ),
        "min8": (
            "Minima over the eight single markers were calculated after averaging directions per seed and marker. "
            f"From epoch 8 to 10, {min_late.idxmin()} changes by {min_late.min():+.4f} and "
            f"{min_late.idxmax()} by {min_late.max():+.4f}. "
            f"The project goal records a single-seed s.d. of {min8_seed_sd:.4f} for the minimum-marker score."
        ),
        "CD19": (
            "CD19 Pearson r, averaged over both directions per seed. "
            f"From epoch 8 to 10, {cd19_late.idxmin()} changes by {cd19_late.min():+.4f} and "
            f"{cd19_late.idxmax()} by {cd19_late.max():+.4f}."
        ),
        "HLA-DR": (
            "HLA-DR Pearson r, averaged over both directions per seed. "
            f"Changes from epoch 8 to 10 range from {hladr_late.min():+.4f} to {hladr_late.max():+.4f}."
        ),
        "CD56": (
            "CD56 Pearson r, averaged over both directions per seed. From epoch 8 to 10 the family mean changes "
            f"range from {cd56_late.min():+.4f} to {cd56_late.max():+.4f}. Seeds with a decline are {decline_counts}. "
            f"These mean changes are smaller in magnitude than the historical CD56 single-seed s.d. of {cd56_seed_sd:.4f}. "
            f"GOAL.md records a single-seed s.d. of {min8_seed_sd:.4f} for the minimum-marker score."
        ),
    }

    def render(keys, name, number, title, arrangement):
        def build():
            fig, axes = pfig.figure(1, len(keys), height_mm=82, slide_mm="full")
            for i, (ax, key) in enumerate(zip(axes, keys, strict=True)):
                for family in FAMILIES:
                    values = matrix[key][family]
                    pfig.seed_curves(ax, values.columns, values.to_numpy(), FAMILY_COLOURS[family],
                                     label=family, band="minmax", band_style="lines")
                label = ylabels.get(key, f"{key} Pearson r")
                ylim = (0.32, 0.78) if key == "mean8" else (0, 0.68)
                ax.set(xlabel="Fine-tuning epoch", ylabel=label, xticks=(1, 2, 4, 6, 8, 10), xlim=(1, 10), ylim=ylim)
                if i == 0:
                    legend(ax, loc="upper left", ncols=2, columnspacing=0.85)
            return fig

        captions = [notes[k] for k in keys]
        captions[0] += (
            " Across panels, solid lines are seed means and dashed lines are the seed minima and maxima. ConvNeXt-L has "
            "eight seeds and the other families have two seeds each. ResNet-50 uses v9 log labels, and the other families use v10. "
            "The epoch-10 checkpoint supplies the final score. Intermediate held-out scores are diagnostic."
        )
        deliver(out, name, number, build, ("training_epochs",), title,
                "The per-epoch result.json log supplied observed r and counts. scripts/train_lf.py:1177–1182 saves "
                "predictions at the last epoch and scripts/train_lf.py:1219 serialises log[-1] as final. "
                "All selected runs used ten epochs and had final equal to the last log entry. The v10 final metrics matched the saved predictions.",
                {"epochs": "1–10", "directions": DIRECTION_NOTE, "seed spread": "Minimum and maximum, unsmoothed",
                 "labels": "Native log truth, v9 for n048 ResNet-50 and v10 for other families",
                 "seed variability reference": ".agent-research/notebook/GOAL.md:9–10, across ConvNeXt-L plain seeds"},
                [(text, "Epoch curves retain temporal order and dashed edges expose seed spread without occluding the means.")
                 for text in captions], arrangement)

    render(("mean8", "min8"), "training_dynamics", "S4",
           f"Family means across eight markers are nearly flat from epoch 8 to 10, with absolute changes up to {mean_late:.4f}.",
           "Mean correlation summarises overall performance. Minimum correlation tracks the weakest marker per seed.")
    render(KEY, "training_dynamics_markers", "S5",
           f"CD56 seed means plateau after epoch 8, with family changes of {cd56_late.min():+.4f} to {cd56_late.max():+.4f}.",
           "The three marker trajectories share a vertical scale so late changes can be compared directly.")


def celltype(out):
    r, eta = read("celltype_correlation"), read("celltype_variance").set_index("target").loc[list(POOLED)]
    comparison = {g: r.loc[r.group.eq(g)].set_index("target").loc[list(POOLED)] for g in CLASSES}
    colors = colour_map(CLASSES, baseline=("All",), primary="Lymphocyte")
    variance_colors = colour_map(("Measured", "Predicted"), baseline=("Measured",), primary="Predicted")
    ticks = [f"Pooled\n{m}" for m in POOLED]
    within_max = r.query("target == 'CD16' and group != 'All'").r.max()
    all_cd16 = r.query("target == 'CD16' and group == 'All'").r.item()

    def build():
        fig, (a, b) = pfig.figure(2, 1, height_mm=144, slide_mm="full")
        grouped(a, ticks, CLASSES, {k: v.r.to_numpy() for k, v in comparison.items()}, colors,
                reason="One correlation per gate and readout. Whiskers quantify field-sampling uncertainty.",
                intervals={k: (v.lo, v.hi) for k, v in comparison.items()})
        a.set(ylabel="Pearson r", ylim=(-0.13, 1.12))
        legend(a, loc="upper center", ncols=4)
        grouped(b, ticks, ("Measured", "Predicted"), {"Measured": eta.measured, "Predicted": eta.predicted}, variance_colors,
                reason="Each bar is one variance fraction over the same gated cells.")
        b.set(ylabel="Class variance share (η²)", ylim=(0, 1.14), yticks=(0, 0.25, 0.5, 0.75, 1))
        legend(b, loc="upper center", ncols=2)
        return fig

    deliver(out, "celltype_within", "S6", build,
            ("celltype_coverage", "celltype_correlation", "celltype_variance", "e12_members"),
            f"Pooled CD16 correlation is {all_cd16:.2f} across cells and at most {within_max:.2f} within gate classes.",
            E12_METHOD + " The draw-0 all-antibody slide provides the three common-11 pooled readouts and the author gate labels. "
            "No held-out draw-0 cell pairs a single marker with an observed gate. Draw 1 has no recorded class gates.",
            {"direction": "b10 only, train draw 1 and test draw 0 split 2", "gate codes": dict(enumerate(CLASSES[1:])),
             "bootstrap": f"{BOOT:,} field draws with replacement per target and stratum, percentile 95% intervals, seed {SEED}",
             "variance definition": "Between-class sum of squares divided by total sum of squares on the same gated cells",
             "label QC source": ".agent-research/notebook/KNOWLEDGE.md:48 (K019, N023)"},
            [("Correlations for the three pooled fluorescence readouts. Bars show all labelled cells for each readout "
              "(n = 1,191 cells across 252 fields) or one gated class. Lymphocytes, granulocytes and monocytes contribute "
              "371, 544 and 176 cells across 180, 222 and 113 fields, respectively. Whiskers are field-bootstrap 95% intervals. "
              "Single-marker measurements have no overlap with class labels. "
              "Pooled CD123/HLA-DR/CD14 is omitted because its draw-1 all-antibody labels failed quality control and were masked.",
              "Grouped estimates align the within-class results with the overall results. A single bar per readout would hide class differences."),
             ("Share of measured and predicted variance explained by the three gates, using the same n = 1,091 gated cells "
              "for both quantities. Each bar is a single estimate without s.d. whiskers. CD45 and CD16 refer to the readouts "
              "on the pooled all-antibody slide.",
              "Paired bars show measured and modelled class separation. Class-specific variance shares would obscure their combined contribution.")],
            "Within-class correlations quantify agreement within each gate. Variance shares quantify how much signal the gates separate.")


def uncertainty(out):
    u = read("uncertainty")
    fields = read("field_coverage")
    coverage = dict(zip(DRAW_LABELS.values(),
                        [u.loc[u.direction == d].set_index("marker").loc[list(MARKERS)] for d in DRAWS],
                        strict=True))
    widest = u.loc[(u.hi - u.lo).idxmax()]
    cd16 = u.query("direction == 'b10' and marker == 'CD16'").iloc[0]
    largest = u.loc[u.mean_residual.abs().idxmax()]
    span = 1.08 * max(u.residual_hi.abs().max(), u.residual_lo.abs().max())

    def build():
        fig, (a, b) = pfig.figure(2, 1, height_mm=134, slide_mm="full")
        grouped(a, MARKERS, tuple(coverage), {d: v.r for d, v in coverage.items()}, DRAW_COLOURS,
                reason="Each bar is one ensemble correlation. Whiskers use field-bootstrap percentile intervals.",
                intervals={d: (v.lo, v.hi) for d, v in coverage.items()})
        a.set(ylabel="Pearson r", ylim=(0, 1.10))
        legend(a, loc="upper center", ncols=2)
        grouped(b, MARKERS, tuple(coverage), {d: v.mean_residual for d, v in coverage.items()}, DRAW_COLOURS,
                reason="Each bar is one ensemble mean residual. Whiskers use field-bootstrap percentile intervals.",
                intervals={d: (v.residual_lo, v.residual_hi) for d, v in coverage.items()})
        pfig.threshold(b, y=0)
        b.set(ylabel="Mean residual (v10 units)", ylim=(-span, span))
        return fig

    deliver(out, "uncertainty", "S7", build, ("uncertainty", "field_coverage", "e12_members"),
            f"{widest.marker} has the widest correlation interval and {largest.marker} the largest absolute mean residual.",
            E12_METHOD + " Fields were keyed by slide and field IDs. Each replicate sampled as many fields as originally "
            "observed, with replacement. Each sampled field contributed all its labelled cells each time it was drawn. "
            "Correlation and the cell-weighted mean residual used the same field draws.",
            {"bootstrap": f"{BOOT:,} resamples per direction and marker, percentile 95% intervals, seed {SEED}",
             "field eligibility": "At least one finite labelled cell for the marker",
             "residual sign": "Prediction minus measurement, positive denotes overprediction", "directions": DIRECTION_NOTE},
            [(f"Bars show E12 Pearson correlation over labelled test cells. Whiskers show field-bootstrap 95% intervals. "
              f"Each resample draws {u.n_fields.min()}–{u.n_fields.max()} fields, depending on marker and draw. "
              f"The median is {fields.n.median():g} labelled cells per field across marker and draw pairs "
              f"({u.median_cells_per_field.min():g}–{u.median_cells_per_field.max():g} for individual pairs). "
              f"In draw 0, the interval spans {widest.lo:.2f}–{widest.hi:.2f} for {widest.marker} (n = {widest.n:,} cells) "
              f"and {cd16.lo:.2f}–{cd16.hi:.2f} for CD16 (n = {cd16.n:,} cells). "
              "For both panels, fields are resampled within the single labelled slide per marker and draw. "
              "The intervals therefore exclude slide-to-slide and batch variation.",
              "Directional bars and field-bootstrap intervals preserve asymmetric uncertainty by marker."),
             (f"Bars show mean prediction minus measurement in marker-specific v10 asinh intensity units. "
              f"Whiskers are field-bootstrap 95% intervals. The dashed line marks zero residual. The largest absolute mean "
              f"residual is {largest.mean_residual:+.2f} for {largest.marker} in test draw {DRAWS[largest.direction]}. "
              f"Each bar uses n = {u.n.min():,}–{u.n.max():,} labelled cells, depending on marker and draw.",
              "Grouped bars show both bias and interval endpoints for each marker and draw. A slide-by-marker heatmap would be sparse.")],
            "Correlation measures agreement in variation. The residual panel shows signed bias for the same cells.")


def calibration(out):
    scores = read("calibration")
    curves = read("calibration_deciles")
    values = {DRAW_LABELS[d]: scores.loc[scores.direction.eq(d)].set_index("marker").loc[list(MARKERS)] for d in DRAWS}

    def metrics_build():
        fig, axes = pfig.figure(2, 1, height_mm=132, slide_mm="full")
        for ax, key, label in zip(axes, ("slope", "sd_ratio"), ("OLS slope", "Predicted / measured s.d."), strict=True):
            grouped(ax, MARKERS, tuple(values), {d: v[key] for d, v in values.items()}, DRAW_COLOURS,
                    reason="There is one fitted summary per marker and direction.")
            pfig.threshold(ax, y=1)
            ax.set(ylabel=label, ylim=(0, 1.18), yticks=(0, 0.25, 0.5, 0.75, 1))
        legend(axes[0], loc="upper center", ncols=2)
        return fig

    deliver(out, "calibration", "S8", metrics_build, ("calibration", "e12_members"),
            "E12 predictions have lower variance than measurements for all eight markers in both test draws.",
            E12_METHOD + " Ordinary least squares includes an intercept and uses predictions as the response. "
            "The standard-deviation ratio uses the same labelled cells for its numerator and denominator.",
            {"directions": DIRECTION_NOTE, "units": "Both metrics are unitless", "reference": "Dashed line at 1"},
            [(f"Ordinary least-squares slope of predicted on measured marker values over labelled test cells. "
              f"Slopes span {scores.slope.min():.2f}–{scores.slope.max():.2f}, with n = {scores.n.min():,}–{scores.n.max():,} "
              "cells per bar. Each bar is one fitted estimate without s.d. whiskers. The dashed line marks unit slope.",
              "Grouped bars support comparisons of fitted response across directions on a common scale."),
             (f"Standard deviation of predictions divided by the standard deviation of measurements. Ratios span "
              f"{scores.sd_ratio.min():.2f}–{scores.sd_ratio.max():.2f} across n = {scores.n.min():,}–{scores.n.max():,} cells per marker and direction.",
              "A slope also depends on correlation. The paired scale ratio directly measures the spread of predictions.")],
            "Slope quantifies the fitted response to measured values. The spread ratio quantifies compression independently of a regression fit.")

    def decile_build():
        fig, axes = pfig.figure(1, 3, height_mm=84, slide_mm="full")
        for i, (ax, m) in enumerate(zip(axes, CAL, strict=True)):
            sub = curves.loc[curves.marker.eq(m)]
            lo = min(sub.mean_predicted.min(), sub.measured_lo.min())
            hi = max(sub.mean_predicted.max(), sub.measured_hi.max())
            margin = 0.06 * (hi - lo)
            limits = (lo - margin, hi + margin)
            ax.plot(limits, limits, color="black", linestyle=(0, (3, 2)), lw=0.6 * pfig.K, zorder=1)
            for d in DRAWS:
                v = sub.loc[sub.direction.eq(d)].sort_values("decile")
                label = DRAW_LABELS[d]
                err = np.vstack([v.mean_measured - v.measured_lo, v.measured_hi - v.mean_measured])
                ring_line(ax, v.mean_predicted, v.mean_measured, DRAW_COLOURS[label], label=label, err=err)
            ax.set(xlabel=f"Predicted {m} (v10)", ylabel="Measured mean (v10)" if i == 0 else None,
                   xlim=limits, ylim=limits, aspect="equal")
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
        legend(axes[0], loc="upper left")
        return fig

    cd19 = curves.query("marker == 'CD19' and decile == 10").set_index("direction")
    draw0, draw1 = (cd19.loc[d] for d in DRAWS)
    deliver(out, "calibration_deciles", "S9", decile_build, ("calibration_deciles", "e12_members"),
            "Top-decile CD19 residual intervals span zero in both test draws.",
            E12_METHOD + " Within each marker and direction, empirical prediction quantiles defined ten bins. "
            "Tied predictions stayed together and empty bins would be omitted. Within each bin, bootstrap replicates "
            "resampled as many fields as originally observed, with replacement. Bin membership was held fixed.",
            {"markers": CAL, "bins": "10 predicted quantile bins per marker and direction", "directions": DIRECTION_NOTE,
             "dashed line": "Equality in v10 marker-specific asinh intensity units",
             "intervals": f"{BOOT:,} within-bin field resamples per estimate, percentile 95% intervals, seed {SEED}"},
            [(f"CD16. Rings show the mean measured and predicted values in each predicted decile. The dashed line shows equality. "
              f"In all panels, vertical whiskers are 95% percentile bootstrap intervals for the mean measured value. "
              f"Each of {BOOT:,} resamples draws fields within the bin, keeping cells from the same field together. "
              f"The bins contain {curves.n.min()}–{curves.n.max()} labelled cells across {curves.n_fields.min()}–{curves.n_fields.max()} fields each.",
              "A decile curve exposes response across prediction levels. A fitted straight line would obscure changes in calibration."),
             ("HLA-DR. Bin means and the identity line share an equal aspect ratio.",
              "Putting the bin means on the original scale preserves directional shifts and deviations from equality."),
             (f"CD19. In the highest predicted decile, the mean paired residual (prediction minus measurement) is "
              f"{draw0.mean_residual:+.2f} v10 units in draw 0 ({int(draw0.n_fields)} fields, residual 95% interval "
              f"{draw0.residual_lo:.3f} to {draw0.residual_hi:.3f}) and {draw1.mean_residual:+.2f} in draw 1 "
              f"({int(draw1.n_fields)} fields, {draw1.residual_lo:.3f} to {draw1.residual_hi:.3f}). "
              "These residual intervals use the same field draws and are reported separately from the measured-mean whiskers.",
              "The decile plot keeps the upper tail visible while pooling enough observations to report bin averages.")],
            "The selected markers match N138’s per-cell density plots and use the same calibration encoding.")


def labels(out):
    counts, frac, student = read("label_counts"), read("label_fraction"), read("label_student")
    stats = read("label_counts_spearman").iloc[0]
    order = ["Control", "Pseudo-label student"]
    groups = [student.query("group == @key").sort_values("seed").common11.to_numpy() for key in order]
    save("label_student_test", stats_records("c", order, groups, "label_student", "common11 matched on seed", paired=True))
    colors = colour_map(order, baseline=("Control",), primary="Pseudo-label student")
    frac_metrics = ("Common-11", "Four weak markers")
    frac_colors = colour_map(frac_metrics)
    delta = (groups[1] - groups[0]).mean()

    def build():
        fig, (a, b, c) = pfig.figure(1, 3, height_mm=89, slide_mm="full", width_ratios=(1.1, 1, 0.88))
        pfig.scatter(a, counts.n_train, counts.r, "black", corr="spearman", s=15 * pfig.K**2)
        pfig.log_axis(a, axis="x")
        a.set(xlabel="Training labels", ylabel="E14-wcls0 Pearson r")
        for metric in frac_metrics:
            rows = frac.loc[frac.metric.eq(metric)]
            ring_line(b, rows.fraction, rows.r, frac_colors[metric], label=metric)
        b.set(xlabel="Training labels (%)", ylabel="Legacy v5 Pearson r", xticks=(25, 50, 100), ylim=(0.28, 0.72))
        legend(b, loc="center right")
        pfig.bar(c, groups, [colors[g] for g in order], names=["Control", "Student"])
        c.set(ylabel="Legacy v10 common-11 r", ylim=(0, 0.82))
        pfig.stats_vs_ref(c, "Control", paired=True)
        return fig

    deliver(out, "labels", "S10", build, ("label_counts", "label_counts_spearman", "label_fraction", "label_student", "label_student_test"),
            f"Training label count has Spearman ρ = {stats.rho:.2f} across markers, while the label-fraction run improves with more labels.",
            "N138 supplied source-draw label counts and N136 supplied E14-wcls0 directional marker correlations. "
            "N040 reported the label fraction intervention on v5 labels. N099 and N108 reported the v10 ResNet-50 pseudo-label comparison.",
            {"observational sample": "8 single markers × 2 directions", "fraction series": "25%, 50%, 100% in N040",
             "weak markers": "CD19, CD56, CD123 and HLA-DR", "student comparison": "N099/N108, paired ResNet-50 seeds 0 and 1"},
            [(f"Each point is a marker and direction. The x axis is logarithmic and counts labels in the source draw. "
              f"Spearman ρ = {stats.rho:.2f}, nominal two-sided P = {stats.p:.3f}, n = {int(stats.n)}. Points share markers "
              "and draw directions, so the association is descriptive.",
              "A logarithmic scatter preserves the observed label-count range. Grouping by abundance would conceal individual markers."),
             ("Label-fraction series on the legacy v5 metric. Each point averages two directions over 11 common targets "
              "or the four prespecified weak single markers. Each fraction uses one recipe per direction.",
              "Connected fraction means show changes across ordered training budgets. Standalone bars would obscure the increments."),
             (f"Legacy v10 common-11 scores for control and pseudo-label student. Bars are means, rings denote the two "
              f"matched seeds and whiskers denote s.d. The mean paired gain is {delta:.3f}. A two-sided paired t test "
              "used n = 2 seed pairs and a single unadjusted comparison. " + STAR_KEY,
              "Bars with rings show the two scores per group. A distribution summary would imply more seed replication.")],
            "The panels distinguish cross-marker association, an intervention on the number of labels, and reuse of unlabelled training cells.")


def main():
    # Keep the default local despite the imported N138 parser's own N138 default.
    if "--out" not in sys.argv and not any(arg.startswith("--out=") for arg in sys.argv[1:]):
        sys.argv.extend(("--out", str(HERE / "figures")))
    out = output_dir(__doc__)
    if out != HERE / "figures":
        raise ValueError(f"N139 figure output must be {HERE / 'figures'}")
    for render in (ensemble, encoders, dynamics, celltype, uncertainty, calibration, labels):
        render(out)


if __name__ == "__main__":
    main()
