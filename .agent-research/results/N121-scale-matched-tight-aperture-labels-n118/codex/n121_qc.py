#!/usr/bin/env python3
"""Score the fixed N121 decision rule on both draws using saved N113 predictions."""
import argparse
import ast
from pathlib import Path

import n121_register as reg
from n121_extract import ARMS, COFACTORS, PIXELS
import numpy as np
import pandas as pd
from scipy.stats import rankdata

N113 = (Path("/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results")
        / "N113-review-common-11-goal-after-6-flat-attem/n113_diag.py")
PRIMARY = [f"single:{marker}" for marker in reg.GOAL_PANELS if marker != "all"]
AUROC_TOLERANCE = .02
MIN_RELIABILITY = .80
LABELS = ("v10", *ARMS)


def frozen_predictions(path, target):
    """Reuse the N113 member recipes without running its output-producing diagnostics."""
    source = ast.parse(path.read_text(), filename=str(path))
    loop = next(node for node in source.body if isinstance(node, ast.For))
    start = source.body[:source.body.index(loop)]
    # This import belongs to N113's FOV bootstrap, which QC does not run.
    setup = [node for node in start if node.lineno != 7]
    member_builder = []
    for node in loop.body:
        member_builder.append(node)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "sets"
                                                for t in node.targets):
            break
    else:
        raise ValueError(f"No ensemble member recipe found in {path}")
    ns = {"__file__": str(path)}
    exec(compile(ast.Module(setup, []), str(path), "exec"), ns)
    if list(target["names"]) != ns["names"]:
        raise ValueError("Frozen N113 and label target orders differ")
    load = ns["L"]
    seen = {}

    def checked_load(run, direction):
        with load(run, direction) as archive:
            prediction, rows = archive["P"], archive["G"]
        if direction not in seen:
            seen[direction] = rows
        if not (np.array_equal(seen[direction], rows)
                and prediction.shape == (len(rows), len(target["names"]))
                and np.isfinite(prediction).all()):
            raise ValueError(f"Inconsistent frozen rows or predictions for {run} {direction}")
        return {"P": prediction, "G": rows}

    ns["L"] = checked_load
    ns["members"].__globals__["L"] = checked_load
    recipe = compile(ast.Module(member_builder, []), str(path), "exec")
    for direction, batch in ns["EX"].items():
        ns["d"] = direction
        exec(recipe, ns)
        components, rows = ns["sets"]["all19"], ns["G"]
        expected = np.flatnonzero((target["batch"] == batch) & (target["split"] == 2) & (target["hist_row"] < 0))
        if len(components) != 19 or not np.array_equal(np.sort(rows), expected):
            raise ValueError(f"{direction} members do not cover the complete frozen GOAL draw")
        yield direction, batch, rows, np.mean(components, axis=0)


def pearson(a, b):
    if len(a) < 2:
        return np.nan
    a, b = a.astype(float), b.astype(float)
    a -= a.mean()
    b -= b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a @ b) / denom) if denom else np.nan


def centered_by_field(values, inverse, count):
    mean = np.bincount(inverse, weights=values) / count
    return values - mean[inverse]


def ensemble_metrics(prediction, labels, fields):
    """Reuse the N118 within-FOV convention: center raw values or pooled ranks."""
    _, inverse, count = np.unique(fields, return_inverse=True, return_counts=True)
    metrics = {}
    for stat, x, ys in (
        ("r", prediction, labels),
        ("spearman", rankdata(prediction), [rankdata(y) for y in labels]),
    ):
        x_within = centered_by_field(x, inverse, count)
        for label, y in zip(LABELS, ys):
            metrics[f"{stat}_{label}"] = pearson(x, y)
            metrics[f"within_fov_{stat}_{label}"] = pearson(
                x_within, centered_by_field(y, inverse, count))
    return metrics


def fov_share(y, field):
    """Weighted between-field sum of squares divided by total cell sum of squares."""
    if len(y) < 2:
        return np.nan
    _, inv, count = np.unique(field, return_inverse=True, return_counts=True)
    y = y.astype(float) - y.mean(dtype=np.float64)
    total = y @ y
    between = np.sum(np.bincount(inv, weights=y)**2 / count)
    return float(between / total) if total else np.nan


def separation(y, positive, negative):
    a, b = y[positive], y[negative]
    if not len(a) or not len(b):
        return dict(n_positive=len(a), n_negative=len(b), auroc=np.nan, mean_difference=np.nan,
                    d_prime=np.nan)
    ranks = rankdata(np.concatenate([a, b]))
    auc = (ranks[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
    delta = a.mean(dtype=np.float64) - b.mean(dtype=np.float64)
    denom = np.sqrt((a.var(dtype=np.float64) + b.var(dtype=np.float64)) / 2)
    return dict(n_positive=len(a), n_negative=len(b), auroc=auc, mean_difference=delta,
                d_prime=delta / denom if denom > 0 else np.nan)


def population(name, rows, batch, target, original, surface):
    if name.startswith("single:"):
        marker = name.split(":")[1]
        gates = surface[reg.gate_column(marker, batch)].eq(True).to_numpy()[rows]
        return gates, ~gates, "author_example_gate_vs_unselected"
    # The all-antibody slides lack per-marker example gates. Use fixed reference
    # extremes defined on clean split 0; this is a v10-relative proxy.
    j = list(target["names"]).index(name)
    ref = reg.train_mask(target) & (target["batch"] == batch) & target["mask"][:, j]
    low, high = np.percentile(original[ref, j], [50, 90])
    y = original[rows, j]
    return y > high, y <= low, "v10_above_clean_split0_p90_vs_at_or_below_p50"


def bright_ratio(common, bright, numerator, denominator, measurement, reference, **extra):
    valid = bright & np.isfinite(numerator) & np.isfinite(denominator) & (denominator != 0)
    ratio = numerator[valid].astype(float) / denominator[valid]
    q05, q25, q50, q75, q95 = np.quantile(ratio, [.05, .25, .50, .75, .95]) if len(ratio) else [np.nan] * 5
    return dict(**common, measurement=measurement, reference=reference, **extra,
                n_bright=int(bright.sum()), n_ratio=len(ratio),
                n_reference_positive=int((valid & (denominator > 0)).sum()),
                q05=q05, q25=q25, q50=q50, q75=q75, q95=q95)


def unit_checks(args, new, target, original_asinh, goal, position, surface):
    normalization = pd.read_csv(args.labels.parent / "normalization.csv")
    v3 = normalization[normalization.step == "v3"].set_index(["target", "batch"], verify_integrity=True)
    spectra = pd.read_csv(args.labels.parent / "spectra.csv").set_index(
        ["spectrum", "batch"], verify_integrity=True)
    units, ratios = [], []
    for name in PRIMARY:
        marker = name.split(":")[1]
        j = list(target["names"]).index(name)
        unmixed_column = f"{marker}_single_antibody_model_unmixed"
        for batch in np.unique(target["batch"]):
            g = goal[(target["batch"][goal] == batch) & target["mask"][goal, j]]
            loc = position[g]
            paired = new["mask"][loc, j]
            g, loc = g[paired], loc[paired]
            old = surface[unmixed_column].to_numpy()[g]
            fit = v3.loc[name, batch]
            cofactor = COFACTORS[marker]
            if fit.cofactor != cofactor or fit.offset != 0:
                raise ValueError(f"Unexpected single-marker cofactor or offset for {name} draw {batch}")
            amplitude = np.maximum(new["registered_full_unmixed"][loc, j], fit.floor)
            if not (np.isfinite(old).all() and np.isfinite(amplitude).all()
                    and np.allclose(np.arcsinh(old / cofactor), original_asinh[g, j])):
                raise ValueError(f"Cannot reproduce pre-asinh v10 inputs for {name} draw {batch}")
            common = dict(batch=batch, target=name)
            units.append(dict(**common, cofactor=cofactor, n_paired=len(g),
                              frac_v10_lt1=np.mean(np.abs(old / cofactor) < 1),
                              frac_registered_lt1=np.mean(np.abs(amplitude / cofactor) < 1)))
            gate = surface[reg.gate_column(marker, batch)].eq(True).to_numpy()[g]
            cutoff = np.median(old[gate]) if gate.any() else np.nan
            bright = gate & (old >= cutoff)
            ratios.append(bright_ratio(common, bright, amplitude, old, "unmixed_pre_asinh",
                                       unmixed_column, channel=None, dominant_channel=False,
                                       bright_cutoff_v10_unmixed=cutoff))
            dominant = spectra.loc[(marker, batch), list(reg.CHANNELS)].idxmax()
            for ch, channel in enumerate(reg.CHANNELS):
                # The released shading_corrected column already subtracts LOWESS background.
                column = f"Fluor_{channel}_shading_corrected"
                ratios.append(bright_ratio(
                    common, bright, new["registered_full_signal"][loc, ch],
                    surface[column].to_numpy()[g], "registered_channel", column,
                    channel=channel, dominant_channel=channel == dominant,
                    bright_cutoff_v10_unmixed=cutoff))
    return pd.DataFrame(units), pd.DataFrame(ratios)


def score(args):
    index, target = reg.load_metadata(args.data, args.targets)
    with np.load(args.targets, allow_pickle=False) as archive:
        original, original_asinh = archive["Y"], archive["T"]
    with np.load(args.labels, allow_pickle=False) as archive:
        new = {key: archive[key] for key in
               ("rows", "Y", "mask", "geometry", "names", "arms", "pixels",
                "batch", "split", "slide", "fov",
                "registered_full_signal", "registered_full_unmixed")}
    rows = new["rows"]
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows)
            or (rows < 0).any() or (rows >= len(index)).any() or (np.diff(rows) <= 0).any()):
        raise ValueError("Label rows must be sorted unique global indices")
    if (not np.array_equal(new["names"], target["names"]) or tuple(new["arms"]) != ARMS
            or tuple(new["pixels"]) != PIXELS or any(
                not np.array_equal(new[c], target[c][rows]) for c in ("batch", "split", "slide", "fov"))
            or new["Y"].shape != (len(rows), 2, 3, len(target["names"]))
            or new["mask"].shape != target["mask"][rows].shape
            or new["registered_full_signal"].shape != (len(rows), len(reg.CHANNELS))
            or new["registered_full_unmixed"].shape != new["mask"].shape):
        raise ValueError("Label metadata or array dimensions differ from v10")
    if np.any(new["mask"] & ~target["mask"][rows]):
        raise ValueError("New label includes a row/target masked in v10")
    goal = np.flatnonzero((target["split"] == 2) & index.antibodies.isin(reg.GOAL_PANELS))
    if not np.isin(goal, rows).all():
        raise ValueError("New labels do not contain all requested GOAL rows")
    full = new["Y"][:, :, 0]
    valid_rows = new["geometry"][:, 0] == 0
    position = np.full(len(index), -1, dtype=np.intp)
    position[rows] = np.arange(len(rows))
    coverage = pd.DataFrame(dict(batch=target["batch"][goal], slide=index.data_path.to_numpy()[goal],
                                 status=new["geometry"][position[goal], 0],
                                 area=new["geometry"][position[goal], 1],
                                 annulus=new["geometry"][position[goal], 2]))
    coverage = coverage.groupby(["batch", "slide", "status"], as_index=False).agg(
        n=("status", "size"), area_median=("area", "median"), annulus_median=("annulus", "median"))
    markers = tuple(name.split(":")[1] for name in PRIMARY)
    surface = reg.read_surface(
        args.data,
        [reg.gate_column(m, b) for m in markers for b in np.unique(target["batch"])]
        + [f"{m}_single_antibody_model_unmixed" for m in markers]
        + [f"Fluor_{ch}_shading_corrected" for ch in reg.CHANNELS],
        len(index))
    units, ratios = unit_checks(args, new, target, original_asinh, goal, position, surface)
    _, fields = np.unique(np.stack((target["slide"], target["fov"]), axis=1),
                          axis=0, return_inverse=True)
    metrics, reliability, comparisons = [], [], []
    for direction, batch, predict_rows, ensemble in frozen_predictions(args.n113, target):
        keep = np.isin(predict_rows, goal)
        g, ensemble = predict_rows[keep], ensemble[keep]
        loc = position[g]
        proxy = [list(target["names"]).index(name) for name in
                 ("grp:CD3/CD19/CD56", "grp:CD16", "single:CD14")]
        lym = ensemble[:, proxy].argmax(axis=1) == 0
        for j, name in enumerate(target["names"]):
            relevant = ((index.antibodies.to_numpy()[g] == "all") if name.startswith("grp:")
                        else (index.antibodies.to_numpy()[g] != "all") if name == "autofl"
                        else (index.antibodies.to_numpy()[g] == name.split(":")[1]))
            if not relevant.any():
                continue
            scope = [("draw", np.ones(len(g), bool))]
            scope.extend((target["slide_names"][s], target["slide"][g] == s)
                         for s in np.unique(target["slide"][g[relevant]]))
            positive = negative = gate = None
            if name != "autofl" and (relevant & target["mask"][g, j]).any():
                positive, negative, gate = population(name, g, batch, target, original, surface)
            for section, in_scope in scope:
                v10 = relevant & in_scope & target["mask"][g, j]
                pair = v10 & valid_rows[loc] & new["mask"][loc, j]
                r = g[pair]
                f = fields[r]
                prediction = ensemble[pair, j]
                labels = (original[r, j], *full[loc[pair], :, j].T)
                if not all(np.isfinite(v).all() for v in (prediction, *labels)):
                    raise ValueError("Nonfinite signal reached a QC comparison")
                fov = [fov_share(y, f) for y in labels]
                primary = name in PRIMARY and section == "draw"
                common = dict(direction=direction, batch=batch, target=name, scope=section)
                half_reliability = {}
                for arm, channel in enumerate(ARMS):
                    halves = new["Y"][loc[pair], arm, 1:, j]
                    r_half = pearson(halves[:, 0], halves[:, 1])
                    sb = 2 * r_half / (1 + r_half) if r_half > -1 else np.nan
                    half_reliability[channel] = sb
                    reliability.append(dict(**common, arm=channel, n=len(r), pearson=r_half,
                                            spearman_brown=sb))
                auroc = dict.fromkeys(LABELS, np.nan)
                if gate is not None:
                    pair_lym = lym[pair]
                    for label, y in zip(LABELS, labels):
                        sep = separation(y, pair_lym & positive[pair], pair_lym & negative[pair])
                        auroc[label] = sep["auroc"]
                        comparisons.append(dict(**common, label=label, population=gate,
                                                n_predicted_lymphocytes=int(pair_lym.sum()), **sep))
                sb = half_reliability["registered"]
                a = np.isfinite(fov[:2]).all() and fov[1] <= fov[0]
                b = (np.isfinite([auroc["v10"], auroc["registered"]]).all()
                     and auroc["registered"] >= auroc["v10"] - AUROC_TOLERANCE)
                c = np.isfinite(sb) and sb >= MIN_RELIABILITY
                metrics.append(dict(
                    **common, primary=primary,
                    n_v10=int(v10.sum()), n_paired=len(r), n_fov=len(np.unique(f)),
                    r_v10_all=pearson(ensemble[v10, j], original[g[v10], j]),
                    **ensemble_metrics(prediction, labels, f),
                    fov_v10=fov[0], fov_registered=fov[1], fov_reversed=fov[2],
                    auroc_v10=auroc["v10"], auroc_registered=auroc["registered"],
                    auroc_reversed=auroc["reversed"], spearman_brown_registered=sb,
                    pass_a=a if primary else None, pass_b=b if primary else None,
                    pass_c=c if primary else None, pass_abc=a and b and c if primary else None))
    metrics = pd.DataFrame(metrics)
    decisions = []
    primary = metrics[metrics.primary]
    for name in PRIMARY:
        test = primary[primary.target == name]
        if len(test) != 2 or set(test.batch) != {0, 1}:
            raise ValueError(f"Missing draw/marker comparison for {name}")
        passes = test.set_index("batch").pass_abc
        decisions.append(dict(target=name, draw0_pass=bool(passes[0]), draw1_pass=bool(passes[1]),
                              passes_both_draws=bool(passes.all())))
    decisions = pd.DataFrame(decisions)
    n = int(decisions.passes_both_draws.sum())
    verdict = "BETTER_ALIGNED" if n >= 3 else "NOT_MET"
    decisions["n_passing_both"] = n
    decisions["required"] = 3
    decisions["verdict"] = verdict
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("metrics", metrics), ("reliability", pd.DataFrame(reliability)),
                        ("separation", pd.DataFrame(comparisons)), ("decision", decisions),
                        ("coverage", coverage), ("units", units), ("bright_ratios", ratios)):
        frame.to_csv(args.out / f"qc_{name}.csv", index=False)
    print(primary[["direction", "target", "n_paired", "fov_v10", "fov_registered",
                   "auroc_v10", "auroc_registered", "spearman_brown_registered",
                   "pass_a", "pass_b", "pass_c", "pass_abc"]].to_string(index=False), flush=True)
    print(f"N121 {verdict}: {n}/4 markers pass in both draws; requires 3/4", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=reg.DATA)
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n113", type=Path, default=N113)
    args = parser.parse_args()
    args.targets = args.targets or args.data / reg.TARGETS
    score(args)


if __name__ == "__main__":
    main()
