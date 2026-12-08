#!/usr/bin/env python3
"""Score the fixed N118 decision rule on both draws using saved N113 predictions."""
import argparse
import ast
from pathlib import Path

import n118_register as reg
from n118_extract import ARMS, PIXELS
import numpy as np
import pandas as pd
from scipy.stats import rankdata

N113 = (Path("/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results")
        / "N113-review-common-11-goal-after-6-flat-attem/n113_diag.py")
PRIMARY = [f"single:{marker}" for marker in reg.GOAL_PANELS if marker != "all"]
DELTA = .03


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


def score(args):
    index, target = reg.load_metadata(args.data, args.targets)
    with np.load(args.targets, allow_pickle=False) as archive:
        original = archive["Y"]
    with np.load(args.labels, allow_pickle=False) as archive:
        new = {key: archive[key] for key in
               ("rows", "Y", "mask", "geometry", "names", "arms", "pixels",
                "batch", "split", "slide", "fov")}
    rows = new["rows"]
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows)
            or (rows < 0).any() or (rows >= len(index)).any() or (np.diff(rows) <= 0).any()):
        raise ValueError("Label rows must be sorted unique global indices")
    if (not np.array_equal(new["names"], target["names"]) or tuple(new["arms"]) != ARMS
            or tuple(new["pixels"]) != PIXELS or any(
                not np.array_equal(new[c], target[c][rows]) for c in ("batch", "split", "slide", "fov"))
            or new["Y"].shape != (len(rows), 2, 3, len(target["names"]))
            or new["mask"].shape != target["mask"][rows].shape):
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
    surface = reg.read_surface(args.data, [reg.gate_column(m, b)
                                           for m in reg.GOAL_PANELS if m != "all"
                                           for b in np.unique(target["batch"])], len(index))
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
                f = target["fov"][r]
                old = original[r, j]
                prediction = ensemble[pair, j]
                y_reg, y_control = full[loc[pair], :, j].T
                if not all(np.isfinite(v).all() for v in (old, prediction, y_reg, y_control)):
                    raise ValueError("Nonfinite signal reached a QC comparison")
                legacy, improved, control = [pearson(prediction, y) for y in (old, y_reg, y_control)]
                fv_old, fv_new, fv_control = [fov_share(y, f) for y in (old, y_reg, y_control)]
                finite = bool(np.isfinite([legacy, improved, control, fv_old, fv_new]).all())
                a = bool(finite and fv_new < fv_old)
                b = bool(finite and improved - legacy >= DELTA)
                c = bool(finite and control - legacy < DELTA)
                primary = name in PRIMARY and section == "draw"
                common = dict(direction=direction, batch=batch, target=name, scope=section)
                metrics.append(dict(**common, primary=primary, evaluable=finite,
                                    n_v10=int(v10.sum()), n_paired=len(r), n_fov=len(np.unique(f)),
                                    r_v10_all=pearson(ensemble[v10, j], original[g[v10], j]),
                                    r_v10=legacy, r_registered=improved, r_reversed=control,
                                    delta_r=improved - legacy, delta_r_reversed=control - legacy,
                                    fov_v10=fv_old, fov_registered=fv_new, fov_reversed=fv_control,
                                    pass_a=a if primary else None, pass_b=b if primary else None,
                                    pass_c=c if primary else None,
                                    pass_abc=a and b and c if primary else None))
                for arm, channel in enumerate(ARMS):
                    halves = new["Y"][loc[pair], arm, 1:, j]
                    r_half = pearson(halves[:, 0], halves[:, 1])
                    reliability.append(dict(**common, arm=channel, n=len(r), pearson=r_half,
                                            spearman_brown=2 * r_half / (1 + r_half)
                                            if r_half > -1 else np.nan))
                if gate is not None:
                    pair_lym = pair & lym
                    for y, label in ((original[g, j], "v10"),
                                     (full[loc, 0, j], "registered"), (full[loc, 1, j], "reversed")):
                        comparisons.append(dict(**common, label=label, population=gate,
                                                n_predicted_lymphocytes=int(pair_lym.sum()),
                                                **separation(y, pair_lym & positive, pair_lym & negative)))
    metrics = pd.DataFrame(metrics)
    decisions = []
    primary = metrics[metrics.primary]
    for name in PRIMARY:
        test = primary[primary.target == name]
        if len(test) != 2 or set(test.batch) != {0, 1}:
            raise ValueError(f"Missing draw/marker comparison for {name}")
        both = bool(test.pass_abc.all())
        possibly = bool((test.pass_abc | ~test.evaluable).all())
        decisions.append(dict(target=name, draw0_pass=bool(test.loc[test.batch == 0, "pass_abc"].iloc[0]),
                              draw1_pass=bool(test.loc[test.batch == 1, "pass_abc"].iloc[0]),
                              passes_both_draws=both, could_pass_if_missing=possibly))
    decisions = pd.DataFrame(decisions)
    n = int(decisions.passes_both_draws.sum())
    upper = int(decisions.could_pass_if_missing.sum())
    verdict = "BETTER_ALIGNED" if n >= 3 else "NOT_MET" if upper < 3 else "INCONCLUSIVE"
    decisions["n_passing_both"] = n
    decisions["required"] = 3
    decisions["verdict"] = verdict
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("metrics", metrics), ("reliability", pd.DataFrame(reliability)),
                        ("separation", pd.DataFrame(comparisons)), ("decision", decisions),
                        ("coverage", coverage)):
        frame.to_csv(args.out / f"qc_{name}.csv", index=False)
    print(primary[["direction", "target", "n_paired", "r_v10", "r_registered", "r_reversed",
                   "fov_v10", "fov_registered", "pass_abc"]].to_string(index=False), flush=True)
    print(f"N118 {verdict}: {n}/4 markers pass in both draws; requires 3/4", flush=True)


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
