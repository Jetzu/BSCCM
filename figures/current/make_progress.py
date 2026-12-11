"""Render historical common-11 measurements and current eight-marker scores by notebook item."""

import re

import numpy as np
import pandas as pd

from common import (
    NOTEBOOK, ROOT, MARKERS, goal_targets, legend, output_dir, pfig, result, shades, source, table,
)

SINGLE = "Single model"
ENS = "Ensemble"
ATTEMPT = "attempt"
REFERENCE = "control/reference"
COMBINED_ENSEMBLE_TABLES = (
    ("N128", "BSCCM_n128_s2_scores.csv", "set"),
    ("N132", "BSCCM_n132_scores.csv", "set"),
    ("N134", "BSCCM_n134_scores.csv", "arm"),
    ("N136", "BSCCM_n136_scores.csv", "arm"),
)
OMITTED = {
    "N126": "estimated label ceilings",
    "N129": "no score table",
    "N133": "review of existing scores",
    "N137": "no score table",
}


def legacy_records():
    history = ROOT / "figures/overview/data/progress.csv"
    handoff = NOTEBOOK / "HANDOFF_2026-12-08.md"
    old = pd.read_csv(history)
    old["arm"] = old["kind"]
    old["source"] = [source(history, f"line {idx + 2}, value") for idx in old.index]
    old = old[["item", "n", "value", "era", "arm", "source"]]
    n110 = result("N110", "n110_scores.csv")
    n130 = result("N130", "n130_scores.csv")
    s110 = pd.read_csv(n110).set_index("set")
    s130 = pd.read_csv(n130).set_index("set")
    # Same-model re-scores from B2 precede the new models within their label era.
    extra = [
        ("N023", 23, 0.6343, "v5 labels", "Same-model re-score",
         source(handoff, "B2, N023 v5 re-base, best")),
        ("N051", 51, 0.6703, "v10 labels", "Same-model re-score",
         source(handoff, "B2, N051 v10 re-base, best")),
    ]
    for item, name, scores, file in (
        ("N103", "E10", s110, n110),
        ("N110", "E12 = E10 + L", s110, n110),
        ("N110", "E14 = E10 + L + B400", s110, n110),
        ("N130", "E14-wcls0", s130, n130),
    ):
        extra.append((item, int(item[1:]), scores.loc[name, "GOAL"], "v10 labels", name,
                      source(file, f"set={name}, GOAL")))
    for item, filename, key in COMBINED_ENSEMBLE_TABLES:
        file = result(item, filename)
        scores = pd.read_csv(file).set_index(key)
        name = scores.GOAL.idxmax()
        extra.append((item, int(item[1:]), scores.at[name, "GOAL"], "v10 labels", name,
                      source(file, f"{key}={name}, maximum GOAL")))
    data = pd.concat([pd.DataFrame(extra, columns=old.columns), old], ignore_index=True)
    data = data.sort_values("n", kind="stable").reset_index(drop=True)
    data["previous"] = data.groupby("era", sort=False).value.transform(lambda x: x.cummax().shift())
    data["sets_new_measured_max"] = data.previous.isna() | data.value.gt(data.previous)
    maxima = data.loc[data.sets_new_measured_max]
    data["x"] = data["n"].astype(float)
    data.loc[maxima.index, "x"] = progress_offsets(maxima, width=0.9)
    file = table("progress_legacy", data)
    return data.loc[data.sets_new_measured_max], file


def progress_offsets(data, width):
    by_item = data.groupby("item", sort=False)
    count = by_item["n"].transform("size")
    rank = by_item.cumcount()
    return data["n"] + width * (rank - (count - 1) / 2) / (count - 1).clip(lower=1)


def min8_attempts():
    n125 = result("N125", "e14_per_marker_r.csv")
    base = pd.read_csv(n125).set_index("target").loc[[f"single:{m}" for m in MARKERS], "mean"]
    rows = [("N125", 125, "E14", ENS, float(base.min()),
             source(n125, f"minimum mean over single:* ({base.idxmin()})"))]
    for item, filename, key, repeats in (
        ("N127", "n127_permarker_posthoc.csv", "set", ("E14",)),
        ("N128", "BSCCM_n128_s2_scores.csv", "set", ("E14", "E14-wcls0")),
        ("N130", "n130_per_marker.csv", "set", ("E14",)),
        ("N131", "n131_scores.csv", "set", ("E14-wcls0",)),
        ("N132", "BSCCM_n132_scores.csv", "set", ("E14", "E14-wcls0", "ctrl_cnxb4_s0", "ctrl_cnxl_s0")),
        ("N134", "BSCCM_n134_scores.csv", "arm", ("E14-wcls0", "Plain-5", "ctrl_s0")),
        ("N135", "BSCCM_n135_stage1_scores.csv", "arm", ("E14-wcls0 | raw", "Plain-5 | raw")),
        ("N136", "BSCCM_n136_scores.csv", "arm",
         ("E14-wcls0", "Plain-5", "ctrl_s0", "ctrl_s1", "ctrl_s2", "ctrl_ens3")),
    ):
        file = result(item, filename)
        df = pd.read_csv(file).set_index(key)
        if not df.index.is_unique:
            raise ValueError(f"Duplicate arm in {file}")
        df = df.drop(index=list(repeats))
        for arm, value in df["min8"].items():
            if item == "N128":
                is_single = arm.startswith("single ")
            elif item == "N131":
                is_single = arm in ("control", "shared")
            elif item == "N132":
                is_single = arm.startswith(("A_", "B_", "C_", "D_"))
            elif item in ("N134", "N136"):
                is_single = arm.endswith(("_s0", "_s1", "_s2"))
            else:
                is_single = False
            rows.append((item, int(item[1:]), arm, SINGLE if is_single else ENS, float(value),
                         source(file, f"{key}={arm}, min8")))
    data = pd.DataFrame(rows, columns=["item", "n", "arm", "kind", "min8", "source"])
    controls = data.arm.str.startswith("ctrl_") | data.arm.isin(["control", "single control", "Plain-5", "E14"])
    # The rebuilt E14-wcls0 ensemble is the N130 intervention and a baseline in later items.
    controls |= data.arm.eq("E14-wcls0") & data.item.ne("N130")
    data["role"] = np.where(controls, REFERENCE, ATTEMPT)
    data["x"] = progress_offsets(data, width=0.69)
    missing = {f"N{i}" for i in range(125, 138)} - set(data.item)
    assert missing == set(OMITTED)
    return data, table("progress_min8", data)


def main():
    out = output_dir(__doc__)
    legacy, legacy_file = legacy_records()
    attempts, min8_file = min8_attempts()
    current_target, legacy_target = goal_targets()
    goal = NOTEBOOK / "GOAL.md"
    goal_text = goal.read_text()
    baseline = float(re.search(r"^best: (\d+\.\d+)$", goal_text, re.M)[1])
    seed_noise = float(re.search(r"^noise: (\d+\.\d+)$", goal_text, re.M)[1])
    assert baseline == round(attempts.loc[attempts.item.eq("N125"), "min8"].item(), 3)
    references_file = table("progress_references", pd.DataFrame([
        ("E14 baseline", baseline, source(goal, "best and best_item")),
        ("single-seed standard deviation", seed_noise, source(goal, "noise and noise_source")),
        ("current target", current_target, source(goal, "target")),
        ("legacy target", legacy_target, source(NOTEBOOK / "HANDOFF_2026-12-08.md", "B0, Target")),
    ], columns=["reference", "value", "source"]))
    legacy_colors = dict(zip(("v5 labels", "v10 labels"), shades(
        ["v5 labels", "v10 labels"], primary="v10 labels"), strict=True))
    types = dict(zip((SINGLE, ENS), shades([SINGLE, ENS], primary=ENS), strict=True))
    k052 = "new record vs E8 .6967"
    k056 = "E14-wcls0 .70703 (legacy metric)"
    knowledge = (NOTEBOOK / "KNOWLEDGE.md").read_text().splitlines()
    assert any(line.startswith("- K052:") and k052 in line for line in knowledge)
    assert any(line.startswith("- K056:") and k056 in line for line in knowledge)
    n130 = pd.read_csv(result("N130", "n130_scores.csv")).set_index("set")
    assert round(n130.at["E14-wcls0", "GOAL"], 5) == float(k056.split()[1])
    pooled = attempts.loc[attempts.item.eq("N128") & attempts.arm.eq("single pooled"), "min8"].item()
    assert pooled > baseline

    def build():
        fig, (a, b) = pfig.figure(2, 1, height_mm=136, slide_mm="full")
        for era, df in legacy.groupby("era", sort=False):
            x = df.x.to_numpy()
            y = df.value.to_numpy()
            end = 50.55 if era == "v5 labels" else 137.4
            color = legacy_colors[era]
            a.step(np.r_[x, end], np.r_[y, y[-1]], where="post", color=color, lw=1.35 * pfig.K, label=era)
            a.scatter(x, y, s=12 * pfig.K**2, facecolors="none", edgecolors="black",
                      linewidths=0.6 * pfig.K, zorder=4)
        pfig.threshold(a, y=legacy_target)
        a.set(ylabel="Common-11 Pearson r", ylim=(0.625, 0.72), xlim=(21, 137.6),
              xticks=[23, 31, 40, 51, 65, 85, 103, 110, 128, 136])
        a.set_xticklabels(["N023", "N031", "N040", "N051", "N065", "N085", "N103", "N110", "N128", "N136"])
        legend(a, loc="lower right", ncols=2)

        for kind, df in attempts.loc[attempts.role.eq(ATTEMPT)].groupby("kind", sort=False):
            b.scatter(df.x, df.min8, s=14 * pfig.K**2, facecolors="none",
                      edgecolors=types[kind], linewidths=0.8 * pfig.K, label=kind)
        controls = attempts.loc[attempts.role.eq(REFERENCE)]
        b.scatter(controls.x, controls.min8, marker="s", s=14 * pfig.K**2, facecolors="none",
                  edgecolors=pfig.BASELINE, linewidths=0.8 * pfig.K, label="Control/reference")
        b.axhline(baseline, color="black", lw=1.0 * pfig.K, label="E14 baseline", zorder=1)
        pfig.threshold(b, y=current_target)
        b.set(xlabel="Notebook item", ylabel="Minimum of eight marker r",
              ylim=(0, 0.85), xlim=(124.55, 137.55), xticks=np.arange(125, 138))
        b.set_xticklabels([f"N{k}" for k in range(125, 138)])
        legend(b, loc="lower right", ncols=2)
        return fig

    pfig.deliver(
        build, stem=str(out / "BSCCM_progress"), venue="nature", fig_no="4",
        source=[str(path.relative_to(ROOT)) for path in (legacy_file, min8_file, references_file)],
        title="E14 remains the registered eight-marker baseline after the metric re-base.",
        claim=(
            f"The official eight-marker best remains E14 at {baseline:.3f}. "
            "None of the completed attempts since the metric re-base exceeded its pre-registered bar."
        ),
        method=(
            "Legacy measurements use figures/overview/data/progress.csv, with the same-model v5 and v10 re-scores "
            "from HANDOFF_2026-12-08.md B2 and the E10, E12, E14 and E14-wcls0 rows of the N110 and N130 "
            "score tables. The v3 and v4 values in B2 used twelve targets and are excluded from common-11. "
            "The N128, N132, N134 and N136 score tables contribute each item's highest GOAL value. "
            "Only increases appear on the step line. The N111 result was not confirmed in N112, "
            "and both are below the N110 E14 score. "
            "The min8 panel uses the N125 E14 baseline and newly scored BSCCM held-out arms and new controls "
            "in the N127–N136 result tables, including individual seeds where reported. GOAL.md gives "
            "the official best and seed noise, and the INDEX.md outcomes give the pre-registered verdicts. "
            "Identical reused controls are omitted at later items. The N128 Stage 1 results are from "
            "a different evaluation and are excluded. Skipped items: "
            + ", ".join(f"{key} ({reason})" for key, reason in OMITTED.items()) + "."
        ),
        params={
            "legacy target": legacy_target,
            "current target": current_target,
            "current minimum": "Minimum across eight single-marker correlations after averaging the two draw directions",
            "legacy metric": "Mean across the eleven common targets, averaged across draw directions",
            "position along x": "Notebook item index. Within-item offsets separate points.",
            "legacy step": "Best measured value within each label era, without smoothing.",
            "official min8 best": f"E14, {baseline:.3f}",
            "single-seed noise": f"Standard deviation {seed_noise:.4f} over the ConvNeXt-L plain seeds in GOAL.md.",
        },
        panels={
            "a": {
                "legend": (
                    "Common-11 Pearson correlation by notebook item. Rings mark increases in the best measured "
                    "value within each label version, held by the step line. Handoff section B2 lists N085 at "
                    f"0.6967 as its last confirmed record. K052 calls E14 at 0.70325 a “{k052}”. "
                    f"K056 reports “{k056}”. The colour change marks the v5 to v10 label transition. "
                    "After the N125 metric re-base, common-11 was reported alongside min8. The N128, N132, N134 "
                    "and N136 additions are combined-ensemble scores. "
                    f"The dashed line marks the historical {legacy_target:.2f} target."
                ),
                "why": "A step line preserves the discrete timing of new maxima and the interruption at the label re-base.",
            },
            "b": {
                "legend": (
                    f"Minimum correlation across eight single markers by item. "
                    f"Coloured rings distinguish single-model and ensemble attempts. Grey squares mark controls "
                    f"and reference arms. The solid line marks the official "
                    f"E14 baseline at {baseline:.3f}, and the dashed line marks the {current_target:.2f} target. "
                    f"Single-seed values carry an estimated seed standard deviation of {seed_noise:.4f} (GOAL.md). "
                    f"Single-seed scores above the baseline did not establish confirmed gains, including the N128 "
                    f"pooled model (min8 = {pooled:.3f}, KILL verdict). N126, N129, N133 and N137 have no new "
                    "measured min8. Each completed attempt fell short of its pre-registered bar."
                ),
                "why": "Individual arm scores show the spread across attempts relative to the fixed baseline.",
            },
        },
        arrangement="The legacy measurements describe the earlier benchmark. The current scores use the eight-marker objective on v10 labels.",
    )


if __name__ == "__main__":
    main()
