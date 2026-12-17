"""Age-dependent bias (regression to the mean) and sex-subgroup error and calibration.

These analyses answer reviewer comments on age-gap bias and subgroup fairness. They use only the
archived per-ECG predictions and public cohort metadata:

* Linear bias model  predicted = alpha * age + beta, fitted on PTB-XL training folds 1-8 for the
  supplied network and the selected transfer fusion, then applied unchanged to fold 9, fold 10 and the
  external cohorts.  Corrected gap = predicted - (alpha * age + beta).
* Local correction in each external cohort with two-fold cross-fitting (fit on one half, apply to the
  other half) to show what population-specific recalibration achieves.
* Mean absolute error, mean signed error and calibration (slope and intercept of predicted on recorded
  age) by sex, with bootstrap intervals (patient clusters for PTB-XL, recordings elsewhere).

Run from any directory:  python reviewer_analyses.py
Outputs are written next to this file and to ../figures/Figure6_age_bias_and_subgroups.png.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
WT = ROOT / "weight_target_20pct"
FIGURES = HERE.parent / "figures"
SEED = 20261217
N_BOOT = 2000
BANDS = [(18, 29), (30, 39), (40, 49), (50, 59), (60, 69), (70, 79), (80, 89)]
MODELS = {"base": "Supplied network", "contrast_head": "Agent diagnostic edit", "selected": "Transfer fusion"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_cohorts() -> dict[str, tuple[pd.DataFrame, str | None]]:
    test = pd.read_csv(WT / "test_predictions.csv")
    ludb = pd.read_csv(WT / "ludb_predictions.csv")
    chap = pd.read_csv(WT / "chapman_predictions.csv")
    sami = pd.read_csv(WT / "sami_predictions.csv")

    meta = pd.read_csv(ROOT / "outputs" / "cohort_metadata.csv").set_index("ecg_id")
    test["female"] = test.record_id.map(meta.sex).astype(int)          # PTB-XL coding: 1 = female

    sex = {}
    for rid in chap.record_id:
        header = (ROOT / "WFDB_ChapmanShaoxing" / f"{rid}.hea").read_text(encoding="utf8", errors="replace")
        sex[rid] = re.search(r"#Sex:\s*(\w+)", header).group(1).lower()
    chap["female"] = chap.record_id.map(lambda r: int(sex[r] == "female"))

    archive = WT / "assets" / "ludb-1.0.1.zip"
    with zipfile.ZipFile(archive) as z:
        prefix = "lobachevsky-university-electrocardiography-database-1.0.1/data/"
        ludb_sex = {rid: re.search(r"#<sex>:\s*(\w+)", z.read(f"{prefix}{int(rid)}.hea").decode("utf8", "replace")).group(1)
                    for rid in ludb.record_id}
    ludb["female"] = ludb.record_id.map(lambda r: int(ludb_sex[r].upper() == "F"))

    exams = pd.read_csv(ROOT / "sami" / "exams.csv", usecols=["exam_id", "age", "is_male"])
    merged = sami.merge(exams.rename(columns={"exam_id": "record_id", "age": "age_source"}), on="record_id", how="left")
    assert (merged.age == merged.age_source).all(), "SaMi-Trop ages do not match the source file"
    sami["female"] = (~merged.is_male.astype(bool)).astype(int).to_numpy()

    for name, df in [("fold 10", test), ("LUDB", ludb), ("Chapman", chap), ("SaMi-Trop", sami)]:
        assert df.female.notna().all(), f"missing sex in {name}"
    return {"PTB-XL fold 10": (test, "patient_id"), "LUDB": (ludb, None),
            "Chapman–Shaoxing": (chap, None), "SaMi-Trop": (sami, None)}


def resample_index(n, groups, rng):
    if groups is None:
        return rng.integers(0, n, n)
    pick = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[k] for k in pick])


def cluster_groups(df, cluster):
    if cluster is None:
        return None
    _, inverse = np.unique(df[cluster].to_numpy(), return_inverse=True)
    return [np.flatnonzero(inverse == k) for k in range(inverse.max() + 1)]


# ---------------------------------------------------------------------------
# Analysis 1: age-dependent bias and its correction
# ---------------------------------------------------------------------------

def bias_analysis(cohorts):
    ptb_all = pd.read_csv(WT / "ptb_all_selected_predictions.csv")
    train = ptb_all[ptb_all.strat_fold <= 8]
    fold9 = ptb_all[ptb_all.strat_fold == 9]
    coefficients = {}
    for col in ("base", "selected"):
        fit = stats.linregress(train.age.to_numpy(float), train[col].to_numpy(float))
        coefficients[col] = {"alpha": float(fit.slope), "beta": float(fit.intercept)}

    rows = []
    evaluation = [("PTB-XL fold 9", fold9, "patient_id")] + [(k, v[0], v[1]) for k, v in cohorts.items()]
    for cohort, df, cluster in evaluation:
        groups = cluster_groups(df, cluster)
        y = df.age.to_numpy(float)
        for col in ("base", "selected"):
            p = df[col].to_numpy(float)
            a, b = coefficients[col]["alpha"], coefficients[col]["beta"]
            raw = p - y
            corrected = p - (a * y + b)
            rng = np.random.default_rng(SEED)
            boot = {"raw": [], "corrected": []}
            for _ in range(N_BOOT):
                idx = resample_index(len(y), groups, rng)
                boot["raw"].append(np.corrcoef(raw[idx], y[idx])[0, 1])
                boot["corrected"].append(np.corrcoef(corrected[idx], y[idx])[0, 1])
            row = {"cohort": cohort, "model": MODELS[col], "n": int(len(df))}
            for key, gap in (("raw", raw), ("corrected", corrected)):
                lo, hi = np.percentile(boot[key], [2.5, 97.5])
                row.update({f"{key}_mean_gap": float(gap.mean()), f"{key}_r": float(stats.pearsonr(gap, y)[0]),
                            f"{key}_r_lo": float(lo), f"{key}_r_hi": float(hi),
                            f"{key}_slope": float(stats.linregress(y, gap).slope)})
            if cohort in ("LUDB", "Chapman–Shaoxing", "SaMi-Trop"):
                row.update(local_crossfit(y, p))
            rows.append(row)
    return coefficients, pd.DataFrame(rows), ptb_all


def local_crossfit(y, p):
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(y))
    halves = [order[: len(y) // 2], order[len(y) // 2:]]
    corrected = np.empty(len(y))
    for k in range(2):
        fit_idx, apply_idx = halves[k], halves[1 - k]
        fit = stats.linregress(y[fit_idx], p[fit_idx])
        corrected[apply_idx] = p[apply_idx] - (fit.slope * y[apply_idx] + fit.intercept)
    return {"local_r": float(stats.pearsonr(corrected, y)[0]), "local_mean_gap": float(corrected.mean())}


# ---------------------------------------------------------------------------
# Analysis 2: error and calibration by sex
# ---------------------------------------------------------------------------

def sex_analysis(cohorts):
    rows = []
    for cohort, (df, cluster) in cohorts.items():
        groups = cluster_groups(df, cluster)
        y = df.age.to_numpy(float)
        female = df.female.to_numpy(int) == 1
        for col, label in MODELS.items():
            p = df[col].to_numpy(float)
            err = np.abs(p - y)
            rng = np.random.default_rng(SEED)
            boot_f, boot_m, boot_d = [], [], []
            for _ in range(N_BOOT):
                idx = resample_index(len(y), groups, rng)
                e, f = err[idx], female[idx]
                boot_f.append(e[f].mean())
                boot_m.append(e[~f].mean())
                boot_d.append(e[f].mean() - e[~f].mean())
            row = {"cohort": cohort, "model": label, "n_female": int(female.sum()), "n_male": int((~female).sum())}
            for sex_key, mask, boot in (("female", female, boot_f), ("male", ~female, boot_m)):
                fit = stats.linregress(y[mask], p[mask])
                lo, hi = np.percentile(boot, [2.5, 97.5])
                row.update({f"{sex_key}_mae": float(err[mask].mean()), f"{sex_key}_mae_lo": float(lo),
                            f"{sex_key}_mae_hi": float(hi), f"{sex_key}_bias": float((p - y)[mask].mean()),
                            f"{sex_key}_slope": float(fit.slope), f"{sex_key}_intercept": float(fit.intercept)})
            lo, hi = np.percentile(boot_d, [2.5, 97.5])
            row.update({"difference_mae": row["female_mae"] - row["male_mae"], "difference_lo": float(lo),
                        "difference_hi": float(hi)})
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figure 6
# ---------------------------------------------------------------------------

def figure(cohorts, coefficients, bias_df, sex_df):
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})
    colors = {"Supplied network": "#000000", "Transfer fusion": "#009E73", "Agent diagnostic edit": "#E69F00"}
    fig = plt.figure(figsize=(6.7, 5.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.55, wspace=0.32)

    # (a) mean gap by age band in fold 10, raw and corrected
    ax = fig.add_subplot(grid[0, 0])
    test = cohorts["PTB-XL fold 10"][0]
    x = np.arange(len(BANDS))
    for col, label in (("base", "Supplied network"), ("selected", "Transfer fusion")):
        a, b = coefficients[col]["alpha"], coefficients[col]["beta"]
        raw, corr = [], []
        for lo, hi in BANDS:
            d = test[(test.age >= lo) & (test.age <= hi)]
            raw.append((d[col] - d.age).mean())
            corr.append((d[col] - (a * d.age + b)).mean())
        ax.plot(x, raw, color=colors[label], marker="o", ms=3.2, lw=1.1, label=f"{label}, raw")
        ax.plot(x, corr, color=colors[label], marker="s", ms=3, lw=1.0, ls="--", label=f"{label}, corrected")
    ax.axhline(0, color="#888888", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lo}–{hi}" for lo, hi in BANDS], fontsize=6.8)
    ax.set_xlabel("Age band, years")
    ax.set_ylabel("Mean age gap, years")
    ax.set_title("(a) Age gap by age band, PTB-XL fold 10", loc="left", fontsize=8.2)
    ax.legend(frameon=False, fontsize=6, loc="upper right")

    # (b) correlation of the gap with age by cohort
    ax = fig.add_subplot(grid[0, 1])
    cohort_names = ["PTB-XL fold 10", "LUDB", "Chapman–Shaoxing", "SaMi-Trop"]
    width = 0.2
    for j, label in enumerate(("Supplied network", "Transfer fusion")):
        sub = bias_df[bias_df.model == label].set_index("cohort").loc[cohort_names]
        offset = (j - 0.5) * 2 * width
        xs = np.arange(len(cohort_names)) + offset
        short = label.split()[0]
        ax.bar(xs - width / 2, sub.raw_r, width, color=colors[label], alpha=0.35, label=f"{short}, raw")
        ax.bar(xs + width / 2, sub.corrected_r, width, color=colors[label], label=f"{short}, PTB-XL correction")
        ax.errorbar(xs + width / 2, sub.corrected_r, yerr=[sub.corrected_r - sub.corrected_r_lo,
                    sub.corrected_r_hi - sub.corrected_r], fmt="none", ecolor="#333333", elinewidth=0.7, capsize=1.5)
        ax.scatter(xs + width / 2, sub.local_r, marker="D", s=12, color="white", edgecolor=colors[label], zorder=4,
                   label="Local correction (both)" if j == 0 else None)
    ax.axhline(0, color="#888888", lw=0.7)
    ax.set_xticks(np.arange(len(cohort_names)))
    ax.set_xticklabels(["PTB-XL\nfold 10", "LUDB", "Chapman–\nShaoxing", "SaMi-Trop"], fontsize=6.8)
    ax.set_ylabel("Correlation of age gap with age (r)")
    ax.set_ylim(-0.8, 0.5)
    ax.set_yticks([-0.8, -0.6, -0.4, -0.2, 0.0])
    ax.set_title("(b) Age dependence before and after correction", loc="left", fontsize=8.2)
    ax.legend(frameon=False, fontsize=5.6, loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.3,
              bbox_to_anchor=(1.0, 1.02))

    # (c) MAE by sex with 95% CI
    ax = fig.add_subplot(grid[1, :])
    labels = ["Supplied network", "Agent diagnostic edit", "Transfer fusion"]
    positions = []
    tick_labels = []
    base_x = 0
    for cohort in cohort_names:
        for k, label in enumerate(labels):
            row = sex_df[(sex_df.cohort == cohort) & (sex_df.model == label)].iloc[0]
            xc = base_x + k * 1.05
            for s, (key, marker) in enumerate((("female", "o"), ("male", "s"))):
                xx = xc + (s - 0.5) * 0.32
                ax.errorbar(xx, row[f"{key}_mae"], yerr=[[row[f"{key}_mae"] - row[f"{key}_mae_lo"]],
                            [row[f"{key}_mae_hi"] - row[f"{key}_mae"]]], fmt=marker, color=colors[label],
                            mfc="white" if key == "male" else colors[label], ms=3.6, capsize=1.5, elinewidth=0.8)
            positions.append(xc)
            tick_labels.append({"Supplied network": "Supplied", "Agent diagnostic edit": "Agent\nedit",
                                "Transfer fusion": "Transfer"}[label])
        base_x += 3.7
    ax.set_xticks(positions)
    ax.set_xticklabels(tick_labels, fontsize=6.4)
    ymin, ymax = ax.get_ylim()
    for i, cohort in enumerate(cohort_names):
        ax.text(i * 3.7 + 1.05, ymax + (ymax - ymin) * 0.02, cohort, ha="center", va="bottom", fontsize=7.4,
                fontweight="bold")
    ax.set_ylim(ymin, ymax + (ymax - ymin) * 0.12)
    ax.set_ylabel("MAE, years")
    ax.set_title("(c) MAE by sex (filled: female; open: male), 95% CI", loc="left", fontsize=8.2, pad=14)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "Figure6_age_bias_and_subgroups.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    cohorts = load_cohorts()
    coefficients, bias_df, _ = bias_analysis(cohorts)
    sex_df = sex_analysis(cohorts)
    bias_df.to_csv(HERE / "age_bias_correction.csv", index=False)
    sex_df.to_csv(HERE / "sex_subgroup_metrics.csv", index=False)
    (HERE / "age_bias_coefficients.json").write_text(json.dumps(coefficients, indent=2), encoding="utf8")
    figure(cohorts, coefficients, bias_df, sex_df)
    print(json.dumps(coefficients, indent=2))
    print(bias_df.round(3).to_string())
    print(sex_df.round(3).to_string())


if __name__ == "__main__":
    main()
