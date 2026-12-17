"""Paired MAE comparisons, with records retained together within PTB-XL patients."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DECADES = [(18, 29), (30, 39), (40, 49), (50, 59), (60, 69), (70, 79), (80, 89)]
BROAD = [(18, 39), (40, 59), (60, 79), (80, 89)]
DRAWS = 5000


def summarize(part, cohort, kind, age_band, models, intervals):
    size = len(part)
    has_patients = "patient_id" in part
    key = "patient_id" if has_patients else "record_id"
    groups, cluster = np.unique(part[key], return_inverse=True)
    counts = np.bincount(cluster)
    y = part.age.to_numpy()
    errors = np.array([np.abs(part[name+"_age_prediction"].to_numpy() - y) for name in models]).T
    assert np.isfinite(errors).all()
    for j, name in enumerate(models):
        np.testing.assert_allclose(errors[:, j], part[name + "_absolute_error"], atol=1e-9)
    point = errors.mean(axis=0)
    row = dict(cohort=cohort, grouping=kind, age_band=age_band, ecgs=size,
               patients=len(groups) if has_patients else None,
               bootstrap_unit="patient" if has_patients else "record")
    for i, name in enumerate(models):
        row[name+"_mae"] = point[i]
        if i:
            row[name+"_improvement"] = point[0] - point[i]
    if intervals:
        sums = np.array([np.bincount(cluster, weights=e) for e in errors.T]).T
        boot = np.empty((DRAWS, len(models)), dtype=np.float64)
        rng = np.random.default_rng(20261119)
        for start in range(0, DRAWS, 64):
            take = min(64, DRAWS - start)
            draws = rng.integers(0, len(groups), size=(take, len(groups)))
            boot[start:start+take] = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
        for i, name in enumerate(models):
            low, high = np.quantile(boot[:, i], [0.025, 0.975])
            row[name+"_mae_ci_low"], row[name+"_mae_ci_high"] = low, high
            if i:
                low, high = np.quantile(boot[:, 0] - boot[:, i], [0.025, 0.975])
                row[name+"_improvement_ci_low"], row[name+"_improvement_ci_high"] = low, high
    return row


def main():
    rows, single = [], []
    for cohort, filename in (("PTB-XL fold 10", "test"), ("Chapman-Shaoxing", "chapman"), ("SaMi-Trop", "sami")):
        frame = pd.read_csv(HERE / (filename + "_predictions.csv"))
        integrity = json.loads((HERE / (filename + "_integrity.json")).read_text(encoding="utf-8"))
        assert len(frame) == (integrity["ecgs"] if filename == "test" else integrity["eligible_paired_records"])
        models = [col.removesuffix("_age_prediction") for col in frame if col.endswith("_age_prediction")]
        assert models[:2] == ["original", "adjusted"]
        assert frame.age.between(18, 89).all() and (frame.age % 1 == 0).all()
        rows.append(summarize(frame, cohort, "overall", "18-89", models, True))
        for kind, bands in (("age_band", DECADES), ("project_band", BROAD)):
            total = 0
            for lo, hi in bands:
                part = frame[frame.age.between(lo, hi)]
                if len(part):
                    rows.append(summarize(part, cohort, kind, f"{lo}-{hi}", models, True))
                    total += len(part)
            assert total == len(frame)
        for age, part in frame.groupby("age"):
            single.append(summarize(part, cohort, "single_year", str(int(age)), models, False))
    report = pd.DataFrame(rows)
    report.to_csv(HERE / "age_group_mae.csv", index=False)
    pd.DataFrame(single).to_csv(HERE / "single_year_mae.csv", index=False)
    print(report.loc[(report.grouping == "overall") | ((report.cohort == "PTB-XL fold 10") &
          (report.grouping == "age_band")), ["cohort", "age_band", "ecgs", "original_mae", "adjusted_mae",
          "adjusted_improvement", "adjusted_improvement_ci_low", "adjusted_improvement_ci_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
