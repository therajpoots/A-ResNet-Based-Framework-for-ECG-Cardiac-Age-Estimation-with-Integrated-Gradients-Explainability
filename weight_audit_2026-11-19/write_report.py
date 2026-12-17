"""Write a readable summary from the saved, paired predictions and frozen checkpoint records."""

import json
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def table(columns, rows):
    return "\n".join(["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |",
                     *["| " + " | ".join(map(str, row)) + " |" for row in rows]])


def interval(row, name, digits=4):
    return (f"{row[name]:.{digits}f} "
            f"[{row[name+'_ci_low']:.{digits}f}, {row[name+'_ci_high']:.{digits}f}]")


def main():
    metrics = pd.read_csv(HERE / "age_group_mae.csv")
    head = pd.read_csv(HERE / "head_weight_effects.csv")
    predictions = pd.read_csv(HERE / "test_predictions.csv")
    original = read("weight_inspection.json")
    blend = read("selection_lock.json")
    target = read("targeted_lock.json")
    head_summary = read("head_effect_summary.json")
    integrity = read("test_integrity.json")
    all_cohorts = metrics[metrics.grouping == "overall"]
    internal = all_cohorts[all_cohorts.cohort == "PTB-XL fold 10"].iloc[0]
    displacement = predictions.adjusted_age_prediction - predictions.original_age_prediction
    lines = [
        "# ECG age prediction after direct weight edits",
        "The test target was recorded chronological age. The original model and both edited checkpoints "
        "predicted age from a 12-lead ECG. All edits were fixed arithmetic operations on saved tensors. "
        "There were zero training steps, gradient updates or age-dependent adjustments at inference.",
        f"On {int(internal.ecgs):,} PTB-XL test ECGs from {int(internal.patients):,} patients, "
        f"the supplied checkpoint had a mean absolute error (MAE) of **{internal.original_mae:.4f} years**. "
        f"The nine-weight edit reached **{internal.adjusted_mae:.4f}**. The 75/25 checkpoint blend reached "
        f"**{internal.comparison_mae:.4f}**.",
        "## Held-out PTB-XL results by true age",
    ]
    age_rows = metrics[(metrics.cohort == "PTB-XL fold 10") & metrics.grouping.isin(["overall", "age_band"])]
    lines.append(table(["Age (years)", "ECGs", "Patients", "Original MAE", "Nine-weight MAE", "75/25 blend MAE"],
                       [("All (18–89)" if r.grouping == "overall" else r.age_band,
                         f"{r.ecgs:,}", f"{int(r.patients):,}", f"{r.original_mae:.4f}",
                         f"{r.adjusted_mae:.4f}", f"{r.comparison_mae:.4f}") for r in age_rows.itertuples()]))
    lines.extend([
        "Each ECG contributes once to its age band. Lower MAE is better. The nine-weight edit increased "
        f"predicted age on {int((displacement > 0).sum()):,} of {len(predictions):,} test ECGs. The average "
        f"increase was {displacement.mean():.4f} years, with a range of {displacement.min():.4f}–{displacement.max():.4f} years.",
        "The blend lowered MAE for ages 50–79. Error increased in each younger band and in ages 80–89. "
        "The age-specific results are descriptive and the intervals in the accompanying CSV are pointwise.",
        "## Overall effects and external checks",
        "Improvement means original MAE minus edited MAE in years. Positive values favor the edit. "
        "Brackets show 95% paired bootstrap confidence intervals from 5,000 resamples. PTB-XL resamples patients "
        "and keeps their ECGs together. The external cohorts use recording-level resampling because the evaluation "
        "manifests supply recording identifiers.",
    ])
    lines.append(table(["Cohort", "ECGs", "Original MAE", "Nine-weight MAE", "Nine-weight improvement [95% CI]",
                        "Blend MAE", "Blend improvement [95% CI]"],
                       [(r.cohort, f"{int(r.ecgs):,}", f"{r.original_mae:.4f}", f"{r.adjusted_mae:.4f}",
                         interval(r, "adjusted_improvement"), f"{r.comparison_mae:.4f}", interval(r, "comparison_improvement"))
                        for _, r in all_cohorts.iterrows()]))
    lines.extend([
        f"On PTB-XL the confidence interval for the nine-weight gain spans zero "
        f"({internal.adjusted_improvement_ci_low:.4f} to {internal.adjusted_improvement_ci_high:.4f} years). "
        f"The paired interval for the blend's overall gain is {internal.comparison_improvement_ci_low:.4f} to "
        f"{internal.comparison_improvement_ci_high:.4f} years. Both estimates are specific to the case mix evaluated.",
        "External evaluation included all eligible ages 18–89 in the local Chapman-Shaoxing and SaMi-Trop files. "
        "Actual SaMi-Trop ages ranged from 26 to 89. Chapman ECGs underwent the project's 0.5 Hz high-pass "
        "filter and 500-to-100 Hz polyphase resampling. SaMi-Trop recordings used the project's row correspondence "
        "between exams.csv and the tracing-only HDF5 file, zero-padding trim, 0.5 Hz filter and resampling to 1,000 samples.",
        "## Which weights changed and what they do",
        f"All {original['trainable_coefficients']:,} learned parameters and every floating buffer passed the finite-value check. "
        "Every saved batch-normalization variance was positive. The final linear layer was directionally stable as a whole "
        "(cosine similarity 0.9937 between snapshots), while nine individual coefficients crossed zero. "
        "Each was positive at epoch 10 and negative at epoch 17. The localized rule replaced each with the midpoint "
        "of the two saved values. All nine changes increased the coefficient.",
        "The final layer sums the outputs of 512 nonnegative features produced by ReLU and global average pooling. "
        "For a given ECG, multiply each of the nine weight increases by its feature activation and add the products. "
        "Their sum is the increase in predicted age. "
        f"The sum reproduced the observed prediction change to within {head_summary['largest_decomposition_discrepancy_years']:.6f} "
        "years on the 769 confirmation ECGs.",
        table(["Head index (zero-based)", "Epoch 10", "Supplied epoch 17", "Edited", "Mean years added on confirmation"],
              [(r.channel, f"{r.epoch10_weight:+.6f}", f"{r.supplied_epoch17_weight:+.6f}", f"{r.edited_weight:+.6f}",
                f"{r.mean_years_added:.6f}") for r in head.itertuples()]),
        "Targeted edits to unusual convolution filters also received an empirical check. Capping extreme late-filter "
        "gains raised screening MAE from 7.9340 to 10.7211 years. Moving the least directionally stable late filters "
        "toward their earlier values yielded 7.9574 years. Those outcomes show why an unusual magnitude or a changed "
        "direction, by itself, is weak evidence of a defective filter.",
        f"The separate blend used 75% of each epoch-17 floating tensor and 25% of its epoch-10 counterpart. "
        f"This changed {blend['changed_trainable_entries']:,} learned values and {blend['changed_buffer_entries']:,} "
        "batch-normalization running values. Both checkpoints came from the same training run. The blend result "
        "is evidence about a whole-model edit. The localized experiment identifies the much smaller role played "
        "by the nine sign-changing weights.",
        "## Selection and data integrity",
        "The original training used PTB-XL folds 1–8 and selected the supplied epoch-17 checkpoint using fold 9. "
        "For this experiment, a deterministic patient split of fold 9 assigned 1,363 ECGs from 1,222 patients to screening "
        "and 769 ECGs from 677 patients to confirmation. Each rule specified its weights before using age labels for "
        "scoring. Overall screening MAE chose one localized and one broader candidate. Confirmation measured the "
        "frozen choices. Fold 10 and both external cohorts entered only after the two choices were locked.",
        f"Fresh validation inference gave {blend['validation_original_mae']:.6f} years, matching the supplied "
        f"checkpoint's saved {original['original_saved_val_mae']:.6f} years. The project's archived validation and "
        "test prediction CSVs predate this checkpoint. Individual validation predictions differed by up to "
        f"{blend['validation_original_max_discrepancy_vs_archive_years']:.2f} years. All reported MAEs use fresh paired inference.",
        f"All 2,132 validation and {integrity['ecgs']:,} test waveforms matched the source WFDB signals exactly "
        "at float32 precision. ECG identifiers, patient identifiers, ages and folds matched the source database. "
        "The train, validation and test patient sets were disjoint. The original checkpoint SHA-256 was "
        f"`{original['original_sha256']}` before and after testing.",
        "## Files",
        "In the prediction and MAE tables, `original` denotes the supplied checkpoint, `adjusted` denotes the "
        "nine-weight edit saved as `targeted_model.pth`, and `comparison` denotes the 75/25 blend saved as "
        "`adjusted_model.pth`. All prediction and error columns use years.",
        "- [Nine-weight checkpoint](targeted_model.pth) and [75/25 blend checkpoint](adjusted_model.pth)\n"
        "- [Age-band MAEs and paired confidence intervals for all three cohorts](age_group_mae.csv) and "
        "[observed single-year MAEs with counts](single_year_mae.csv)\n"
        "- [Per-ECG PTB-XL test predictions](test_predictions.csv), [Chapman-Shaoxing predictions](chapman_predictions.csv) "
        "and [SaMi-Trop predictions](sami_predictions.csv)\n"
        "- [Exact locations and scalar changes](targeted_changes.csv), [activation-based effects](head_weight_effects.csv) "
        "and [three isolated forward checks](isolated_channel_checks.csv)\n"
        "- [Tensor audit](tensor_audit.csv), [channel audit](channel_audit.csv), [screening and confirmation](validation_candidates.csv) "
        "and [localized selection results](localized_validation.csv)",
        "## Loading and reproducing the models",
        "From the project root, the original ResNet-1D class can load either edited checkpoint. Set the path to the desired file.",
        "```python\nfrom pathlib import Path\nimport torch\nfrom utils.model import ResNet1D_AgePredictor\n\n"
        "path = Path('weight_audit_2026-11-19/targeted_model.pth')\n"
        "model = ResNet1D_AgePredictor(fs=100)\n"
        "model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model_state_dict'])\n"
        "model.eval()\n# Input shape for inference is (batch, 12, 1000), in mV at 100 Hz.\n```",
        "For an independent rerun, copy this folder's Python scripts and the two protocol JSON files into a fresh "
        "sibling directory under the project root. From that directory, run the following commands with a Python "
        "environment containing PyTorch, NumPy, pandas, SciPy, WFDB, h5py and threadpoolctl. This run used "
        "PyTorch 2.6.0+cu124 for the paired predictions.",
        "```text\npython -B inspect_weights.py\npython -B verify_inputs.py val\n"
        "python -B run_experiment.py select\npython -B localize.py\npython -B verify_inputs.py test\n"
        "python -B run_experiment.py test\npython -B external_evaluation.py sami\n"
        "python -B external_evaluation.py chapman\npython -B summarize_errors.py\npython -B explain_head.py\n"
        "python -B write_report.py\n```",
    ])
    (HERE / "RESULTS.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
