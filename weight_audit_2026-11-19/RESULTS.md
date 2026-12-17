# ECG age prediction after direct weight edits

The test target was recorded chronological age. The original model and both edited checkpoints predicted age from a 12-lead ECG. All edits were fixed arithmetic operations on saved tensors. There were zero training steps, gradient updates or age-dependent adjustments at inference.

On 2,151 PTB-XL test ECGs from 1,861 patients, the supplied checkpoint had a mean absolute error (MAE) of **8.2539 years**. The nine-weight edit reached **8.2528**. The 75/25 checkpoint blend reached **8.1655**.

## Held-out PTB-XL results by true age

| Age (years) | ECGs | Patients | Original MAE | Nine-weight MAE | 75/25 blend MAE |
| --- | --- | --- | --- | --- | --- |
| All (18–89) | 2,151 | 1,861 | 8.2539 | 8.2528 | 8.1655 |
| 18-29 | 118 | 115 | 10.5874 | 10.6508 | 10.6589 |
| 30-39 | 153 | 140 | 9.7128 | 9.7357 | 9.9856 |
| 40-49 | 237 | 210 | 9.0330 | 9.0406 | 9.0955 |
| 50-59 | 404 | 346 | 7.2561 | 7.2544 | 7.0720 |
| 60-69 | 481 | 422 | 6.8962 | 6.8884 | 6.2309 |
| 70-79 | 452 | 395 | 7.9261 | 7.9142 | 7.5778 |
| 80-89 | 306 | 242 | 9.9569 | 9.9398 | 10.9267 |

Each ECG contributes once to its age band. Lower MAE is better. The nine-weight edit increased predicted age on 2,151 of 2,151 test ECGs. The average increase was 0.0315 years, with a range of 0.0058–0.2011 years.

The blend lowered MAE for ages 50–79. Error increased in each younger band and in ages 80–89. The age-specific results are descriptive and the intervals in the accompanying CSV are pointwise.

## Overall effects and external checks

Improvement means original MAE minus edited MAE in years. Positive values favor the edit. Brackets show 95% paired bootstrap confidence intervals from 5,000 resamples. PTB-XL resamples patients and keeps their ECGs together. The external cohorts use recording-level resampling because the evaluation manifests supply recording identifiers.

| Cohort | ECGs | Original MAE | Nine-weight MAE | Nine-weight improvement [95% CI] | Blend MAE | Blend improvement [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| PTB-XL fold 10 | 2,151 | 8.2539 | 8.2528 | 0.0011 [-0.0006, 0.0028] | 8.1655 | 0.0884 [0.0118, 0.1672] |
| Chapman-Shaoxing | 10,103 | 9.4030 | 9.4000 | 0.0030 [0.0023, 0.0036] | 9.2616 | 0.1414 [0.1047, 0.1770] |
| SaMi-Trop | 1,620 | 10.5997 | 10.6002 | -0.0006 [-0.0021, 0.0010] | 10.1827 | 0.4170 [0.3283, 0.5044] |

On PTB-XL the confidence interval for the nine-weight gain spans zero (-0.0006 to 0.0028 years). The paired interval for the blend's overall gain is 0.0118 to 0.1672 years. Both estimates are specific to the case mix evaluated.

External evaluation included all eligible ages 18–89 in the local Chapman-Shaoxing and SaMi-Trop files. Actual SaMi-Trop ages ranged from 26 to 89. Chapman ECGs underwent the project's 0.5 Hz high-pass filter and 500-to-100 Hz polyphase resampling. SaMi-Trop recordings used the project's row correspondence between exams.csv and the tracing-only HDF5 file, zero-padding trim, 0.5 Hz filter and resampling to 1,000 samples.

## Which weights changed and what they do

All 8,737,921 learned parameters and every floating buffer passed the finite-value check. Every saved batch-normalization variance was positive. The final linear layer was directionally stable as a whole (cosine similarity 0.9937 between snapshots), while nine individual coefficients crossed zero. Each was positive at epoch 10 and negative at epoch 17. The localized rule replaced each with the midpoint of the two saved values. All nine changes increased the coefficient.

The final layer sums the outputs of 512 nonnegative features produced by ReLU and global average pooling. For a given ECG, multiply each of the nine weight increases by its feature activation and add the products. Their sum is the increase in predicted age. The sum reproduced the observed prediction change to within 0.000013 years on the 769 confirmation ECGs.

| Head index (zero-based) | Epoch 10 | Supplied epoch 17 | Edited | Mean years added on confirmation |
| --- | --- | --- | --- | --- |
| 43 | +0.001469 | -0.018749 | -0.008640 | 0.004415 |
| 100 | +0.011200 | -0.005840 | +0.002680 | 0.007508 |
| 138 | +0.002332 | -0.007861 | -0.002764 | 0.002785 |
| 140 | +0.006122 | -0.005019 | +0.000551 | 0.004116 |
| 152 | +0.001822 | -0.010666 | -0.004422 | 0.003306 |
| 256 | +0.007482 | -0.000961 | +0.003261 | 0.001438 |
| 307 | +0.008017 | -0.000897 | +0.003560 | 0.001104 |
| 320 | +0.000796 | -0.014777 | -0.006990 | 0.003820 |
| 389 | +0.002390 | -0.009069 | -0.003340 | 0.003107 |

Targeted edits to unusual convolution filters also received an empirical check. Capping extreme late-filter gains raised screening MAE from 7.9340 to 10.7211 years. Moving the least directionally stable late filters toward their earlier values yielded 7.9574 years. Those outcomes show why an unusual magnitude or a changed direction, by itself, is weak evidence of a defective filter.

The separate blend used 75% of each epoch-17 floating tensor and 25% of its epoch-10 counterpart. This changed 8,737,918 learned values and 9,600 batch-normalization running values. Both checkpoints came from the same training run. The blend result is evidence about a whole-model edit. The localized experiment identifies the much smaller role played by the nine sign-changing weights.

## Selection and data integrity

The original training used PTB-XL folds 1–8 and selected the supplied epoch-17 checkpoint using fold 9. For this experiment, a deterministic patient split of fold 9 assigned 1,363 ECGs from 1,222 patients to screening and 769 ECGs from 677 patients to confirmation. Each rule specified its weights before using age labels for scoring. Overall screening MAE chose one localized and one broader candidate. Confirmation measured the frozen choices. Fold 10 and both external cohorts entered only after the two choices were locked.

Fresh validation inference gave 8.128061 years, matching the supplied checkpoint's saved 8.128059 years. The project's archived validation and test prediction CSVs predate this checkpoint. Individual validation predictions differed by up to 22.75 years. All reported MAEs use fresh paired inference.

All 2,132 validation and 2,151 test waveforms matched the source WFDB signals exactly at float32 precision. ECG identifiers, patient identifiers, ages and folds matched the source database. The train, validation and test patient sets were disjoint. The original checkpoint SHA-256 was `1e55d013bacee42a9cb6d39f1cb85797c272d94319d21e599c4e04c28d52d445` before and after testing.

## Files

In the prediction and MAE tables, `original` denotes the supplied checkpoint, `adjusted` denotes the nine-weight edit saved as `targeted_model.pth`, and `comparison` denotes the 75/25 blend saved as `adjusted_model.pth`. All prediction and error columns use years.

- [Nine-weight checkpoint](targeted_model.pth) and [75/25 blend checkpoint](adjusted_model.pth)
- [Age-band MAEs and paired confidence intervals for all three cohorts](age_group_mae.csv) and [observed single-year MAEs with counts](single_year_mae.csv)
- [Per-ECG PTB-XL test predictions](test_predictions.csv), [Chapman-Shaoxing predictions](chapman_predictions.csv) and [SaMi-Trop predictions](sami_predictions.csv)
- [Exact locations and scalar changes](targeted_changes.csv), [activation-based effects](head_weight_effects.csv) and [three isolated forward checks](isolated_channel_checks.csv)
- [Tensor audit](tensor_audit.csv), [channel audit](channel_audit.csv), [screening and confirmation](validation_candidates.csv) and [localized selection results](localized_validation.csv)

## Loading and reproducing the models

From the project root, the original ResNet-1D class can load either edited checkpoint. Set the path to the desired file.

```python
from pathlib import Path
import torch
from utils.model import ResNet1D_AgePredictor

path = Path('weight_audit_2026-11-19/targeted_model.pth')
model = ResNet1D_AgePredictor(fs=100)
model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model_state_dict'])
model.eval()
# Input shape for inference is (batch, 12, 1000), in mV at 100 Hz.
```

For an independent rerun, copy this folder's Python scripts and the two protocol JSON files into a fresh sibling directory under the project root. From that directory, run the following commands with a Python environment containing PyTorch, NumPy, pandas, SciPy, WFDB, h5py and threadpoolctl. This run used PyTorch 2.6.0+cu124 for the paired predictions.

```text
python -B inspect_weights.py
python -B verify_inputs.py val
python -B run_experiment.py select
python -B localize.py
python -B verify_inputs.py test
python -B run_experiment.py test
python -B external_evaluation.py sami
python -B external_evaluation.py chapman
python -B summarize_errors.py
python -B explain_head.py
python -B write_report.py
```
