# ECG age prediction on PTB-XL and three external cohorts

The frozen predictor reduced the mean absolute error for chronological age from **8.2539 to 6.9312 years** on PTB-XL fold 10. The paired reduction was **16.03%** (95% CI 13.91% to 18.06%), equal to 1.323 years (95% CI 1.129 to 1.519).

The 20% target required an MAE of 6.6031 years and the 30% target required 5.7777. The selected recipe was `foundation_fusion`. Its components were `founder_fused`, `founder_mlp`, `founder_tree`, `age_tree`. Its sole input is the 12-lead ECG.

## PTB-XL test error across all prespecified age bands

| Age | ECGs | Patients | Supplied MAE | Selected MAE | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 2,151 | 1,861 | 8.254 | 6.931 | 16.0% |
| 18–29 | 118 | 115 | 10.587 | 7.078 | 33.1% |
| 30–39 | 153 | 140 | 9.713 | 8.049 | 17.1% |
| 40–49 | 237 | 210 | 9.033 | 7.932 | 12.2% |
| 50–59 | 404 | 346 | 7.256 | 6.784 | 6.5% |
| 60–69 | 481 | 422 | 6.896 | 5.704 | 17.3% |
| 70–79 | 452 | 395 | 7.926 | 6.266 | 20.9% |
| 80–89 | 306 | 242 | 9.957 | 8.647 | 13.2% |

Each ECG contributes once to its age band. If each patient instead contributes one mean error, the original MAE is 8.269 and the selected MAE is 6.936 years. The age-band estimates and confidence intervals are descriptive.

## External testing

| Cohort | ECGs | Supplied MAE | Selected MAE | Reduction | 95% CI for reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| PTB-XL fold 10 | 2,151 | 8.254 | 6.931 | 16.03% | 13.91% to 18.06% |
| LUDB | 195 | 9.248 | 8.328 | 9.95% | 2.11% to 17.18% |
| Chapman-Shaoxing | 10,103 | 9.403 | 8.389 | 10.79% | 9.89% to 11.70% |
| SaMi-Trop | 1,620 | 10.600 | 8.922 | 15.83% | 13.87% to 17.73% |

Each external age-band cell gives supplied → selected MAE in years, followed by the number of ECGs.

| Age | LUDB | Chapman-Shaoxing | SaMi-Trop |
| --- | ---: | ---: | ---: |
| 18–29 | 7.24 → 9.80 (35) | 18.47 → 15.27 (466) | 28.98 → 22.57 (4) |
| 30–39 | 6.30 → 7.92 (17) | 13.83 → 11.53 (652) | 20.74 → 16.49 (99) |
| 40–49 | 8.22 → 8.79 (19) | 10.86 → 9.77 (1,214) | 14.77 → 11.47 (291) |
| 50–59 | 5.99 → 5.55 (42) | 8.04 → 7.50 (2,013) | 10.84 → 7.97 (431) |
| 60–69 | 10.19 → 7.10 (48) | 7.62 → 6.44 (2,582) | 6.77 → 6.24 (412) |
| 70–79 | 15.10 → 10.62 (27) | 7.45 → 6.66 (1,834) | 7.19 → 7.61 (304) |
| 80–89 | 19.80 → 16.99 (7) | 10.94 → 10.66 (1,342) | 13.41 → 13.61 (79) |

Pooling each evaluation ECG once gives an MAE of **8.227** versus 9.363 years on 14,069 ECGs, a 12.14% reduction (stratified paired 95% CI 11.39% to 12.91%). Chapman-Shaoxing supplies 71.8% of this pooled sample. Giving each cohort equal weight gives 9.376 versus 8.142 years. [Pooled comparison](pooled_evaluation.json)

The parent project's configured datasets are PTB-XL, Chapman-Shaoxing and SaMi-Trop. LUDB was added as a new external cohort. PTB-XL fold 10, Chapman-Shaoxing and SaMi-Trop had appeared in the earlier checkpoint audit. The new candidates were frozen before generating new predictions for any of these cohorts. The absolute-age reference assesses chronological age. Physiological aging and clinical outcomes were outside this evaluation.

## What the direct edits accomplished

The original network’s six limb-lead input kernels had 18.66% of their squared magnitude outside the two-dimensional subspace defined by Einthoven and Goldberger relations. Projecting them into that subspace gives exact first-layer invariance to additive perturbations in the four orthogonal directions. With synthetic 0.05 mV RMS perturbations on 96 training ECGs, the maximum prediction shift fell from 2.1255 years to 0.00000763. Ordinary fold-10 MAE was 8.2539 years. This intervention tests a specific signal inconsistency. The design follows the failure-direction test in [Takehi et al.](https://rikiyat.github.io/blog/weight-space-programming/).

A second edit changed 16 output-head weights and the bias. The diagnostic used 2,048 training patients with comparable predictions and opposite errors. The fold-10 MAE was 8.2292 years. On fold 9 the edit lowered MAE by 0.0031 years. Within predicted-age bins, 51 of 199 randomly shuffled error assignments yielded an equal or larger gain (empirical one-sided tail fraction 0.26). This gives little evidence that those channels are uniquely faulty.

A function-preserving reordering of 512 middle-block channels changed 3,672,064 stored values. Its maximum prediction difference on all 2,132 validation ECGs was 0.00001526 years. Applying the same limb-lead projection under an incorrect lead order raised validation MAE to 9.134. These controls adapt the audit proposed in [Ahmed, 2026](https://arxiv.org/abs/2611.08070).

| Direct edit on supplied model | Fold-10 MAE | Paired MAE reduction in years | 95% CI |
| --- | ---: | ---: | ---: |
| limb_projection | 8.2539 | 0.0000 | -0.0001 to 0.0002 |
| contrast_head | 8.2292 | 0.0247 | 0.0090 to 0.0410 |
| donor_alignment | 8.1749 | 0.0790 | 0.0289 to 0.1290 |

For the 164 PTB-XL test ECGs above the training 90th percentile of limb-lead inconsistency, the projection changed MAE from 8.7702 to 8.7702 years. The threshold used only training waveform amplitudes. [All natural inconsistency subgroups](lead_consistency_subgroups.csv)

## What contributed to predictive accuracy

The eligible local donor had fold-10 MAE 7.4864. The earlier 75/25 blend reached 8.1655. The single-checkpoint alternative chosen on screening, `donor_alignment`, reached 8.1749 on the same test records. The package includes the fitted original-architecture readout. Unlabeled donor alignment uses training waveforms and donor predictions to fit a ridge correction. It uses no chronological ages in that fitting objective. Validation age labels select its regularization.

| Candidate | Screening MAE | Confirmation MAE | Fold-10 MAE |
| --- | ---: | ---: | ---: |
| base | 7.934 | 8.472 | 8.254 |
| donor | 7.645 | 7.729 | 7.486 |
| local_pair | 7.518 | 7.830 | 7.599 |
| code | 8.600 | 8.736 | 8.376 |
| beat | 11.506 | 11.588 | 11.673 |
| contrast_head | 7.927 | 8.476 | 8.229 |
| limb_projection | 7.934 | 8.472 | 8.254 |
| donor_alignment | 7.912 | 8.456 | 8.175 |
| fused_probe | 7.158 | 7.368 | 7.113 |
| fusion_tree | 7.067 | 7.295 | 7.020 |
| founder_probe | 7.763 | 8.231 | 8.265 |
| founder_mlp | 6.970 | 7.204 | 6.969 |
| founder_tree | 7.038 | 7.251 | 6.958 |
| full_donor | 7.642 | 7.731 | 7.482 |
| full_code | 7.708 | 7.860 | 7.664 |
| beat_finetuned | 8.304 | 8.474 | 8.400 |
| foundation_fusion | 6.967 | 7.172 | 6.931 |

The following paired comparisons put the gain over the supplied checkpoint in context.

| Cohort | Other comparator | Comparator MAE | Selected MAE | Selected model reduction | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: |
| PTB-XL fold 10 | Local fold-4 donor | 7.486 | 6.931 | 7.4% | 5.9% to 8.9% |
| PTB-XL fold 10 | CODE on common waveform | 8.376 | 6.931 | 17.2% | 14.4% to 19.9% |
| PTB-XL fold 10 | Earlier 75/25 blend | 8.166 | 6.931 | 15.1% | 13.2% to 17.1% |
| SaMi-Trop | Published CODE on native SaMi | 9.945 | 8.922 | 10.3% | 7.1% to 13.5% |

## Data, model selection and uncertainty

| Source | Candidate records | Eligible ECGs aged 18–89 |
| --- | ---: | ---: |
| PTB-XL, all folds | 21,799 | 21,373 |
| PTB-XL, fold 10 | 2,198 | 2,151 |
| LUDB | 200 | 195 |
| Chapman-Shaoxing | 10,247 | 10,103 |
| SaMi-Trop | 1,631 | 1,620 |

The full PTB-XL project cohort exactly matched the set of eligible identifiers in the official release. The first two rows above refer to the full dataset and its test fold, respectively.

| PTB-XL partition | ECGs | Supplied MAE | Selected MAE |
| --- | ---: | ---: | ---: |
| Training folds 1–8 (in-sample) | 17,090 | 7.616 | 5.458 |
| Validation fold 9 (development) | 2,132 | 8.128 | 7.041 |
| Test fold 10 | 2,151 | 8.254 | 6.931 |
| All PTB-XL folds (mixed roles) | 21,373 | 7.731 | 5.764 |

The pooled evaluation above includes only PTB-XL fold 10 and the external cohorts. The training and validation predictions also ship with their fold identifiers. [All eligible PTB-XL predictions](ptb_all_selected_predictions.csv), [partition results by age](ptb_partition_metrics.csv)

PTB-XL folds 1–8 supplied 17,090 training recordings from 14,735 patients. Fold 9 supplied 1,363 screening and 769 confirmation recordings, assigned by patient hash. The supplied checkpoint was historically selected on fold 9. The local cross-validation donor trained on folds 2–8, with fold 1 used for validation. Every other local cross-validation checkpoint had trained on fold 10 and was excluded. No PTB-XL patient spans these folds. [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)

Among 35 candidates and fixed equal-weight recipes, screening MAE selected the final model. Local fitting used age labels from folds 1–8. The imported encoders retain their authors’ pretraining. Screening could choose an epoch, a penalty or a model. For this run the primary and external cohort ages were used for eligibility and evaluation. The audit includes every age-eligible record with usable source data, every prespecified age group and every locked candidate. The comparison is retrospective. Prospective validation and clinical utility remain open.

We used the authors’ CODE age network at 400 Hz and verified its implementation against archived model output. For ECGFounder we used the diagnostic network’s intermediate and output representations. For Beat-Age we generated representative standardized beats for its UK Biobank encoder. Candidate heads included robust ridge regression, neural networks, boosted trees, nonlinear kernels and end-to-end fine-tuning. Branch inputs, deviations from upstream preprocessing and seeds are in the runnable scripts. [CODE model and data](https://github.com/antonior92/ecg-age-prediction), [ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder), [Beat-Age](https://github.com/chiangfish/beat-age)

The normal PTB-XL local branch uses the source’s native 100 Hz ECG. The high-resolution branch starts with native 500 Hz mV, applies a zero-phase 0.5 Hz high-pass filter, resamples to 400 Hz and centers the signal in 4,096 samples. CODE receives twice the mV amplitude. The diagnostic encoder uses a globally standardized 5,000-sample view interpolated from the common 400 Hz recording. Chapman and LUDB use source-verified standard lead order and physical mV. SaMi’s low branch reproduces the project’s native-amplitude, trim/filter/resample convention. Its high branch accounts for the source’s twofold physical gain. This cohort-specific preprocessing is relevant to external transport. [SaMi-Trop](https://zenodo.org/records/4905618), [LUDB v1.0.1](https://physionet.org/content/ludb/1.0.1/)

Confidence intervals use 5,000 paired percentile bootstrap samples. Fold 10 resamples whole patients and retains repeat ECGs. The external cohorts resample recording identifiers. Age-group intervals are pointwise. These intervals condition on the fitted models and cohort. They do not quantify retraining or hospital-to-hospital variation.

Standardized waveform fingerprints matched development recordings in 0 of 2,151 PTB-XL fold 10 ECGs, 0 of 195 LUDB ECGs, 0 of 10,103 Chapman-Shaoxing ECGs, 0 of 1,620 SaMi-Trop ECGs. The fingerprint check detects identical standardized arrays. Patient identifiers provide the separate PTB-XL patient-disjointness check. The baseline matched the earlier per-record evaluation to within 0.000019 years. Single-record inference from six raw WFDB records reproduced the selected batch predictions to within 0.000013 years.

Chapman-Shaoxing contained 13 repeat entries under the waveform fingerprint. Keeping the first record for each unique fingerprint gave 9.400 versus 8.388 years, a 10.77% reduction. [Deduplicated sensitivity analysis](chapman_duplicate_sensitivity.json)

## Files

- [Frozen selection and SHA-256 hashes](model_lock.json) and [development candidates](validation_candidates.csv)
- [All age-band estimates and paired intervals](age_group_mae.csv), [estimates at each observed age](each_age_mae.csv), [cohort ablations](cohort_ablation.csv), [stronger comparators](stronger_comparators.csv) and [baseline identity checks](baseline_replication.json)
- Per-ECG predictions for [fold 10](test_predictions.csv), [LUDB](ludb_predictions.csv), [Chapman](chapman_predictions.csv) and [SaMi](sami_predictions.csv)
- [Direct intervention measurements](reference_interventions.json), [individual readout weights before and after](direct_readout_weights.csv), [held-out direct-edit effects](direct_edit_effects.csv) and [permutation controls](reading_controls.json)
- [Portable inference package](ecg_age_model.zip), [usage](INFERENCE.md), [raw-input reproducibility](inference_parity.json) and [duplicate-waveform analysis](waveform_overlap.json)
- [Vector figure](age_performance.svg) and [raster figure](age_performance.png)
