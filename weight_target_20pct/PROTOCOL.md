# ECG age transfer experiment

The comparator is the supplied epoch-17 checkpoint. The primary target is a relative reduction of at least 20% in recording-weighted mean absolute error against recorded chronological age on PTB-XL fold 10. A 30% reduction is the stretch target. All eligible ECGs aged 18 through 89 enter the evaluation. ECG waveforms are the only predictive inputs.

PTB-XL folds 1–8 supply training labels. Fold 9 is the development validation set. Candidate predictions are compared on its prespecified screening patients, with the remaining confirmation patients reported separately using the preceding experiment's patient hash. The selected recipe and its file hashes are frozen before generating any new fold-10 or external model predictions. The previous experiment already examined fold 10, Chapman-Shaoxing and SaMi-Trop. LUDB v1.0.1 is a new external cohort for this series of experiments.

The frozen baselines include the supplied model, the independently trained local fold-4 model, their equal prediction average, and the published CODE age model if the authors' archive checksum verifies. The fold-4 checkpoint trained on folds 2–8 and used fold 1 for early stopping. The other four local cross-validation checkpoints trained on fold 10 and are excluded.

Supervised alternatives use the local and CODE backbones, ECG-derived morphology, regularized prediction heads and adaptation of the high-resolution network. Selection compares individual model families and simple, fixed averages of complementary families. All local fitting uses training folds. Imported checkpoints retain their authors’ learned parameters. Validation can select a penalty, epoch or model. The external cohorts supply no training labels or tuning decisions. Stored clinical ages, heart-age gaps, reports, identifiers and demographic fields are excluded from features.

Evaluation includes absolute and percentage change in overall MAE, paired 95% bootstrap intervals, patient counts when available and the 18–29 through 80–89 age bands. Fold 10 resamples complete patients. External cohorts with a single ECG per subject or recording identifiers use recording-level resampling. Results on external datasets are reported separately, including any deterioration.

## Development additions before freezing

The user authorized transfer learning and fine-tuning while development was in progress. These additions were made during development before scoring the new models on fold 10 or external cohorts. This is a retrospective development protocol.

- Candidate representations include Beat-Age pretrained on UK Biobank and ECGFounder pretrained for diagnostic tasks. The additional families include a kernel readout, boosted trees, and end-to-end fine-tuning of the eligible local donor, the CODE age model and the UKB beat model.
- A secondary compact candidate must retain the supplied checkpoint's architecture. Options include two direct interventions and closed-form corrections to the supplied readout. The donor-alignment objective needs waveforms and donor predictions. The chronology and distillation objectives also use training ages.
- The source labelled as the best model for the primary analysis is selected by screening MAE across the complete fixed list of individuals and equal-weight combinations specified in `selection.py`. The compact model is selected independently on the same screening patients. Both choices are written into a single lock file before the held-out scoring stage.
- Following the user-supplied Takehi and Ahmed references, the direct edits have controls for randomized error labels, incorrect lead identity, equal-magnitude random changes and function-preserving hidden-channel permutations. These measurements are interpretability checks.
- For the physical edit, a descriptive subgroup uses the training 90th percentile of the relative RMS of the six limb leads outside their physiological subspace. Both sides of this waveform-only threshold are reported on each evaluation cohort.
- We disclose baseline replication against prior per-record predictions, approximate numerical agreement between the packaged single-record path and batch evaluation, and duplicate-waveform fingerprints against development. Additional comparisons include the strongest eligible historical donor and the published CODE outputs for native SaMi recordings.
