# Direct weight editing versus transfer learning for ECG age estimation

Code, locked protocols, per-ECG predictions and result tables for the study

> **Direct Weight Editing by a Language-Model Agent Versus Transfer Learning for ECG-Based Age Estimation: A Locked-Protocol Evaluation**
> R.T. Khalid, K.U. Wara, S. Faisal, M. Salamat, A. Alber and S. Abdullah (manuscript in preparation for *Machine Learning and Knowledge Extraction*).

The study asked whether a language-model coding agent (GPT-6.2 Astra) can improve a trained ResNet-1D that estimates chronological age from 12-lead ECGs by editing its weights directly, without gradient training, and how such edits compare with transfer learning from pretrained ECG encoders when both are selected under the same locked protocol.

## Main results

Candidates were selected on PTB-XL fold 9 and frozen (SHA-256 hashes) before a single evaluation on PTB-XL fold 10 (2,151 ECGs) and three external cohorts (11,918 ECGs).

| Model | Fold-10 MAE (years) | Change |
| --- | --- | --- |
| Supplied ResNet-1D | 8.254 | reference |
| 75/25 checkpoint interpolation (best direct edit) | 8.166 | −1.1% |
| Agent's diagnostic edit of 16 readout weights | 8.229 | −0.3% (worse in SaMi-Trop) |
| Physics-informed limb-lead projection | 8.254 | none; exact invariance to non-physiological limb-lead noise |
| Transfer fusion of pretrained encoders | 6.931 | −16.0% (target of 20% not met) |

External MAE reductions by the transfer model were 9.9% (LUDB), 10.8% (Chapman–Shaoxing) and 15.8% (SaMi-Trop). Additional analyses cover age-dependent bias (regression to the mean) and its correction, error and calibration by sex, and population-level integrated-gradient attributions with stability, faithfulness and randomization checks.

## Repository layout

| Path | Contents |
| --- | --- |
| `weight_audit_2026-11-19/` | Experiment A: rule-based edits (checkpoint interpolation, late-filter edits, readout sign repair), protocol, results and per-ECG predictions. See `RESULTS.md`. |
| `weight_target_20pct/` | Experiment B: the agent's diagnostic readout edit, the limb-lead projection, closed-form readout refits and the transfer-learning comparators. Protocol (`PROTOCOL.md`, `model_lock.json`), scripts, results, per-ECG predictions and fitted heads (`models/`). See `REPRODUCE.md` and `INFERENCE.md`. |
| `make_weight_editing_paper/analysis/` | `reviewer_analyses.py` (age-bias correction, sex subgroups), `ig_xai_analysis.py` and `xai_models.py` (integrated gradients), and their result tables (`xai/`). |
| `make_weight_editing_paper/make_figures.py` | Regenerates Figures 1–8 of the manuscript from the result files. |
| `utils/model.py` | ResNet-1D architecture of the supplied network. |
| `outputs/cohort_metadata.csv`, `splits/` | PTB-XL eligibility (ages 18–89 years) and the patient-level fold assignment. |
| `provenance/` | Session provenance of the agent's edit and a bit-exact independent replay. |
| `weight_target_20pct/upstream_*` | Third-party model code as git submodules (CODE age model, Beat-Age, ECGFounder) at the revisions used. |

## Data (not included)

- PTB-XL v1.0.3: https://doi.org/10.13026/kfzx-aw45 (set `PTBXL_ROOT`; the 100 Hz waveform cache `outputs/ptbxl_ecgs_100hz.npy` is rebuilt from it)
- LUDB v1.0.1: https://doi.org/10.13026/eegm-h675 (`weight_target_20pct/assets/ludb-1.0.1.zip`)
- Chapman–Shaoxing: https://doi.org/10.6084/m9.figshare.c.4560497 (`WFDB_ChapmanShaoxing/`)
- SaMi-Trop: https://doi.org/10.5281/zenodo.4905618 (`sami/`)

## Model weights (not included)

Checkpoints are not stored in git because of their size (33–353 MB each). The supplied and edited ResNet-1D checkpoints are available from the authors and will be deposited with a persistent identifier on publication. Third-party weights are obtained from their authors: [CODE age model](https://zenodo.org/records/4892365), [Beat-Age](https://huggingface.co/chiangfish/beat-age) and [ECGFounder](https://huggingface.co/PKUDigitalHealth/ECGFounder). `weight_target_20pct/fetch_public.py` retrieves and checks the public archives.

## Reproduction

```bash
git clone --recurse-submodules <this repository>
pip install -r requirements.txt          # Python 3.12; PyTorch 2.6 with CUDA 12.4 was used for the networks
```

1. Experiment A: `weight_audit_2026-11-19/run_experiment.py` and `localize.py` (results in `RESULTS.md`).
2. Experiment B: follow `weight_target_20pct/REPRODUCE.md` (development, `selection.py lock`, frozen evaluation and `report_results.py`).
3. Age-bias and subgroup analyses: `python make_weight_editing_paper/analysis/reviewer_analyses.py`.
4. Attributions (GPU recommended, about 30 minutes on a 4 GB laptop GPU): `python make_weight_editing_paper/analysis/ig_xai_analysis.py`.
5. Figures: `python make_weight_editing_paper/make_figures.py`.

## Use of artificial intelligence

GPT-6.2 Astra (OpenAI), operating as a coding agent, wrote and executed the diagnostic readout edit in Experiment B; `provenance/` documents this and its independent replay. Parts of the analysis code and documentation were prepared with AI assistance and checked by the authors.

## Previous version

The notebooks of the earlier ResNet/integrated-gradients study are preserved under the tag `v1.0-notebooks`.

## License

MIT (see `LICENSE`). Third-party code in the submodules keeps its own license.
