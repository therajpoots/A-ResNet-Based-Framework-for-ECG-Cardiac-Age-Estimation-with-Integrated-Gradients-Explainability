# Reproducing the evaluation

The delivered model is ready for inference. The final report, per-record predictions and paired intervals are in this directory. For prediction from a new ECG, see [INFERENCE.md](INFERENCE.md).

## Inputs

The study uses the parent project's `outputs/cohort_metadata.csv`, `outputs/ptbxl_ecgs_100hz.npy`, original and local fold-4 checkpoints, `WFDB_ChapmanShaoxing` and `sami`. Set `PTBXL_ROOT` to the directory containing the official PTB-XL v1.0.3 database CSV and native recordings if running elsewhere. The previous experiment directory is needed to reproduce the prior per-record baseline agreement checks. It is outside the inference path.

Public model source revisions are CODE `f192e49e095708c038e4f430a41ad31fc4d3f8bd`, Beat-Age `4384dad505013c6ea697f1817a33446803eae209` and ECGFounder `04edac702b61c91face519774ddcc0cd712fef23`. The local copies are in `upstream_code_age`, `upstream_beat_age` and `upstream_founder`. The source of the local backbone is `local_architecture.py`. Public archives are retrieved and checked by `fetch_public.py`. [CODE weights](https://zenodo.org/records/4892365), [Beat-Age weights](https://huggingface.co/chiangfish/beat-age), [ECGFounder weights](https://huggingface.co/PKUDigitalHealth/ECGFounder), [LUDB](https://physionet.org/content/ludb/1.0.1/)

The experiment used a CUDA 12.4 PyTorch 2.6 runtime for neural networks and a CPU runtime for WFDB, statistical fitting and auditing. The CPU runtime used PyTorch 2.13, NumPy 2.4.6, SciPy 1.17.1, pandas 2.3.3, scikit-learn 1.9, CatBoost 1.2.10 and WFDB 4.3. The inference package was exercised on CPU. A CUDA-enabled installation can perform the batch extraction.

## Development from source

Perform a new development run in a fresh experiment directory so the delivered model lock, checkpoints and fitted feature projections stay available for comparison. The following order captures the method dependencies. In the illustrative PowerShell commands, `$py` is the full path to the data and statistical Python interpreter and `$netpy` is the full path to the PyTorch interpreter. Both can refer to a single compatible environment.

```powershell
& $py -B fetch_public.py
& $py -B prepare_ptb.py dev
& $netpy -B check_code_units.py
& $netpy -B encoders.py dev base donor code
& $py -B morphology.py dev
& $netpy -B beat_transfer.py dev
& $netpy -B founder.py dev
& $netpy -B adapt.py context local dev
& $netpy -B adapt.py train local
& $netpy -B adapt.py train code
& $netpy -B finetune.py train donor
& $netpy -B finetune.py train code
& $py -B beat_finetune.py cache
& $netpy -B beat_finetune.py train
& $py -B heads.py project dev
& $py -B heads.py ridge
& $py -B heads.py mlp
& $py -B heads.py tree
& $py -B founder_heads.py dev
& $py -B nonlinear.py dev
& $py -B compact_head.py dev
& $py -B reference_edit.py dev
& $py -B reading_controls.py
& $py -B selection.py lock
```

The lock contains hashes for both the original source checkpoints and the inference-only copies in `assets`. These copies contain the original state dictionaries, with training history and optimizer state omitted. The delivered assets also work for a new run.

## Frozen evaluation and reporting

```powershell
& $py -B selection.py verify
& $py -B run_cohorts.py --gpu-python $netpy test ludb sami chapman
& $py -B audit_overlap.py
& $py -B verify_inference.py
& $py -B report_results.py
& $py -B package_model.py
```

Each test and external prediction table includes the recording identifier, observed age, candidate predictions, and columns `selected` and `compact_selected`. Use the identical rows for a paired comparison. The seven reported brackets cover 18–89 years. The overall estimate gives each recording equal weight.
