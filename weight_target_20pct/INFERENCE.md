# Predict chronological age from a 12-lead ECG

Extract the entire inference ZIP into a directory. The model weights, source implementations, feature projections and selected readouts are included. Use Python 3.11 or newer with a compatible PyTorch installation. A CPU is sufficient. These commands run from the extracted directory.

```powershell
python -m pip install -r requirements-inference.txt
python -B predict_ecg.py --wfdb "C:/ECG/example"
```

Supply the basename of a WFDB record with its header and signal files together. The loader reads the sampling rate, lead names and physical units. Use a roughly 10-second standard 12-lead ECG acquired at 400 or 500 Hz where possible. The evaluation population spanned ages 18–89. Chronological age, diagnoses and demographic fields are never inference inputs.

PTB-XL supplies two synchronized versions of each recording. Pass both to reproduce the benchmark's native local branch.

```powershell
python -B predict_ecg.py --wfdb "C:/ptb-xl/records500/00000/00009_hr" --low-wfdb "C:/ptb-xl/records100/00000/00009_lr"
```

For a NumPy waveform, save an array with shape `(12, samples)`, physical mV, and lead order I, II, III, aVR, aVL, aVF, V1–V6. For a single acquisition, the program derives both sampling-rate views.

```powershell
python -B predict_ecg.py --npy "C:/ECG/waveform.npy" --fs 500
```

The JSON output includes the selected model's age estimate, the supplied checkpoint's estimate, and the compact original-architecture alternative. Values are years. A chronological-age prediction does not establish biological aging or an individual diagnosis.

`model_lock.json` records the selected candidate, its constituent models and the development experiment's provenance. `inference_files.json` lists SHA-256 hashes for the files required for this predictor. External source implementations and licenses are included. The frozen model uses public components from [Lima et al.](https://github.com/antonior92/ecg-age-prediction), [ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder) and [Beat-Age](https://github.com/chiangfish/beat-age).
