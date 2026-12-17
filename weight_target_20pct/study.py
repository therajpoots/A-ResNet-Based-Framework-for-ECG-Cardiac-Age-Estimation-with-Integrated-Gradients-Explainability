"""Project paths, patient split audit and signal conventions for the transfer experiment."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREV = ROOT / "weight_audit_2026-11-19"
sys.dont_write_bytecode = True
_audit=PREV/"weight_inspection.json"
SOURCE = Path(os.environ.get("PTBXL_ROOT") or (json.loads(_audit.read_text())["training_config"]["data_dir"]
              if _audit.exists() else ROOT/"data/ptb-xl"))
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def ptb(split):
    frame = pd.read_csv(ROOT / "outputs/cohort_metadata.csv", usecols=["ecg_id", "patient_id", "age", "strat_fold"])
    assert frame.ecg_id.is_unique and frame.notna().all().all() and frame.age.between(18, 89).all()
    frame["patient_id"] = frame.patient_id.astype(int)
    assert frame.groupby("patient_id").strat_fold.nunique().max() == 1
    frame["source_row"] = np.arange(len(frame))
    masks = {"dev": frame.strat_fold < 10, "test": frame.strat_fold == 10}
    frame = frame[masks[split]].reset_index(drop=True)
    frame["record_id"] = frame.ecg_id
    return frame


def physical(signal_in, lead_names, units):
    keys = [n.strip().upper() for n in lead_names]
    indices = [keys.index(n) for n in LEADS]
    factors = {"mv": 1.0, "uv": 0.001, "µv": 0.001, "μv": 0.001, "v": 1000.0}
    scale = np.asarray([factors[units[i].strip().lower()] for i in indices], dtype=np.float32)
    return np.nan_to_num(signal_in[:, indices].T.astype(np.float32), nan=0.0) * scale[:, None]


def highpass(raw, fs):
    sos = signal.butter(2, 0.5, btype="highpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, raw, axis=-1)


def code_input(raw, fs):
    # Physical units are mV; retain 10 s and center-pad to the author's 4096 samples.
    from math import gcd
    g = gcd(400, int(fs))
    x = signal.resample_poly(highpass(raw, fs), 400 // g, int(fs) // g, axis=-1).astype(np.float32)
    if x.shape[-1] > 4096:
        start = (x.shape[-1] - 4096) // 2
        return x[:, start:start+4096]
    n = 4096 - x.shape[-1]
    return np.pad(x, ((0, 0), (n//2, n-n//2)))


def low_input(raw, fs):
    from math import gcd
    g = gcd(100, int(fs))
    x = signal.resample_poly(highpass(raw, fs), 100//g, int(fs)//g, axis=-1)
    if x.shape[-1] != 1000:
        x = signal.resample(x, 1000, axis=-1)
    return np.ascontiguousarray(x, dtype=np.float32)
