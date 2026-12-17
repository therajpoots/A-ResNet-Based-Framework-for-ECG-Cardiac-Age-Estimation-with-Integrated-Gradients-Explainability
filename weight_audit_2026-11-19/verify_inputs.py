"""Check every evaluation waveform, ECG ID, age, patient, and fold against PTB-XL v1.0.3."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def verify(split):
    if split == "test" and not (HERE / "targeted_lock.json").exists():
        raise RuntimeError("Lock both models before verifying test inputs.")
    audit = json.loads((HERE / "weight_inspection.json").read_text(encoding="utf-8"))
    data = Path(audit["training_config"]["data_dir"])
    official = pd.read_csv(data / "ptbxl_database.csv", usecols=["ecg_id", "patient_id", "age", "strat_fold", "filename_lr"])
    local = pd.read_csv(ROOT / "outputs/cohort_metadata.csv", usecols=official.columns)
    fold = {"val": 9, "test": 10}[split]
    part = local.loc[local.strat_fold.eq(fold)]
    expected = official[official.strat_fold.eq(fold) & official.age.between(18, 89)].set_index("ecg_id")
    assert part.ecg_id.is_unique and expected.index.is_unique and set(expected.index) == set(part.ecg_id)
    for col in ("patient_id", "age", "strat_fold", "filename_lr"):
        np.testing.assert_array_equal(expected.loc[part.ecg_id, col], part[col])
    cache = np.load(ROOT / "outputs/ptbxl_ecgs_100hz.npy", mmap_mode="r")

    def compare(row):
        signal, info = wfdb.rdsamp(str(data / row.filename_lr))
        assert info["fs"] == 100 and signal.shape == (1000, 12)
        raw = np.nan_to_num(signal.T, nan=0.0).astype(np.float32)
        assert np.isfinite(raw).all() and np.isfinite(cache[row.Index]).all()
        return float(np.max(np.abs(raw - cache[row.Index])))

    with ThreadPoolExecutor(max_workers=6) as pool:
        diffs = list(pool.map(compare, part.itertuples()))
    assert max(diffs) == 0.0, f"Maximum difference from raw WFDB {max(diffs)}"
    with (ROOT / "outputs/cohort_metadata.csv").open("rb") as stream:
        md_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {"split": split, "fold": fold, "records": len(part), "raw_source": str(data),
              "max_waveform_difference_mv": max(diffs), "age_patient_fold_file_id_match": True,
              "metadata_sha256": md_hash}
    (HERE / f"raw_verification_{split}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["val", "test"])
    verify(parser.parse_args().split)
