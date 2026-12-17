"""Evaluate the frozen models on all eligible external recordings using the project's preprocessing."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import io, signal

from run_experiment import HERE, ROOT, BATCH, setup, locked_models, predict_batch, digest, write_json


def chapman_stream():
    folder = ROOT / "WFDB_ChapmanShaoxing"
    eligible = []
    files = sorted(folder.glob("*.hea"))
    standard = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    for header in files:
        lines = header.read_text(encoding="utf-8").splitlines()
        comments = {s[1:].split(":", 1)[0].strip(): s.split(":", 1)[1].strip()
                    for s in lines if s.startswith("#") and ":" in s}
        age = pd.to_numeric(comments.get("Age", ""), errors="coerce")
        if not 18 <= age <= 89:
            continue
        line = lines[0].split()
        assert int(line[1]) == 12 and float(line[2]) == 500 and int(line[3]) == 5000
        lead_rows = [s.split() for s in lines[1:13]]
        assert [s[-1].upper() for s in lead_rows] == standard
        assert all(s[2] == "1000/mV" and int(s[4]) == 0 for s in lead_rows)
        eligible.append((header.stem, age))
    records = pd.DataFrame(eligible, columns=["record_id", "age"])
    assert records.record_id.is_unique and len(records) > 0
    b, a = signal.butter(2, 0.5 / (500 / 2), btype="highpass")

    def read_one(rec_id):
        x = io.loadmat(folder / (rec_id + ".mat"), variable_names=["val"])["val"]
        assert x.shape == (12, 5000)
        x = x.astype(np.float32) / 1000.0
        x = signal.filtfilt(b, a, x, axis=-1)
        return signal.resample_poly(x, 1, 5, axis=-1).astype(np.float32)

    def batches():
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(records), BATCH):
                part = records.iloc[start:start+BATCH]
                yield np.stack(list(pool.map(read_one, part.record_id)))
    return records, batches(), len(files)


def sami_stream():
    try:
        import h5py
    except ModuleNotFoundError:
        # The existing GPU interpreter can use the project's matching CPython 3.12 h5py.
        sys.path.append(str(ROOT / ".venv/Lib/site-packages"))
        import h5py
    folder = ROOT / "sami"
    metadata = pd.read_csv(folder / "exams.csv", usecols=["exam_id", "age"])
    assert metadata.exam_id.is_unique and metadata.age.notna().all()
    keep = metadata.index[metadata.age.between(18, 89)].to_numpy()
    records = metadata.iloc[keep].rename(columns={"exam_id": "record_id"}).reset_index(drop=True)
    b, a = signal.butter(2, 0.5 / (400 / 2), btype="highpass")

    def prepare(x):
        nonzero = np.flatnonzero(np.any(x != 0, axis=1))
        if len(nonzero):
            x = x[nonzero[0]:nonzero[-1]+1]
        x = signal.filtfilt(b, a, x, axis=0)
        return signal.resample(x, 1000, axis=0).T.astype(np.float32)

    def batches():
        with h5py.File(folder / "exams.hdf5", "r") as handle:
            tracings = handle["tracings"]
            # The source HDF contains tracings only and uses exams.csv row order.
            assert tracings.shape == (len(metadata), 4096, 12)
            for start in range(0, len(keep), BATCH):
                yield np.stack([prepare(tracings[int(i)]) for i in keep[start:start + BATCH]])
    return records, batches(), len(metadata)


def evaluate(cohort):
    device = setup()
    models = locked_models(device)
    records, batches, raw_n = {"chapman": chapman_stream, "sami": sami_stream}[cohort]()
    by_model = {name: [] for name in models}
    for batch_no, data in enumerate(batches, start=1):
        for name, model in models.items():
            by_model[name].append(predict_batch(model, data, device))
        if batch_no % 40 == 0:
            print(cohort, min(batch_no*BATCH, len(records)), "/", len(records), flush=True)
    for name, pred in by_model.items():
        records[name + "_age_prediction"] = np.concatenate(pred)
        records[name + "_absolute_error"] = (records[name + "_age_prediction"] - records.age).abs()
    path = HERE / (cohort + "_predictions.csv")
    records.to_csv(path, index=False)
    write_json(HERE / (cohort + "_integrity.json"), {
        "raw_records": raw_n, "eligible_paired_records": len(records), "age_min": float(records.age.min()),
        "age_max": float(records.age.max()), "predictions_sha256": digest(path),
        "targeted_sha256": digest(HERE / "targeted_model.pth"), "original_model_only_uses_waveforms": True,
        "preprocessing": "scripts/evaluate_chapman.py" if cohort == "chapman" else "scratch/run_sami_validation.py",
        "device": str(device),
    })
    print(cohort, len(records), records.filter(like="absolute_error").mean().to_dict(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=["chapman", "sami"])
    evaluate(parser.parse_args().cohort)
