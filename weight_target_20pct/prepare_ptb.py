"""Prepare native high-resolution PTB-XL ECGs for the CODE backbone."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import wfdb

from study import HERE, SOURCE, physical, code_input, ptb, save_json, sha


def prepare(split):
    if split == "test" and not (HERE / "model_lock.json").exists():
        raise RuntimeError("Freeze model choice before test processing.")
    frame = ptb(split)
    official = pd.read_csv(SOURCE / "ptbxl_database.csv",
                           usecols=["ecg_id", "filename_hr", "age", "patient_id", "strat_fold"]).set_index("ecg_id")
    raw = official.loc[frame.ecg_id]
    for k in ("age", "patient_id", "strat_fold"):
        np.testing.assert_array_equal(frame[k], raw[k])
    files = raw.filename_hr.to_list()
    path = HERE / f"{split}_400.npy"
    temp = HERE / f"{split}_400.partial.npy"
    out = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(len(frame), 12, 4096))

    def read_one(f):
        sig, header = wfdb.rdsamp(str(SOURCE / f))
        assert header["fs"] == 500 and sig.shape == (5000, 12)
        return code_input(physical(sig, header["sig_name"], header["units"]), 500)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(files), 128):
            values = np.stack(list(pool.map(read_one, files[start:start+128])))
            assert np.isfinite(values).all()
            out[start:start+len(values)] = values
            if start % 2048 == 0:
                print(split, start, "/", len(files), flush=True)
    out.flush()
    del out
    temp.replace(path)
    frame[["record_id","patient_id","age","strat_fold","source_row"]].to_csv(HERE / f"{split}_manifest.csv", index=False)
    save_json(f"{split}_400_integrity.json", {"records": len(frame), "shape": [len(frame),12,4096],
              "manifest_sha256": sha(HERE / f"{split}_manifest.csv"), "waveform_sha256": sha(path)})
    print("Ready", path.name, len(frame), flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev","test"])
    prepare(parser.parse_args().split)
