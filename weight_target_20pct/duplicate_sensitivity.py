"""Evaluate the sensitivity of the Chapman estimate to repeated waveform fingerprints."""
import numpy as np
import pandas as pd
from audit_overlap import hashes
from study import HERE,sha,save_json


def run():
    f=pd.read_csv(HERE/"chapman_predictions.csv")
    fingerprints=hashes("chapman")
    assert len(f)==len(fingerprints)
    f["fingerprint"]=fingerprints
    by=f.groupby("fingerprint").age.agg(["size","nunique"])
    single=f.drop_duplicates("fingerprint",keep="first")
    a=float(np.abs(single.base-single.age).mean())
    b=float(np.abs(single.selected-single.age).mean())
    details={"all_records":len(f),"unique_fingerprints":len(single),"repeated_groups":int(by["size"].gt(1).sum()),
             "repeat_groups_with_different_labels":int(by["nunique"].gt(1).sum()),
             "supplied_mae_after_deduplication":a,"selected_mae_after_deduplication":b,
             "reduction_percent_after_deduplication":100*(1-b/a),"rule":"first record in the original sorted header order per identical fingerprint",
             "prediction_sha256":sha(HERE/"chapman_predictions.csv")}
    save_json("chapman_duplicate_sensitivity.json",details)
    return details


if __name__=="__main__":
    print(run(),flush=True)
