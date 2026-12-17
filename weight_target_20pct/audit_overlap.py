"""Check for identical standardized waveform fingerprints across development and evaluation."""
import hashlib
import numpy as np
import pandas as pd
from study import HERE,ptb,save_json


def hashes(split):
    data=np.load(HERE/f"{split}_400.npy",mmap_mode="r")
    values=[]
    for start in range(0,len(data),32):
        x=np.array(data[start:start+32],dtype=np.float32)
        x-=x.mean(-1,keepdims=True)
        rms=np.sqrt(np.mean(np.square(x),axis=(1,2),keepdims=True)).clip(1e-7)
        q=np.rint(np.clip(x/rms,-50,50)*500).astype("<i2")
        values.extend(hashlib.sha256(v.tobytes()).hexdigest() for v in q)
    return np.array(values)


def run():
    assert (HERE/"model_lock.json").exists()
    dev=ptb("dev")
    h=hashes("dev")
    train=set(h[dev.strat_fold.le(8)])
    valid=set(h[dev.strat_fold.eq(9)])
    result={"train_validation_identical_fingerprints":len(train&valid),"cohorts":{}}
    known=train|valid
    for split in ("test","ludb","chapman","sami"):
        f=pd.read_csv(HERE/f"{split}_predictions.csv")
        v=hashes(split)
        assert len(v)==len(f)
        overlap=np.array([t in known for t in v])
        keep=~overlap
        result["cohorts"][split]={"recordings":len(f),"duplicates_with_development":int(overlap.sum()),
            "repeated_fingerprints_within_cohort":len(v)-len(set(v)),
            "original_mae_excluding_development_matches":float(np.abs(f.base[keep]-f.age[keep]).mean()),
            "selected_mae_excluding_development_matches":float(np.abs(f.selected[keep]-f.age[keep]).mean())}
    result["method"]="Matches require identical SHA-256 hashes of the 400 Hz waveform after per-lead centering, joint RMS normalization and rounding to 0.002 normalized units. This detects identical standardized waveforms, not other visits or every near-duplicate."
    save_json("waveform_overlap.json",result)


if __name__=="__main__":
    run()
