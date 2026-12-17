"""Compare the physical weight edit by waveform inconsistency using a training-derived threshold."""
import numpy as np
import pandas as pd
from study import HERE,ROOT,ptb,save_json
from reference_edit import P


def inconsistency(data,rows):
    result=[]
    null=(np.eye(6)-P).astype(np.float64)
    for j in range(0,len(rows),64):
        x=np.array(data[rows[j:j+64],:6],dtype=np.float64)
        parasitic=null@x
        ratio=np.sqrt(np.square(parasitic).mean(axis=(1,2))/np.maximum(np.square(x).mean(axis=(1,2)),1e-15))
        result.extend(ratio)
    return np.array(result)


def run():
    assert (HERE/"model_lock.json").exists()
    native=np.load(ROOT/"outputs/ptbxl_ecgs_100hz.npy",mmap_mode="r")
    train=ptb("dev").query("strat_fold<9").source_row.to_numpy()
    cut=float(np.quantile(inconsistency(native,train),.90))
    rows=[]
    for split in ("test","ludb","chapman","sami"):
        f=pd.read_csv(HERE/f"{split}_predictions.csv")
        if split=="test":
            ratio=inconsistency(native,ptb("test").source_row.to_numpy())
        else:
            x=np.load(HERE/f"{split}_100.npy",mmap_mode="r")
            ratio=inconsistency(x,np.arange(len(x)))
        for label,mask in [("at_or_below_training_p90",ratio<=cut),("above_training_p90",ratio>cut)]:
            s=f[mask]
            rows.append({"cohort":split,"waveform_inconsistency":label,"ecgs":len(s),"training_p90":cut,
                         "median_ratio":np.median(ratio[mask]) if mask.any() else np.nan,
                         "original_mae":np.abs(s.base-s.age).mean(),"limb_projection_mae":np.abs(s.limb_projection-s.age).mean(),
                         "paired_mae_reduction_years":(np.abs(s.base-s.age)-np.abs(s.limb_projection-s.age)).mean()})
    table=pd.DataFrame(rows)
    table.to_csv(HERE/"lead_consistency_subgroups.csv",index=False)
    return table
