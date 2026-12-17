"""Exercise the public single-record entry point and compare with locked batch evaluation."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from predict_ecg import predict_views,views_from_wfdb
from study import HERE,SOURCE,save_json


def main():
    meta=pd.read_csv(SOURCE/"ptbxl_database.csv",usecols=["ecg_id","filename_hr","filename_lr"]).set_index("ecg_id")
    diffs=[]
    for split in ("test","ludb"):
        table=pd.read_csv(HERE/f"{split}_predictions.csv")
        for i in np.unique(np.linspace(0,len(table)-1,3,dtype=int)):
            row=table.iloc[i]
            rid=int(row.record_id)
            if split=="test":
                record=meta.loc[rid]
                low,high=views_from_wfdb(SOURCE/record.filename_hr,SOURCE/record.filename_lr)
            else:
                low,high=views_from_wfdb(HERE/f"assets/ludb/{rid}")
            with threadpool_limits(limits=3):
                result=predict_views(low,high)
            err=abs(result["predicted_age_years"]-float(row.selected))
            compact_err=abs(result["compact_checkpoint_years"]-float(row.compact_selected))
            base_err=abs(result["supplied_checkpoint_years"]-float(row.base))
            diffs.append({"cohort":split,"record_id":rid,"selected_absolute_difference":err,
                "compact_absolute_difference":compact_err,"baseline_absolute_difference":base_err})
            assert base_err<.001 and compact_err<.001 and err<.03,(split,rid,result,row.selected)
    save_json("inference_parity.json",{"runtime":"CPU single record from WFDB versus GPU/CPU batch from cached waveforms",
        "cases":diffs,"maximum_selected_absolute_difference_years":max(i["selected_absolute_difference"] for i in diffs)})
    print("Verified six raw WFDB predictions",flush=True)


if __name__=="__main__":
    main()
