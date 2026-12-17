"""Full PTB-XL coverage and prespecified-cohort pooled descriptive metrics."""
import json
import numpy as np
import pandas as pd
from study import HERE,ptb,save_json
from selection import predictions


def ptb_coverage(lock,bands):
    dev=ptb("dev")[["record_id","patient_id","strat_fold","age"]].copy()
    pred=predictions("dev")
    dev["base"]=pred["base"]
    dev["selected"]=pred[lock["winner"]]
    dev["compact_selected"]=pred[lock["compact_winner"]]
    test=pd.read_csv(HERE/"test_predictions.csv",usecols=["record_id","patient_id","age","base","selected","compact_selected"])
    test["strat_fold"]=10
    table=pd.concat([dev,test],ignore_index=True).sort_values("record_id")
    assert table.record_id.is_unique and table.notna().all().all() and len(table)==21373
    table.to_csv(HERE/"ptb_all_selected_predictions.csv",index=False)
    rows=[]
    splits={"Training folds 1–8 (in-sample)":table.strat_fold.le(8),"Validation fold 9 (development)":table.strat_fold.eq(9),
            "Test fold 10":table.strat_fold.eq(10),"All PTB-XL folds (mixed roles)":table.strat_fold.gt(0)}
    for label,mask in splits.items():
        d=table[mask]
        for group,g in [("All",d),*[(f"{a}–{b}",d[d.age.between(a,b)]) for a,b in bands]]:
            baseline=np.abs(g.base-g.age).mean()
            final=np.abs(g.selected-g.age).mean()
            rows.append({"partition":label,"age_band":group,"ecgs":len(g),"patients":g.patient_id.nunique(),
                         "original_mae":baseline,"selected_mae":final,"reduction_percent":100*(1-final/baseline)})
    out=pd.DataFrame(rows)
    out.to_csv(HERE/"ptb_partition_metrics.csv",index=False)
    return out


def pooled(datasets):
    rng=np.random.default_rng(381540)
    total=np.zeros(3,dtype=np.float64)
    draws=np.zeros((5000,3),dtype=np.float64)
    equal=[]
    for split,f in datasets.items():
        key="patient_id" if "patient_id" in f else "record_id"
        ids=pd.factorize(f[key],sort=True)[0]
        counts=np.bincount(ids)
        e=np.stack([np.abs(f.base-f.age),np.abs(f.selected-f.age)],axis=1)
        sums=np.column_stack([np.bincount(ids,weights=e[:,0]),np.bincount(ids,weights=e[:,1]),counts])
        total+=sums.sum(0)
        equal.append(e.mean(0))
        for j in range(0,len(draws),32):
            n=min(32,len(draws)-j)
            take=rng.integers(0,len(counts),size=(n,len(counts)))
            draws[j:j+n]+=sums[take].sum(1)
    old,new=total[:2]/total[2]
    gain=100*(1-new/old)
    ci=np.quantile(100*(1-draws[:,1]/draws[:,0]),[.025,.975])
    macro=np.mean(equal,axis=0)
    out={"evaluation_recordings":int(total[2]),"cohorts":list(datasets),"original_mae":float(old),
         "selected_mae":float(new),"reduction_percent":float(gain),"paired_pct_ci95":ci.tolist(),
         "bootstrap":"5000 cohort-stratified paired replicates, patient clusters for PTB and record IDs for external sources",
         "equal_cohort_original_mae":float(macro[0]),"equal_cohort_selected_mae":float(macro[1]),
         "equal_cohort_reduction_percent":float(100*(1-macro[1]/macro[0]))}
    save_json("pooled_evaluation.json",out)
    return out
