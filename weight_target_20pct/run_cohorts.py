"""Apply the frozen experiment in full to test and external cohorts."""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from study import HERE,save_json,sha
from selection import predictions,verify


def run(script,*args,python=None):
    subprocess.run([python or sys.executable,"-B","-u",str(HERE/(script+".py")),*args],cwd=HERE,check=True)


def evaluate(split,accelerator,model):
    if not (HERE/f"{split}_manifest.csv").exists() or not (HERE/f"{split}_400.npy").exists():
        run("prepare_ptb" if split=="test" else "prepare_external",split)
    with ThreadPoolExecutor(max_workers=2) as pool:
        gpu=pool.submit(run,"gpu_score",split,python=accelerator)
        if not (HERE/f"{split}_morph_features.npy").exists():
            run("morphology",split)
        gpu.result()
    run("heads","project",split)
    run("heads","score",split)
    run("founder_heads",split)
    run("nonlinear",split)
    run("compact_head",split)
    frame=pd.read_csv(HERE/f"{split}_manifest.csv")
    pred=predictions(split)
    for name,p in pred.items():
        assert len(p)==len(frame) and np.isfinite(p).all(),name
    columns=["record_id","age"]+(["patient_id"] if "patient_id" in frame else [])
    out=pd.concat([frame[columns],pd.DataFrame(pred)],axis=1)
    out["selected"]=out[model["winner"]]
    out["compact_selected"]=out[model["compact_winner"]]
    path=HERE/f"{split}_predictions.csv"
    out.to_csv(path,index=False)
    print("Evaluated",split,len(out),path,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu-python",default=sys.executable)
    p.add_argument("splits",nargs="+",choices=["test","chapman","sami","ludb"])
    a=p.parse_args()
    lock=verify()
    for split in a.splits:
        evaluate(split,a.gpu_python,lock)
