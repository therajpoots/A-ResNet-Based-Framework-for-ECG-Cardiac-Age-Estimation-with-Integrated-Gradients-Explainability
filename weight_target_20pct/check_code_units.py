"""Choose the transfer input gain using only PTB-XL training patients."""

import numpy as np
import sys
import pandas as pd
import torch
from encoders import device_setup, model_for
from study import HERE, ROOT, ptb, save_json


@torch.inference_mode()
def main():
    dev=device_setup()
    model=model_for("code").to(dev).eval()
    frame=ptb("dev")
    people=frame[frame.strat_fold.le(8)].drop_duplicates("patient_id")
    rows=people.sample(n=768,random_state=3321).index.to_numpy()
    x=np.load(HERE/"dev_400.npy",mmap_mode="r")
    scores={}
    for factor in (1.,2.,10.):
        p=np.concatenate([model(torch.from_numpy(x[rows[j:j+24]]).to(dev)*factor).cpu().numpy().ravel()
                          for j in range(0,len(rows),24)])
        scores[str(factor)]=float(np.abs(p-frame.age.to_numpy()[rows]).mean())
    gain=float(min(scores,key=scores.get))
    # Separate engineering control, using author-published model outputs only.
    # No SaMi chronological ages, diagnoses or performance metrics enter this check.
    sys.path.append(str(ROOT/".venv/Lib/site-packages"))
    import h5py
    with h5py.File(ROOT/"sami/exams.hdf5","r") as h:
        sample=torch.tensor(h["tracings"][:8].transpose(0,2,1).copy(),dtype=torch.float32,device=dev)
    archived=pd.read_csv(ROOT/"sami/exams.csv",usecols=["nn_predicted_age"]).nn_predicted_age.to_numpy()[:8]
    diff=float(np.max(np.abs(model(sample).cpu().numpy().flatten()-archived)))
    assert diff<1e-3
    save_json("code_units.json",{"selected_gain":gain,"training_sample_ecgs":len(rows),
              "training_sample_mae":scores,"native_sami_max_discrepancy_years":diff})
    print("CODE gain from training only",gain,scores,flush=True)


if __name__=="__main__":
    main()
