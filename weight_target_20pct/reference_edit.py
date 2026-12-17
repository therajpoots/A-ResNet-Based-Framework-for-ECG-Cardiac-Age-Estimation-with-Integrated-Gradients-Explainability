"""Direct interventions inspired by failure-direction editing, with negative controls."""

import argparse
import numpy as np
import pandas as pd
import torch

from encoders import model_for, device_setup
from study import HERE, ROOT, ptb, save_json, sha


# For independent leads I and II, rows express I, II, III, aVR, aVL and aVF.
B=np.array([[1,0],[0,1],[-1,1],[-.5,-.5],[1,-.5],[-.5,1]],dtype=np.float64)
P=B@np.linalg.inv(B.T@B)@B.T
HEAD_START=1+2*128+2*256


def head_data(split):
    features=np.load(HERE/f"{split}_base_features.npy",mmap_mode="r")
    return np.asarray(features[:,HEAD_START:HEAD_START+512]),np.asarray(features[:,0])


def head_edit(state,h,original,age,sham):
    # Match over- and underestimates at similar original predicted ages.
    # Labels identify example groups. The edit magnitude comes entirely from existing readout weights.
    rng=np.random.default_rng(7642)
    e=age-original
    bins=np.floor(original/5).astype(int)
    mean=h.mean(axis=0,dtype=np.float64)
    sd=h.std(axis=0,dtype=np.float64).clip(.03)
    z=(h-mean)/sd
    contrasts,counts=[],[]
    for bin_id in np.unique(bins):
        ix=np.flatnonzero(bins==bin_id)
        residual=rng.permutation(e[ix]) if sham else e[ix]
        under=ix[residual>=5]
        over=ix[residual<=-5]
        if min(len(under),len(over))>=5:
            contrasts.append(z[under].mean(0)-z[over].mean(0))
            counts.append(min(len(under),len(over)))
    d=np.average(contrasts,axis=0,weights=counts)
    ids=np.argsort(-np.abs(d),kind="stable")[:16]
    old=state["fc.weight"].numpy().ravel().astype(np.float64)
    readout=old[ids]*sd[ids]
    v=d[ids]-readout*(np.dot(d[ids],readout)/max(np.dot(readout,readout),1e-15))
    normalized_change=.5*np.linalg.norm(readout)*v/max(np.linalg.norm(v),1e-15)
    delta=np.zeros_like(old)
    delta[ids]=normalized_change/sd[ids]
    result={k:t.clone() for k,t in state.items()}
    result["fc.weight"]+=torch.tensor(delta,dtype=torch.float32)[None]
    result["fc.bias"]-=float(np.dot(delta,mean))
    detail={"selected_channels_zero_based":ids.tolist(),"weight_deltas":delta[ids].tolist(),
            "bias_delta":float(-np.dot(delta,mean)),"matched_bins":len(counts),"diagnostic_ecgs":len(age)}
    return result,detail


def stem_edit(state,sham=False):
    result={k:t.clone() for k,t in state.items()}
    base=state["conv1.weight"].numpy().astype(np.float64)
    limb=base[:,:6,:]
    clean=np.einsum("ij,ojt->oit",P,limb)
    delta=clean-limb
    if sham:
        rng=np.random.default_rng(516)
        q,_=np.linalg.qr(rng.normal(size=(6,6)))
        random_direction=np.einsum("ij,ojt->oit",q[:,:2]@q[:,:2].T,limb)-limb
        for row in range(len(limb)):
            random_direction[row]*=np.linalg.norm(delta[row])/np.linalg.norm(random_direction[row])
        delta=random_direction
    result["conv1.weight"][:,:6,:]+=torch.tensor(delta,dtype=torch.float32)
    return result,{"fraction_limb_kernel_squared_norm_in_null_space":float(np.sum((limb-clean)**2)/np.sum(limb**2)),
                   "changed_learned_entries":int((result["conv1.weight"]!=state["conv1.weight"]).sum())}


@torch.inference_mode()
def predict(state,x):
    model=model_for("base").eval()
    model.load_state_dict(state)
    device=next(iter(state.values())).device
    model.to(device)
    return np.concatenate([model(torch.tensor(x[i:i+32],device=device,dtype=torch.float32)).cpu().numpy()
                           for i in range(0,len(x),32)])


def save_state(name,state,detail):
    torch.save({"model_state_dict":state,"edit":name,"architecture":"utils.model.ResNet1D_AgePredictor",
                "input_hz":100,"details":detail}, HERE/(name+".pth"))


def run_dev():
    torch.set_num_threads(4)
    frame=ptb("dev")
    tr=frame[frame.strat_fold.le(8)].drop_duplicates("patient_id").sample(2048,random_state=274).index.to_numpy()
    va=np.flatnonzero(frame.strat_fold.to_numpy()==9)
    h,base=head_data("dev")
    state=model_for("base").eval().state_dict()
    w=state["fc.weight"].numpy().ravel()
    np.testing.assert_allclose(h[tr]@w+float(state["fc.bias"]),base[tr],atol=1e-4,rtol=0)
    raw=np.load(ROOT/"outputs/ptbxl_ecgs_100hz.npy",mmap_mode="r")
    x=raw[frame.source_row.to_numpy()[va]]
    train_x=raw[frame.source_row.to_numpy()[tr[:96]]].copy()
    rng=np.random.default_rng(741)
    phase=rng.uniform(0,2*np.pi,(96,6,1))
    freq=rng.uniform(.5,3.0,(96,6,1))
    waves=np.sin(2*np.pi*freq*np.arange(1000)[None,None,:]/100.+phase)
    noise=np.einsum("ij,njt->nit",np.eye(6)-P,waves)
    noise*=.05/np.sqrt(np.mean(noise**2,axis=(1,2),keepdims=True))
    noisy=train_x.copy()
    noisy[:,:6,:]+=noise.astype(np.float32)
    stress={}
    for name,st in [("supplied",state),("limb_projection",stem_edit(state)[0]),("limb_sham",stem_edit(state,True)[0])]:
        shift=predict(st,noisy)-predict(st,train_x)
        stress[name]={"median_absolute_prediction_shift_years":float(np.median(np.abs(shift))),
                      "maximum_absolute_prediction_shift_years":float(np.max(np.abs(shift)))}
    assert stress["limb_projection"]["maximum_absolute_prediction_shift_years"]<.001
    ages=frame.age.to_numpy()
    result_frame=pd.DataFrame({"ecg_id":frame.ecg_id.iloc[va].to_numpy(),"age":ages[va],"original":base[va]})
    for name,sham in [("limb_projection",False),("limb_sham",True)]:
        st,detail=stem_edit(state,sham)
        result_frame[name]=predict(st,x)
        if not sham:
            save_state(name,st,detail)
    detail_head={}
    for name,sham in [("contrast_head",False),("head_sham",True)]:
        st,detail=head_edit(state,h[tr],base[tr],ages[tr],sham)
        pred=h@st["fc.weight"].numpy().ravel()+float(st["fc.bias"])
        result_frame[name]=pred[va]
        if not sham:
            detail_head=detail
            np.save(HERE/"dev_contrast_head_pred.npy",pred)
            save_state(name,st,detail)
    result_frame.to_csv(HERE/"reference_validation.csv",index=False)
    save_json("reference_interventions.json",{
        "source":"https://rikiyat.github.io/blog/weight-space-programming/",
        "source_type":"November 2026 research blog",
        "limb_projection":stem_edit(state)[1],"synthetic_null_space_stress":stress,
        "contrast_head":detail_head,"validation_mae":{k:float(np.abs(result_frame[k]-result_frame.age).mean())
          for k in ("original","limb_projection","limb_sham","contrast_head","head_sham")},
        "limb_sha256":sha(HERE/"limb_projection.pth"),"head_sha256":sha(HERE/"contrast_head.pth")})
    print("Reference intervention validation MAEs",{k:round(float(np.abs(result_frame[k]-result_frame.age).mean()),4)
          for k in result_frame.columns[2:]},flush=True)


def score(split):
    if not (HERE/"model_lock.json").exists():
        raise RuntimeError("Freeze before evaluating.")
    dev=device_setup()
    h,_=head_data(split)
    head=torch.load(HERE/"contrast_head.pth",weights_only=True)["model_state_dict"]
    np.save(HERE/f"{split}_contrast_head_pred.npy",h@head["fc.weight"].numpy().ravel()+float(head["fc.bias"]))
    s=torch.load(HERE/"limb_projection.pth",weights_only=True)["model_state_dict"]
    model=model_for("base").eval().to(dev)
    model.load_state_dict(s)
    if split=="test":
        x=np.load(ROOT/"outputs/ptbxl_ecgs_100hz.npy",mmap_mode="r")
        rows=ptb(split).source_row.to_numpy()
    else:
        x=np.load(HERE/f"{split}_100.npy",mmap_mode="r")
        rows=np.arange(len(x))
    with torch.inference_mode():
        p=np.concatenate([model(torch.tensor(x[rows[i:i+64]],device=dev)).cpu().numpy() for i in range(0,len(rows),64)])
    np.save(HERE/f"{split}_limb_projection_pred.npy",p)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split")
    split=p.parse_args().split
    run_dev() if split=="dev" else score(split)
