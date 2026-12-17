"""Adapt the pretrained UKB beat encoder using ECG-level chronological ages."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
from beat_transfer import templates,get_beat_model
from encoders import device_setup
from study import HERE,ptb,save_json


def cache():
    x=np.load(HERE/"dev_400.npy",mmap_mode="r")
    temp=HERE/"dev_templates.partial.npy"
    out=np.lib.format.open_memmap(temp,mode="w+",dtype=np.float16,shape=(len(x),3,12,512))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j in range(0,len(x),64):
            f=np.stack(list(pool.map(templates,x[j:j+64])))
            assert np.isfinite(f).all() and np.abs(f).max()<65504
            out[j:j+len(f)]=f
    out.flush()
    del out
    temp.replace(HERE/"dev_templates.npy")
    print("Cached beat templates",len(x),flush=True)


@torch.inference_mode()
def batch_prediction(model,vals,dev):
    x=torch.tensor(vals,device=dev,dtype=torch.float32).reshape(-1,12,512)
    return model(x)[0].reshape(-1,3).mean(1).cpu().numpy()


@torch.inference_mode()
def infer(model,data,rows,dev):
    model.eval()
    return np.concatenate([batch_prediction(model,data[rows[j:j+32]],dev) for j in range(0,len(rows),32)])


def train():
    dev=device_setup(915)
    model=get_beat_model().to(dev)
    m=ptb("dev")
    y=m.age.to_numpy(np.float32)
    val=m.strat_fold.to_numpy()==9
    reserved=np.array([int.from_bytes(hashlib.sha256(f"cardiac-age-v1|{p}".encode()).digest()[:8],"big")%3==0 for p in m.patient_id])
    tr=np.flatnonzero(~val)
    sc=np.flatnonzero(val&~reserved)
    data=np.load(HERE/"dev_templates.npy",mmap_mode="r")
    rng=np.random.default_rng(915)
    opt=torch.optim.AdamW([{"params":[p for n,p in model.named_parameters() if not n.startswith("dense.")],"lr":.00012},
                           {"params":model.dense.parameters(),"lr":.0004}],weight_decay=.001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,16,eta_min=8e-6)
    best=float(np.abs(infer(model,data,sc,dev)-y[sc]).mean())
    epoch_best=0
    path=HERE/"beat_finetuned.pth"
    torch.save(model.state_dict(),path)
    history=[{"epoch":0,"screen_mae":best}]
    for ep in range(1,17):
        model.train()
        order=rng.permutation(tr)
        for j in range(0,len(order),96):
            ids=order[j:j+96]
            xs=data[ids,rng.integers(0,3,len(ids))]
            x=torch.tensor(xs,device=dev,dtype=torch.float32)*torch.empty(len(xs),1,1,device=dev).uniform_(.87,1.13)
            pred=model(x)[0].flatten()
            opt.zero_grad(set_to_none=True)
            nn.functional.smooth_l1_loss(pred,torch.tensor(y[ids],device=dev),beta=3).backward()
            nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
        sch.step()
        metric=float(np.abs(infer(model,data,sc,dev)-y[sc]).mean())
        assert np.isfinite(metric)
        if metric<best:
            best,epoch_best=metric,ep
            torch.save(model.state_dict(),path)
        history.append({"epoch":ep,"screen_mae":metric})
        save_json("beat_finetuned_history.json",history)
        print("UKB fine-tune",ep,round(metric,3),flush=True)
        if ep-epoch_best>=4:
            break
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    np.save(HERE/"dev_beat_finetuned_pred.npy",infer(model,data,np.arange(len(data)),dev))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["cache","train"])
    a=p.parse_args()
    cache() if a.action=="cache" else train()
