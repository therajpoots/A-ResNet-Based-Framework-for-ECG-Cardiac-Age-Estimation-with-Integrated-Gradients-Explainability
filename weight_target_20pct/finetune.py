"""End-to-end ECG-only adaptation with patient-disjoint epoch selection."""
import argparse
import hashlib
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from encoders import HERE,ROOT,model_for,device_setup
from study import ptb,save_json


def arrays(family,split):
    if family=="code":
        x=np.load(HERE/f"{split}_400.npy",mmap_mode="r")
        return x,np.arange(len(x))
    if split in ("dev","test"):
        return np.load(ROOT/"outputs/ptbxl_ecgs_100hz.npy",mmap_mode="r"),ptb(split).source_row.to_numpy()
    x=np.load(HERE/f"{split}_100.npy",mmap_mode="r")
    return x,np.arange(len(x))


def shift(x,n):
    if n==0:
        return x
    if n>0:
        return F.pad(x[:,:,:-n],(n,0))
    return F.pad(x[:,:,-n:],(0,-n))


def forward_views(net,x,family):
    d=32 if family=="code" else 8
    return torch.stack([net(shift(x,s)).reshape(-1) for s in (-d,0,d)]).mean(0)


@torch.inference_mode()
def predict(net,x,rows,device,family,tta=True):
    net.eval()
    preds=[]
    batch=32 if family=="code" else 96
    gain=2. if family=="code" else 1.
    for i in range(0,len(rows),batch):
        w=torch.from_numpy(x[rows[i:i+batch]]).to(device)*gain
        pred=forward_views(net,w,family) if tta else net(w).reshape(-1)
        preds.append(pred.cpu().numpy())
    return np.concatenate(preds)


def train(family):
    dev=device_setup(219)
    net=model_for(family).to(dev)
    m=ptb("dev")
    x,rows=arrays(family,"dev")
    val=m.strat_fold.to_numpy()==9
    held=np.array([int.from_bytes(hashlib.sha256(f"cardiac-age-v1|{p}".encode()).digest()[:8],"big")%3==0 for p in m.patient_id])
    tr,sc=np.flatnonzero(~val),np.flatnonzero(val&~held)
    y=torch.tensor(m.age.to_numpy(np.float32),device=dev)
    ysc=m.age.to_numpy()[sc]
    high=family=="code"
    epoch_limit=8 if high else 12
    bs=16 if high else 64
    gain=2. if high else 1.
    head=net.lin if high else net.fc
    head_pars=list(head.parameters())
    body=[v for v in net.parameters() if all(v is not h for h in head_pars)]
    opt=torch.optim.AdamW([{"params":body,"lr":1.5e-5 if high else 5e-5},
                           {"params":head_pars,"lr":8e-5 if high else 1.3e-4}],weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epoch_limit,eta_min=3e-6)
    if high:
        for layer in net.modules():
            if isinstance(layer,nn.Dropout):
                layer.p=.12
    rng=np.random.default_rng(219)
    path=HERE/f"full_{family}.pth"
    best=float(np.abs(predict(net,x,rows[sc],dev,family)-ysc).mean())
    epbest=0
    history=[{"epoch":0,"screen_mae":best}]
    torch.save(net.state_dict(),path)
    for ep in range(1,epoch_limit+1):
        start=time.monotonic()
        net.train()
        if high:
            # Native CODE has large residual scales. Keep pretrained BatchNorm statistics.
            for layer in net.modules():
                if isinstance(layer,nn.BatchNorm1d):
                    layer.eval()
        order=rng.permutation(tr)
        for k in range(0,len(order),bs):
            ids=order[k:k+bs]
            w=torch.from_numpy(x[rows[ids]]).to(dev)*gain
            stretch=32 if high else 8
            w=shift(w,int(rng.integers(-stretch,stretch+1)))
            w=w*torch.empty(len(w),1,1,device=dev).uniform_(.85,1.15)
            w=w+torch.randn_like(w)*(.009*gain)
            opt.zero_grad(set_to_none=True)
            p=net(w).reshape(-1)
            loss=F.smooth_l1_loss(p,y[ids],beta=3.)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        sched.step()
        v=float(np.abs(predict(net,x,rows[sc],dev,family)-ysc).mean())
        if not np.isfinite(v):
            raise RuntimeError("Nonfinite fine-tuning prediction")
        if v<best:
            best,epbest=v,ep
            torch.save(net.state_dict(),path)
        history.append({"epoch":ep,"screen_mae":v,"seconds":round(time.monotonic()-start,1)})
        save_json(f"full_{family}_history.json",history)
        print(family,"end-to-end epoch",ep,"MAE",round(v,4),"best",round(best,4),"seconds",history[-1]["seconds"],flush=True)
        if ep-epbest>=4:
            break
    score(family,"dev")


def score(family,split):
    if split!="dev" and not (HERE/"model_lock.json").exists():
        raise RuntimeError("Freeze before scoring")
    dev=device_setup()
    net=model_for(family).to(dev)
    net.load_state_dict(torch.load(HERE/f"full_{family}.pth",map_location="cpu",weights_only=True))
    x,rows=arrays(family,split)
    np.save(HERE/f"{split}_full_{family}_pred.npy",predict(net,x,rows,dev,family))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["train","score"])
    p.add_argument("family",choices=["donor","code"])
    p.add_argument("split",nargs="?",default="dev")
    a=p.parse_args()
    if a.action=="train":
        assert a.split=="dev"
        train(a.family)
    else:
        score(a.family,a.split)
