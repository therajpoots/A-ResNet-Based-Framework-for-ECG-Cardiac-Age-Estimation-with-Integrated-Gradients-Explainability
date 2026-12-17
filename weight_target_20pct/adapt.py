"""Fine-tune the age-sensitive residual blocks on PTB-XL training patients only."""

import argparse
import copy
import time
import numpy as np
import torch
from torch import nn

from encoders import HERE, ROOT, ptb, model_for, device_setup
from study import save_json


class CodeTail(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.input_bn = copy.deepcopy(model.res_blocks[-3].bn2).requires_grad_(False)
        self.blocks = nn.ModuleList(copy.deepcopy(model.res_blocks[-2:]))
        for block in self.blocks:
            block.dropout1.p = .10
            block.dropout2.p = .10
        self.lin = copy.deepcopy(model.lin)
        channels = self.blocks[-1].bn2.num_features
        self.pooled = nn.Linear(channels * 2, 1, bias=False)
        nn.init.zeros_(self.pooled.weight)

    def forward(self, context):
        self.input_bn.eval()
        skip = context * 1024.
        x = torch.relu(self.input_bn(skip))
        for blk in self.blocks:
            x, skip = blk(x, skip)
        pred = self.lin(x.flatten(1))
        pooled = torch.cat([x.mean(-1),x.std(-1,unbiased=False)],dim=1)
        return (pred + self.pooled(pooled)).flatten()


class LocalTail(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.block = copy.deepcopy(model.layer4[1])
        self.fc = copy.deepcopy(model.fc)
        self.spread = nn.Linear(model.fc.in_features,1,bias=False)
        nn.init.zeros_(self.spread.weight)

    def forward(self,x):
        x=self.block(x)
        return (self.fc(x.mean(-1))+self.spread(x.std(-1,unbiased=False))).flatten()


@torch.inference_mode()
def local_context(split):
    if split != "dev" and not (HERE/"model_lock.json").exists():
        raise RuntimeError("Freeze the model first.")
    device=device_setup()
    original=model_for("base").eval().to(device)
    if split in ("dev","test"):
        rows=ptb(split).source_row.to_numpy()
        data=np.load(ROOT/"outputs/ptbxl_ecgs_100hz.npy",mmap_mode="r")
    else:
        data=np.load(HERE/f"{split}_100.npy",mmap_mode="r")
        rows=np.arange(len(data))
    tmp=HERE/f"{split}_local_context.partial.npy"
    out=None
    for start in range(0,len(rows),64):
        x=torch.from_numpy(data[rows[start:start+64]]).to(device)
        x=original.maxpool(original.relu(original.bn1(original.conv1(x))))
        x=original.layer4[0](original.layer3(original.layer2(original.layer1(x))))
        c=x.cpu().numpy().astype(np.float16)
        assert np.isfinite(c).all()
        if out is None:
            out=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.float16,shape=(len(rows),*c.shape[1:]))
        out[start:start+len(c)]=c
    out.flush()
    del out
    tmp.replace(HERE/f"{split}_local_context.npy")


def make_tail(name):
    return CodeTail(model_for("code")) if name=="code" else LocalTail(model_for("base"))


@torch.inference_mode()
def infer(model, contexts, rows, device):
    model.eval()
    parts=[]
    for i in range(0,len(rows),64):
        x=torch.tensor(contexts[rows[i:i+64]],device=device,dtype=torch.float32)
        parts.append(model(x).cpu().numpy())
    return np.concatenate(parts)


def train(name):
    dev=device_setup(846)
    rng=np.random.default_rng(846)
    m=ptb("dev")
    valid=m.strat_fold.to_numpy()==9
    from hashlib import sha256
    held=np.array([int.from_bytes(sha256(f"cardiac-age-v1|{int(p)}".encode()).digest()[:8],"big")%3==0 for p in m.patient_id])
    tr=np.flatnonzero(~valid)
    va=np.flatnonzero(valid & ~held)
    ages=m.age.to_numpy(dtype=np.float32)
    ctx=np.load(HERE/f"dev_{name}_context.npy",mmap_mode="r")
    model=make_tail(name).to(dev)
    initial=infer(model,ctx,va,dev)
    upstream=np.load(HERE/f"dev_{'code' if name=='code' else 'base'}_features.npy",mmap_mode="r")[va,0]
    parity=float(np.abs(upstream-initial).max())
    assert parity < .3, (name,parity)
    history=[dict(epoch=0,screen_mae=float(np.abs(initial-ages[va]).mean()),context_max_year_error=parity)]
    best=history[0]["screen_mae"]
    path=HERE/f"{name}_tail.pth"
    def persist(epoch):
        torch.save({"model_state_dict":model.state_dict(),"family":name,"epoch":epoch,"seed":846},path)
    persist(0)
    head_tokens=("lin.","pooled.","fc.","spread.")
    body=[p for k,p in model.named_parameters() if p.requires_grad and not k.startswith(head_tokens)]
    head=[p for k,p in model.named_parameters() if p.requires_grad and k.startswith(head_tokens)]
    body_lr,head_lr=(4e-5,1.2e-4) if name=="code" else (6e-5,2e-4)
    opt=torch.optim.AdamW([{"params":body,"lr":body_lr},{"params":head,"lr":head_lr}],weight_decay=2e-4)
    total_epochs=14 if name=="code" else 10
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,total_epochs,eta_min=4e-6)
    y=torch.tensor(ages,device=dev)
    best_epoch=0
    for ep in range(1,total_epochs+1):
        start=time.monotonic()
        model.train()
        indices=rng.permutation(tr)
        for j in range(0,len(indices),48):
            ids=indices[j:j+48]
            x=torch.as_tensor(ctx[ids],device=dev,dtype=torch.float32)
            # A mild feature-amplitude jitter and channel dropout if the learned representation varies across devices.
            amp=torch.empty((len(x),1,1),device=dev).uniform_(.97,1.03)
            x=torch.nn.functional.dropout1d(x*amp,p=.035,training=True)
            pred=model(x)
            loss=torch.nn.functional.smooth_l1_loss(pred,y[ids],beta=3.)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.0)
            opt.step()
        sched.step()
        pred=infer(model,ctx,va,dev)
        metric=float(np.abs(pred-ages[va]).mean())
        assert np.isfinite(metric)
        history.append(dict(epoch=ep,screen_mae=metric,seconds=round(time.monotonic()-start,2)))
        if metric < best:
            best,best_epoch=metric,ep
            persist(ep)
        save_json(f"{name}_tail_history.json",history)
        print(name,"epoch",ep,"screen MAE",round(metric,4),"best",round(best,4),"seconds",history[-1]["seconds"],flush=True)
        if ep-best_epoch >= 4:
            break
    score(name,"dev")


def score(name,split):
    if split != "dev" and not (HERE/"model_lock.json").exists():
        raise RuntimeError("Freeze predictor before scoring.")
    dev=device_setup()
    model=make_tail(name).to(dev)
    model.load_state_dict(torch.load(HERE/f"{name}_tail.pth",map_location="cpu",weights_only=True)["model_state_dict"])
    ctx=np.load(HERE/f"{split}_{name}_context.npy",mmap_mode="r")
    pred=infer(model,ctx,np.arange(len(ctx)),dev)
    np.save(HERE/f"{split}_{name}_tail_pred.npy",pred)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["context","train","score"])
    p.add_argument("family",choices=["local","code"])
    p.add_argument("split",nargs="?",default="dev")
    a=p.parse_args()
    if a.action=="context":
        assert a.family=="local"
        local_context(a.split)
    elif a.action=="train":
        assert a.split=="dev"
        train(a.family)
    else:
        score(a.family,a.split)
