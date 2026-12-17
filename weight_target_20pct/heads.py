"""Training-only preprocessing and regularized heads over waveform-derived representations."""

import argparse
import json
import numpy as np
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from study import HERE, ptb, save_json


MODELS=HERE/"models"
BRANCHES=("base","donor","code","beat","morph")
PCS={"base":256,"donor":256,"code":384,"beat":160,"morph":160,"founder":384}
GROUPS={"local_probe":("base","donor","morph"),"code_probe":("code",),"beat_probe":("beat",),"fused_probe":BRANCHES}


def partitions():
    import hashlib
    f=ptb("dev")
    confirm=np.array([int.from_bytes(hashlib.sha256(f"cardiac-age-v1|{int(p)}".encode()).digest()[:8],"big")%3==0 for p in f.patient_id])
    val=f.strat_fold.to_numpy()==9
    return f.age.to_numpy(dtype=np.float32), np.flatnonzero(~val), np.flatnonzero(val&~confirm), np.flatnonzero(val&confirm)


def transform(x,p):
    z=np.clip((x-p["mean"])/p["sd"],-8.,8.)
    return ((z-p["pca_mean"])@p["axes"].T)/p["pc_sd"]


def project(split, name):
    MODELS.mkdir(exist_ok=True)
    f=np.load(HERE/f"{split}_{name}_features.npy",mmap_mode="r")
    x=f if name in ("morph","founder") else f[:,1:]
    pp=MODELS/f"projection_{name}.npz"
    with threadpool_limits(limits=4):
        if split=="dev" and not pp.exists():
            _,tr,_,_=partitions()
            data=np.asarray(x[tr],dtype=np.float32)
            mean=data.mean(0,dtype=np.float64).astype(np.float32)
            sd=np.maximum(data.std(0,dtype=np.float64),1e-4).astype(np.float32)
            z=np.clip((data-mean)/sd,-8.,8.)
            pca=PCA(n_components=PCS[name],svd_solver="randomized",iterated_power=3,random_state=124).fit(z)
            np.savez(pp,mean=mean,sd=sd,pca_mean=pca.mean_,axes=pca.components_,pc_sd=np.sqrt(pca.explained_variance_+.1))
        p=np.load(pp)
        z=np.concatenate([transform(x[i:i+512],p) for i in range(0,len(x),512)])
    np.save(HERE/f"{split}_{name}_pc.npy",z.astype(np.float32))
    print("Projected",split,name,z.shape,flush=True)


def inputs(split, branches):
    parts=[]
    anchors=[]
    for b in branches:
        parts.append(np.load(HERE/f"{split}_{b}_pc.npy"))
        if b not in ("morph","founder"):
            pred=np.load(HERE/f"{split}_{b}_features.npy",mmap_mode="r")[:,0]
            anchors.append(pred)
            parts.append(((pred-55.)/15.)[:,None])
    anchor=np.mean(anchors,axis=0).astype(np.float32) if anchors else np.full(len(parts[0]),55.,np.float32)
    return np.ascontiguousarray(np.column_stack(parts),dtype=np.float32),anchor


def train_ridge(name, group):
    y,tr,sc,_=partitions()
    x,anchor=inputs("dev",group)
    response=y-anchor
    best=np.inf
    log=[]
    with threadpool_limits(limits=4):
        for alpha in (250.,2000.,8000.):
            weights=np.ones(len(tr),dtype=np.float32)
            for _ in range(3):
                reg=Ridge(alpha=alpha,solver="cholesky").fit(x[tr],response[tr],sample_weight=weights)
                residual=response[tr]-reg.predict(x[tr])
                weights=np.minimum(1.,7./np.maximum(np.abs(residual),1e-4))
            pred=anchor+reg.predict(x)
            score=float(np.abs(y[sc]-pred[sc]).mean())
            log.append({"alpha":alpha,"screen_mae":score})
            if score<best:
                best=score
                np.savez(MODELS/f"{name}.npz",coef=reg.coef_,intercept=np.array(reg.intercept_))
                np.save(HERE/f"dev_{name}_pred.npy",pred)
    save_json(name+"_history.json",log)
    print(name,"screen MAE",round(best,4),flush=True)


class ResidualHead(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.Dropout(.18),nn.Linear(n,192),nn.LayerNorm(192),nn.GELU(),
                               nn.Dropout(.35),nn.Linear(192,64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        return self.net(x).flatten()


def train_mlp(branches=BRANCHES,name="fusion_mlp"):
    y,tr,sc,_=partitions()
    x,anchor=inputs("dev",branches)
    x=torch.from_numpy(x)
    residual=torch.from_numpy(y-anchor)
    outputs=[]
    history=[]
    torch.set_num_threads(3)
    for seed in (29,71):
        torch.manual_seed(seed)
        gen=np.random.default_rng(seed)
        m=ResidualHead(x.shape[1])
        opt=torch.optim.AdamW(m.parameters(),lr=.0008,weight_decay=.025)
        best,bestep=np.inf,0
        for ep in range(1,65):
            m.train()
            order=gen.permutation(tr)
            for j in range(0,len(order),256):
                ids=order[j:j+256]
                val=m(x[ids])
                loss=nn.functional.smooth_l1_loss(val,residual[ids],beta=3.)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            m.eval()
            with torch.inference_mode():
                score=float((m(x[sc])-residual[sc]).abs().mean())
            if score<best:
                best,bestep=score,ep
                torch.save(m.state_dict(),MODELS/f"{name}_{seed}.pth")
            if ep-bestep>=9:
                break
        m.load_state_dict(torch.load(MODELS/f"{name}_{seed}.pth",weights_only=True))
        with torch.inference_mode():
            outputs.append(anchor+torch.cat([m(v) for v in x.split(512)]).numpy())
        history.append({"seed":seed,"epoch":bestep,"screen_mae":best})
    save_json(name+"_history.json",history)
    pred=np.mean(outputs,axis=0)
    np.save(HERE/f"dev_{name}_pred.npy",pred)
    print(name,"screen MAE",round(float(np.abs(pred[sc]-y[sc]).mean()),4),flush=True)


def tree_inputs(split):
    pcs=[np.load(HERE/f"{split}_{b}_pc.npy")[:,:48] for b in ("base","donor","code")]
    raw=np.asarray(np.load(HERE/f"{split}_morph_features.npy",mmap_mode="r"))
    pred=[np.load(HERE/f"{split}_{b}_features.npy",mmap_mode="r")[:,0] for b in ("base","donor","code")]
    return np.column_stack([raw,*pcs,*pred]),np.mean(pred,axis=0)


def train_tree():
    from catboost import CatBoostRegressor
    y,tr,sc,_=partitions()
    x,anchor=tree_inputs("dev")
    target=y-anchor
    m=CatBoostRegressor(iterations=850,depth=6,learning_rate=.045,l2_leaf_reg=8,eval_metric="MAE",border_count=32,
                        random_seed=234,thread_count=5,allow_writing_files=False,verbose=False)
    m.fit(x[tr],target[tr],eval_set=(x[sc],target[sc]),early_stopping_rounds=85,use_best_model=True)
    m.save_model(str(MODELS/"fusion_tree.cbm"))
    pred=(anchor+m.predict(x)).astype(np.float32)
    np.save(HERE/"dev_fusion_tree_pred.npy",pred)
    print("fusion_tree screen MAE",round(float(np.abs(y[sc]-pred[sc]).mean()),4),flush=True)


def score(split):
    from catboost import CatBoostRegressor
    for name,group in GROUPS.items():
        x,anchor=inputs(split,group)
        p=np.load(MODELS/f"{name}.npz")
        np.save(HERE/f"{split}_{name}_pred.npy",anchor+x@p["coef"]+p["intercept"])
    parts=[]
    x,anchor=inputs(split,BRANCHES)
    for seed in (29,71):
        m=ResidualHead(x.shape[1]).eval()
        m.load_state_dict(torch.load(MODELS/f"fusion_mlp_{seed}.pth",weights_only=True))
        with torch.inference_mode():
            parts.append(anchor+torch.cat([m(v) for v in torch.from_numpy(x).split(512)]).numpy())
    np.save(HERE/f"{split}_fusion_mlp_pred.npy",np.mean(parts,axis=0))
    tree=CatBoostRegressor()
    tree.load_model(str(MODELS/"fusion_tree.cbm"))
    x,anchor=tree_inputs(split)
    np.save(HERE/f"{split}_fusion_tree_pred.npy",(anchor+tree.predict(x,thread_count=4)).astype(np.float32))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["project","local","ridge","mlp","tree","score"])
    p.add_argument("split",nargs="?",default="dev")
    p.add_argument("branches",nargs="*")
    a=p.parse_args()
    MODELS.mkdir(exist_ok=True)
    if a.action=="project":
        for branch in a.branches or BRANCHES:
            project(a.split,branch)
    elif a.action=="local":
        train_ridge("local_probe",GROUPS["local_probe"])
    elif a.action=="ridge":
        for n,g in GROUPS.items():
            train_ridge(n,g)
    elif a.action=="mlp":
        train_mlp()
    elif a.action=="tree":
        train_tree()
    else:
        score(a.split)
