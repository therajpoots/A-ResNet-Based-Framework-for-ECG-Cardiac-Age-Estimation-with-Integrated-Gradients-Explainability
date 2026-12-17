"""Development fit and frozen scoring for the diagnostic-foundation ablation."""
import sys
import numpy as np
import torch
from heads import HERE, MODELS, BRANCHES, inputs, project, train_ridge, train_mlp, ResidualHead

GROUPS={"founder_probe":("founder",),"founder_fused":(*BRANCHES,"founder")}


def run(split):
    if split!="dev" and not (HERE/"model_lock.json").exists():
        raise RuntimeError("Freeze before scoring")
    project(split,"founder")
    if split=="dev":
        for name,grp in GROUPS.items():
            train_ridge(name,grp)
        train_mlp(GROUPS["founder_fused"],"founder_mlp")
        return
    for name,grp in GROUPS.items():
        x,anchor=inputs(split,grp)
        p=np.load(MODELS/f"{name}.npz")
        np.save(HERE/f"{split}_{name}_pred.npy",anchor+x@p["coef"]+p["intercept"])
    x,anchor=inputs(split,GROUPS["founder_fused"])
    preds=[]
    for seed in (29,71):
        m=ResidualHead(x.shape[1]).eval()
        m.load_state_dict(torch.load(MODELS/f"founder_mlp_{seed}.pth",weights_only=True))
        with torch.inference_mode():
            preds.append(anchor+torch.cat([m(t) for t in torch.from_numpy(x).split(512)]).numpy())
    np.save(HERE/f"{split}_founder_mlp_pred.npy",np.mean(preds,axis=0))


if __name__=="__main__":
    run(sys.argv[1])
