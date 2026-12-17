"""Predict ECG age for one 12-lead acquisition with the frozen model."""
import argparse
import json
import numpy as np
import torch
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits
from study import HERE,code_input,low_input,physical
from encoders import device_setup,local_features,code_features,model_for
from beat_transfer import get_beat_model,templates
from founder import load_founder,founder_features
from morphology import describe
from heads import MODELS,BRANCHES,ResidualHead,transform
from nonlinear import kernels
from finetune import forward_views
from adapt import make_tail


def state(name):
    return torch.load(HERE/name,map_location="cpu",weights_only=True)


def views_from_wfdb(record,low_record=None):
    import wfdb
    x,meta=wfdb.rdsamp(str(record).removesuffix(".hea"))
    raw=physical(x,meta["sig_name"],meta["units"])
    fs=int(meta["fs"])
    high=code_input(raw,fs)
    if low_record:
        q,info=wfdb.rdsamp(str(low_record).removesuffix(".hea"))
        assert info["fs"]==100 and q.shape==(1000,12)
        low=physical(q,info["sig_name"],info["units"])
    else:
        low=raw if fs==100 and raw.shape[1]==1000 else low_input(raw,fs)
    return np.ascontiguousarray(low),high


@torch.inference_mode()
def predict_views(low,high,recipe=None,include_components=False):
    low=np.ascontiguousarray(low,dtype=np.float32)
    high=np.ascontiguousarray(high,dtype=np.float32)
    if low.shape!=(12,1000) or high.shape!=(12,4096) or not (np.isfinite(low).all() and np.isfinite(high).all()):
        raise ValueError("Expected finite, standard-order 12-lead 100 and 400 Hz views")
    lock=recipe if recipe is not None else json.loads((HERE/"model_lock.json").read_text())
    compact=lock["compact_winner"]
    names=set(lock["members"])|{compact,"base"}
    dev=device_setup()
    a=torch.from_numpy(low[None].copy()).to(dev)
    b=torch.from_numpy(high[None].copy()).to(dev)
    nets={k:model_for(k).to(dev).eval() for k in ("base","donor","code")}
    feats={k:local_features(nets[k],a).cpu().numpy() for k in ("base","donor")}
    cf,ctx=code_features(nets["code"],2*b,with_context=True)
    feats["code"]=cf.cpu().numpy()
    tm=templates(high)
    t=torch.from_numpy(tm).to(dev)
    uk=get_beat_model().eval().to(dev)
    p,h=uk(t)
    feats["beat"]=torch.cat([p.mean().reshape(1),h.mean(0),h.std(0,unbiased=False),h[0]])[None].cpu().numpy()
    feats["morph"]=describe(low)[None]
    feats["founder"]=founder_features(load_founder().to(dev).eval(),b).cpu().numpy()
    ages={k:float(feats[k][0,0]) for k in ("base","donor","code","beat")}
    pc={}
    for k,f in feats.items():
        with np.load(MODELS/f"projection_{k}.npz") as proj:
            pc[k]=transform(f if k in ("founder","morph") else f[:,1:],proj)
    def for_group(group):
        parts,anchors=[],[]
        for k in group:
            parts.append(pc[k])
            if k in ("base","donor","code","beat"):
                anchors.append(ages[k])
                parts.append(np.array([[(ages[k]-55)/15]],np.float32))
        return np.column_stack(parts).astype(np.float32),float(np.mean(anchors)) if anchors else 55.
    groups={"local_probe":("base","donor","morph"),"code_probe":("code",),"beat_probe":("beat",),
            "fused_probe":BRANCHES,"fusion_mlp":BRANCHES,"founder_probe":("founder",),
            "founder_fused":(*BRANCHES,"founder"),"founder_mlp":(*BRANCHES,"founder")}
    anchor=float(np.mean([ages[k] for k in ("base","donor","code")]))
    for name in names:
        if name in ages:
            continue
        if name in ("contrast_head","limb_projection","donor_alignment","distilled_head","chronology_head"):
            net=model_for("base").to(dev).eval()
            net.load_state_dict(state(name+".pth")["model_state_dict"])
            ages[name]=float(net(a).item())
        elif name in groups:
            x,origin=for_group(groups[name])
            if name.endswith("_mlp"):
                preds=[]
                for seed in (29,71):
                    model=ResidualHead(x.shape[1]).eval()
                    model.load_state_dict(state(f"models/{name}_{seed}.pth"))
                    preds.append(float(model(torch.from_numpy(x)).item()))
                ages[name]=origin+float(np.mean(preds))
            else:
                with np.load(MODELS/(name+".npz")) as pars:
                    ages[name]=origin+float((x@pars["coef"]+pars["intercept"])[0])
        elif name in ("fusion_tree","founder_tree","age_tree"):
            tree=CatBoostRegressor()
            tree.load_model(str(MODELS/(name+".cbm")))
            if name=="fusion_tree":
                x=np.column_stack([feats["morph"],*[pc[k][:,:48] for k in ("base","donor","code")],
                                   *[np.array([ages[k]],np.float32) for k in ("base","donor","code")]])
            else:
                x=np.column_stack([np.array([[ages[k] for k in ("base","donor","code","beat")]],np.float32),
                    feats["morph"],*[pc[k][:,:72] for k in ("founder","base","donor","code","beat")]])
            ages[name]=(55. if name=="age_tree" else anchor)+float(tree.predict(x,thread_count=2)[0])
        elif name=="wave_kernel":
            z=np.column_stack([np.clip(pc[k][:,:64],-5,5) for k in ("founder","base","donor","code","beat","morph")])
            with np.load(MODELS/"wave_kernel.npz") as pars:
                kernel=kernels(z,pars["points"],pars["scale"])
                ages[name]=anchor+float((kernel@pars["coef"]+pars["intercept"])[0])
        elif name.startswith("full_"):
            family=name[5:]
            model=model_for(family).eval().to(dev)
            model.load_state_dict(state(name+".pth"))
            ages[name]=float(forward_views(model,2*b if family=="code" else a,family).item())
        elif name=="beat_finetuned":
            uk.load_state_dict(state("beat_finetuned.pth"))
            ages[name]=float(uk(t.half().float())[0].mean().item())
        elif name in ("local_tail","code_tail"):
            family=name.split("_")[0]
            model=make_tail(family).eval().to(dev)
            model.load_state_dict(state(name+".pth")["model_state_dict"])
            if family=="code":
                q=ctx/1024.
            else:
                n=nets["base"]
                q=n.maxpool(n.relu(n.bn1(n.conv1(a))))
                q=n.layer4[0](n.layer3(n.layer2(n.layer1(q))))
            ages[name]=float(model(q.half().float()).item())
        else:
            raise ValueError(name)
    result={"predicted_age_years":float(np.mean([ages[n] for n in lock["members"]])),
            "supplied_checkpoint_years":ages["base"],"compact_checkpoint_years":ages[compact],
            "selected_model":lock["winner"]}
    if include_components:
        result["component_predictions"]=ages
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--wfdb",help="WFDB record basename or .hea path")
    group.add_argument("--npy",help="Physical mV, standard lead order, array [12,samples]")
    p.add_argument("--fs",type=int,help="Sampling rate of the .npy input")
    p.add_argument("--low-wfdb",help="Matched native 100 Hz version, when provided by the acquisition")
    args=p.parse_args()
    if args.wfdb:
        low,high=views_from_wfdb(args.wfdb,args.low_wfdb)
    else:
        raw=np.load(args.npy,allow_pickle=False)
        if not args.fs or raw.ndim!=2 or raw.shape[0]!=12 or not np.isfinite(raw).all():
            p.error("A waveform array requires 12 finite mV leads and --fs")
        low=raw if args.fs==100 and raw.shape[1]==1000 else low_input(raw,args.fs)
        high=code_input(raw,args.fs)
    with threadpool_limits(limits=3):
        print(json.dumps(predict_views(low,high),indent=2))
