"""Predefined candidate formulas and a one-time, screening-only model lock."""
import json
import sys
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from study import HERE,ROOT,ptb,save_json,sha

RAW=("base","donor","code","beat")
MODELS=("limb_projection","contrast_head","donor_alignment","distilled_head","chronology_head",
        "local_tail","code_tail","full_donor","full_code","local_probe","code_probe","beat_probe",
        "fused_probe","fusion_mlp","fusion_tree","founder_probe","founder_fused","founder_mlp",
        "wave_kernel","founder_tree","age_tree","beat_finetuned")
BLENDS={
    "local_pair":["base","donor"],
    "source_transfer":["donor","code","beat"],
    "regularized_fusion":["fused_probe","fusion_mlp","fusion_tree"],
    "foundation_fusion":["founder_fused","founder_mlp","founder_tree","age_tree"],
    "independent_readouts":["founder_fused","founder_tree","wave_kernel","full_code"],
    "two_trees":["founder_tree","age_tree"],
    "all_learned_families":["founder_fused","founder_mlp","founder_tree","wave_kernel","full_code","full_donor"],
    "multiscale_transfer":["founder_tree","fusion_tree","founder_fused","full_code"],
    "beat_and_record":["founder_tree","founder_mlp","full_code","beat_finetuned"],
}
COMPACT=("base","limb_projection","contrast_head","donor_alignment","distilled_head","chronology_head")


def predictions(split):
    preds={n:np.load(HERE/f"{split}_{n}_features.npy",mmap_mode="r")[:,0] for n in RAW}
    for name in MODELS:
        if split=="dev" and name=="limb_projection":
            f=ptb("dev")
            ref=pd.read_csv(HERE/"reference_validation.csv").set_index("ecg_id")
            preds[name]=ref.limb_projection.reindex(f.ecg_id).to_numpy()
        else:
            preds[name]=np.load(HERE/f"{split}_{name}_pred.npy")
        assert len(preds[name])==len(preds["base"]),name
    for name,parts in BLENDS.items():
        preds[name]=np.mean([preds[n].astype(np.float64) for n in parts],axis=0)
    return preds


def hashes():
    fixed=[ROOT/"outputs/checkpoints/best_model.pth",ROOT/"outputs/checkpoints/resnet1d_fold4.pt",ROOT/"utils/model.py",
        HERE/"local_architecture.py",HERE/"assets/base_state.pth",HERE/"assets/donor_state.pth",
        HERE/"assets/model.pth",HERE/"assets/config.json",HERE/"assets/beat_ukb.pth",HERE/"assets/founder.pth",
        HERE/"upstream_code_age/resnet.py",HERE/"upstream_beat_age/src/beat_age/models.py",HERE/"upstream_founder/net1d.py",
        HERE/"code_units.json",HERE/"PROTOCOL.md"]
    fixed+=list((HERE/"models").glob("*"))+list(HERE.glob("*.pth"))
    fixed+=[HERE/(s+".py") for s in ("encoders","adapt","morphology","founder","founder_heads","compact_head","heads","nonlinear",
            "beat_transfer","beat_finetune","finetune","reference_edit","selection","study","prepare_external","prepare_ptb")]
    return {str(p.relative_to(ROOT)).replace("\\","/"):sha(p) for p in sorted(set(fixed))}


def verify():
    lock=json.loads((HERE/"model_lock.json").read_text())
    for rel,digest in lock["artifact_sha256"].items():
        assert sha(ROOT/rel)==digest,rel
    return lock


def lock():
    out=HERE/"model_lock.json"
    if out.exists():
        raise RuntimeError("The model is already locked")
    from heads import partitions
    y,_,screen,confirm=partitions()
    predictors=predictions("dev")
    screen_mae={n:float(np.abs(v[screen]-y[screen]).mean()) for n,v in predictors.items()}
    assert np.isfinite(list(screen_mae.values())).all()
    winner=min(screen_mae,key=screen_mae.get)
    compact=min(COMPACT,key=screen_mae.get)
    # Make the selection durable before computing any confirmation result.
    save_json("model_lock.json",{"freeze_utc":datetime.now(timezone.utc).isoformat(),"criterion":"lowest screening MAE",
              "winner":winner,"members":BLENDS.get(winner,[winner]),"compact_winner":compact,
              "equal_weight_recipes":BLENDS,"screen_mae":screen_mae,"artifact_sha256":hashes()})
    rows=[]
    for n,v in predictors.items():
        a=np.abs(v-y)
        rows.append({"candidate":n,"screen_mae":screen_mae[n],"confirmation_mae":a[confirm].mean(),
                     "fold9_mae":a[np.r_[screen,confirm]].mean()})
    pd.DataFrame(rows).sort_values("screen_mae").to_csv(HERE/"validation_candidates.csv",index=False)
    print("LOCKED",winner,screen_mae[winner],"compact",compact,screen_mae[compact],flush=True)


if __name__=="__main__":
    lock() if sys.argv[1]=="lock" else verify()
