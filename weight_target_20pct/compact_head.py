"""Map a donor into the supplied readout and build a single-checkpoint distilled alternative."""
import sys
import numpy as np
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from heads import HERE,partitions
from encoders import model_for
from reference_edit import head_data
from study import save_json


def train():
    y,tr,sc,_=partitions()
    h,base=head_data("dev")
    m=model_for("base").eval()
    original_w=m.fc.weight.detach().numpy().ravel().astype(np.float64)
    original_b=float(m.fc.bias.detach().item())
    mu=h[tr].mean(0,dtype=np.float64)
    sd=np.maximum(h[tr].std(0,dtype=np.float64),.02)
    x=((h-mu)/sd).astype(np.float32)
    donor=np.load(HERE/"dev_donor_features.npy",mmap_mode="r")[:,0]
    fitted_teachers=np.mean([np.load(HERE/f"dev_{n}_pred.npy") for n in ("fusion_tree","fused_probe")],axis=0)
    targets={"donor_alignment":donor,"distilled_head":.5*y+.5*fitted_teachers,"chronology_head":y}
    for name,target in targets.items():
        best=np.inf
        hist=[]
        with threadpool_limits(limits=4):
            for a in (300.,2000.,10000.):
                reg=Ridge(alpha=a,solver="cholesky").fit(x[tr],(target-base)[tr])
                delta=reg.coef_/sd
                w=(original_w+delta).astype(np.float32)
                b=np.float32(original_b+reg.intercept_-np.dot(mu,delta))
                p=h@w+b
                loss=float(np.abs(p[sc]-y[sc]).mean())
                hist.append({"ridge_penalty":a,"screen_mae":loss})
                if loss<best:
                    best=loss
                    with torch.no_grad():
                        m.fc.weight.copy_(torch.from_numpy(w[None,:]))
                        m.fc.bias.fill_(float(b))
                    torch.save({"model_state_dict":m.state_dict(),"method":name,"ridge_penalty":a,
                                "architecture":"utils.model.ResNet1D_AgePredictor","input_hz":100},HERE/(name+".pth"))
                    np.save(HERE/f"dev_{name}_pred.npy",p)
        save_json(name+"_history.json",hist)
        print(name,"screening",best,flush=True)


def score(split):
    h,_=head_data(split)
    for name in ("donor_alignment","distilled_head","chronology_head"):
        st=torch.load(HERE/(name+".pth"),weights_only=True,map_location="cpu")["model_state_dict"]
        np.save(HERE/f"{split}_{name}_pred.npy",h@st["fc.weight"].numpy().ravel()+float(st["fc.bias"].item()))


if __name__=="__main__":
    split=sys.argv[1]
    if split=="dev":
        train()
    else:
        assert (HERE/"model_lock.json").exists()
        score(split)
