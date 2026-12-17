"""Controls for apparent hidden-unit meanings, following Ahmed's weight-reading audit."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from reference_edit import head_data,head_edit,predict,B,P
from encoders import model_for
from study import HERE,ROOT,ptb,save_json


def audit():
    torch.set_num_threads(3)
    frame=ptb("dev")
    tr=frame[frame.strat_fold.le(8)].drop_duplicates("patient_id").sample(2048,random_state=274).index.to_numpy()
    va=np.flatnonzero(frame.strat_fold.to_numpy()==9)
    h,p=head_data("dev")
    y=frame.age.to_numpy()
    st=model_for("base").eval().state_dict()
    edited=torch.load(HERE/"contrast_head.pth",weights_only=True,map_location="cpu")["model_state_dict"]
    before=st["fc.weight"].numpy().ravel()
    after=edited["fc.weight"].numpy().ravel()
    ind=np.flatnonzero(before!=after)
    import pandas as pd
    coef=pd.DataFrame({"tensor":"fc.weight","output_index":0,"input_channel":ind,
        "before":before[ind],"after":after[ind],"change":after[ind]-before[ind]})
    bias_before,bias_after=st["fc.bias"].item(),edited["fc.bias"].item()
    coef.loc[len(coef)]=["fc.bias",0,None,bias_before,bias_after,bias_after-bias_before]
    coef.to_csv(HERE/"direct_readout_weights.csv",index=False)
    small={k:st[k] for k in ("fc.weight","fc.bias")}
    rng=np.random.default_rng(140517)
    base_mae=float(np.abs(p[va]-y[va]).mean())
    bins=np.floor(p[tr]/5.)
    bins=[np.flatnonzero(bins==b) for b in np.unique(bins)]
    errors=y[tr]-p[tr]
    def estimate(labels):
        s,_=head_edit(small,h[tr],p[tr],labels,False)
        estimate=h[va]@s["fc.weight"].numpy().ravel()+s["fc.bias"].item()
        return base_mae-float(np.abs(estimate-y[va]).mean())
    null=[]
    with threadpool_limits(limits=2):
        observed=estimate(y[tr])
        for _ in range(199):
            shuffled=errors.copy()
            for ix in bins:
                shuffled[ix]=rng.permutation(errors[ix])
            null.append(estimate(p[tr]+shuffled))
    null=np.asarray(null)
    np.savetxt(HERE/"permuted_label_improvements.csv",null,delimiter=",",header="validation_mae_reduction_years",comments="")
    # A channel has no absolute index. Joint reindexing of adjacent operations preserves the function.
    block="layer4.1."
    perm=torch.from_numpy(rng.permutation(512))
    equal={k:t.clone() for k,t in st.items()}
    equal[block+"conv1.weight"]=st[block+"conv1.weight"][perm]
    for suffix in ("weight","bias","running_mean","running_var"):
        k=block+"bn1."+suffix
        equal[k]=st[k][perm]
    equal[block+"conv2.weight"]=st[block+"conv2.weight"][:,perm,:]
    raw=np.load(ROOT/"outputs/ptbxl_ecgs_100hz.npy",mmap_mode="r")
    x=raw[frame.source_row.to_numpy()[va]]
    direct=predict(st,x)
    max_diff=float(np.max(np.abs(predict(equal,x)-direct)))
    assert max_diff<1e-4
    changed=sum(int((t!=equal[k]).sum()) for k,t in st.items())
    # The lead constraint is meaningful only under the documented input convention.
    order=np.array([2,5,0,4,1,3])
    wrong_p=P[np.ix_(order,order)]
    wrong={k:t.clone() for k,t in st.items()}
    wrong["conv1.weight"][:,:6,:]=torch.tensor(np.einsum("ij,ojt->oit",wrong_p,st["conv1.weight"].numpy()[:,:6,:]),dtype=torch.float32)
    wrong_mae=float(np.abs(predict(wrong,x)-y[va]).mean())
    save_json("reading_controls.json",{"reference":"https://arxiv.org/abs/2611.08070",
        "sample":"2048 training-patient diagnostics, 2132 unmodified fold-9 validation ECGs",
        "age_error_permutations":{"permutations":len(null),"seed":140517,"observed_improvement_years":observed,
            "null_median_years":float(np.median(null)),"null_interval_years":np.quantile(null,[.025,.975]).tolist(),
            "null_as_good_or_better":int((null>=observed).sum()),
            "one_sided_empirical_tail_fraction":float((1+(null>=observed).sum())/(1+len(null)))},
        "function_preserving_hidden_permutation":{"block":"layer4.1","channels":512,"changed_stored_values":changed,
            "ecgs":len(va),"maximum_prediction_change_years":max_diff},
        "incorrect_limb_lead_identity":{"permutation":order.tolist(),"validation_mae":wrong_mae,
            "original_mae":base_mae}})
    print("Age-error shuffles as good or better",int((null>=observed).sum()),"/",len(null),
          "hidden-permutation maximum prediction difference",max_diff,"wrong lead order MAE",wrong_mae,flush=True)


if __name__=="__main__":
    audit()
