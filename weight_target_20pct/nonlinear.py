"""Nonlinear age readouts from fixed ECG encoders and engineered morphology."""
import sys
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from catboost import CatBoostRegressor
from heads import HERE,MODELS,partitions

BRANCHES=("founder","base","donor","code","beat","morph")


def data(split):
    pc={b:np.load(HERE/f"{split}_{b}_pc.npy",mmap_mode="r") for b in BRANCHES}
    raw=np.load(HERE/f"{split}_morph_features.npy",mmap_mode="r")
    anchors=np.stack([np.load(HERE/f"{split}_{b}_features.npy",mmap_mode="r")[:,0] for b in ("base","donor","code","beat")],axis=1)
    tree_x=np.column_stack([anchors,raw,*[pc[b][:,:72] for b in BRANCHES if b!="morph"]])
    # Each encoder has equal total dimensional weight, including clinical morphology.
    kernel_x=np.ascontiguousarray(np.column_stack([np.clip(pc[b][:,:64],-5,5) for b in BRANCHES]),dtype=np.float32)
    return tree_x,kernel_x,anchors


def kernels(x,points,scale):
    parts=[]
    for i in range(0,len(x),320):
        d=cdist(x[i:i+320],points,"sqeuclidean").astype(np.float32)/scale
        parts.append(np.exp(-d)+.35*np.exp(-4*d))
    return np.concatenate(parts)


def run(split):
    if split!="dev" and not (HERE/"model_lock.json").exists():
        raise RuntimeError("Freeze before scoring")
    x,z,anchors=data(split)
    if split=="dev":
        y,tr,sc,_=partitions()
        people=__import__("study").ptb("dev").iloc[tr].drop_duplicates("patient_id").index.to_numpy()
        rng=np.random.default_rng(546)
        points=z[rng.choice(people,1536,replace=False)]
        scale=np.median(cdist(points[:256],points[-256:],"sqeuclidean")).astype(np.float32)
        design=kernels(z,points,scale)
        baseline=anchors[:,:3].mean(axis=1)
        score=np.inf
        with threadpool_limits(limits=4):
            for alpha in (.5,6.,35.):
                reg=Ridge(alpha=alpha,solver="cholesky").fit(design[tr],y[tr]-baseline[tr])
                pred=baseline+reg.predict(design)
                v=float(np.abs(pred[sc]-y[sc]).mean())
                if v<score:
                    score=v
                    np.savez(MODELS/"wave_kernel.npz",points=points,scale=scale,coef=reg.coef_,intercept=np.array(reg.intercept_),alpha=alpha)
                    np.save(HERE/"dev_wave_kernel_pred.npy",pred)
        print("wave kernel screening",score,flush=True)
        for name,offset in [("founder_tree",baseline),("age_tree",np.full(len(x),55,np.float32))]:
            model=CatBoostRegressor(iterations=1350,depth=6,learning_rate=.04,l2_leaf_reg=10,
                loss_function="RMSE",eval_metric="MAE",border_count=32,random_seed=495,
                thread_count=6,allow_writing_files=False,verbose=False)
            model.fit(x[tr],y[tr]-offset[tr],eval_set=(x[sc],y[sc]-offset[sc]),early_stopping_rounds=100,use_best_model=True)
            model.save_model(str(MODELS/(name+".cbm")))
            pred=(offset+model.predict(x,thread_count=5)).astype(np.float32)
            np.save(HERE/f"dev_{name}_pred.npy",pred)
            print(name,"screening",float(np.abs(pred[sc]-y[sc]).mean()),flush=True)
    else:
        baseline=anchors[:,:3].mean(axis=1)
        st=np.load(MODELS/"wave_kernel.npz")
        design=kernels(z,st["points"],st["scale"])
        np.save(HERE/f"{split}_wave_kernel_pred.npy",baseline+design@st["coef"]+st["intercept"])
        for name,offset in [("founder_tree",baseline),("age_tree",55.)]:
            model=CatBoostRegressor()
            model.load_model(str(MODELS/(name+".cbm")))
            pred=(offset+model.predict(x,thread_count=5)).astype(np.float32)
            np.save(HERE/f"{split}_{name}_pred.npy",pred)


if __name__=="__main__":
    run(sys.argv[1])
