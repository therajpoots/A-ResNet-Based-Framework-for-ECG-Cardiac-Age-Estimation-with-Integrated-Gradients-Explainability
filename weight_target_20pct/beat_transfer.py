"""Adapt a UK Biobank beat encoder to representative beats from each ECG."""

import argparse
import os
import importlib.util
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import signal
import torch

from encoders import HERE, device_setup
from study import sha

os.environ.setdefault("MPLCONFIGDIR",str(HERE/"plot_cache"))
definition=importlib.util.spec_from_file_location("ukb_beat_encoder",HERE/"upstream_beat_age/src/beat_age/models.py")
upstream=importlib.util.module_from_spec(definition)
definition.loader.exec_module(upstream)
Net1D=upstream.Net1D


def get_beat_model():
    path=HERE/"assets/beat_ukb.pth"
    assert sha(path)=="1e69607e062a6e8dd85d808a037ab7dbc556b138cd3d273182a29b858d26821d"
    model=Net1D(in_channels=12,base_filters=24,ratio=1.0,filter_list=[24,48,96,192],
                m_blocks_list=[2,2,2,2],kernel_size=13,stride=1,groups_width=12,verbose=False,n_classes=1)
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    model.return_features=True
    return model


FILTER=signal.butter(2,[5,24],btype="bandpass",fs=100,output="sos")


def templates(x):
    q=signal.sosfiltfilt(FILTER,x[[0,1,6,9,10],::4],axis=-1)
    scale=np.maximum(np.quantile(np.abs(q),.95,axis=1),.015)
    energy=np.square(q/scale[:,None]).mean(axis=0)
    smooth=np.convolve(energy,np.ones(7)/7,mode="same")
    low,high=np.quantile(smooth,[.25,.975])
    peaks=signal.find_peaks(smooth,distance=25,prominence=max(.12*(high-low),1e-6))[0]
    peaks=np.unique([4*(max(0,p-4)+int(np.argmax(energy[max(0,p-4):p+5]))) for p in peaks]).astype(int)
    if len(peaks)<3:
        peaks=np.array([max(256,x.shape[1]//2)])
    edge=np.r_[0,(peaks[1:]+peaks[:-1])//2,x.shape[1]]
    keep=range(1,len(peaks)-1) if len(peaks)>=4 else range(len(peaks))
    beats=[]
    for i in keep:
        # Preserve the time scale. Align R at 200/500 s with zero padding beyond the RR midpoints.
        p=int(peaks[i]); a=max(int(edge[i]),p-160); b=min(int(edge[i+1]),p+250)
        snippet=np.zeros((12,410),np.float32)
        left=a-(p-160)
        snippet[:,left:left+b-a]=x[:,a:b]
        beats.append(signal.resample_poly(snippet,5,4,axis=-1)[:,:512]*80.)
    beats=np.stack(beats)
    median=np.median(beats,axis=0)
    distance=np.abs(beats-median).mean(axis=(1,2)).argsort()
    last=len(distance)-1
    selected=np.stack([median,beats[distance[round(last*.25)]],beats[distance[round(last*.75)]]])
    return np.ascontiguousarray(selected,dtype=np.float32)


@torch.inference_mode()
def extract(split):
    if split!="dev" and not (HERE/"model_lock.json").exists():
        raise RuntimeError("Freeze the predictor before evaluation.")
    dev=device_setup()
    model=get_beat_model().eval().to(dev)
    adapted=None
    if split!="dev" and (HERE/"beat_finetuned.pth").exists():
        adapted=get_beat_model().eval().to(dev)
        adapted.load_state_dict(torch.load(HERE/"beat_finetuned.pth",map_location="cpu",weights_only=True))
    adapted_output=[]
    x=np.load(HERE/f"{split}_400.npy",mmap_mode="r")
    out=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(x),24):
            bs=np.stack(list(pool.map(templates,x[start:start+24])))
            tensor=torch.from_numpy(bs.reshape(-1,12,512)).to(dev)
            p,h=model(tensor)
            if adapted is not None:
                adapted_output.append(adapted(tensor.to(torch.float16).float())[0].reshape(len(bs),3).mean(1).cpu().numpy())
            h=h.reshape(len(bs),3,-1)
            features=torch.cat([p.reshape(len(bs),3).mean(1,keepdim=True),h.mean(1),h.std(dim=1,unbiased=False),h[:,0,:]],dim=1)
            out.append(features.cpu().numpy())
            if start and start%2400==0:
                print(split,"UKB beat",start,"/",len(x),flush=True)
    out=np.concatenate(out)
    assert np.isfinite(out).all()
    np.save(HERE/f"{split}_beat_features.npy",out)
    if adapted_output:
        np.save(HERE/f"{split}_beat_finetuned_pred.npy",np.concatenate(adapted_output))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split")
    extract(p.parse_args().split)
