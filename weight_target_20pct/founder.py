"""Representations from the public, diagnostic ECGFounder checkpoint."""
import argparse
import importlib.util
import os

import numpy as np
import torch
from torch.nn import functional as F

from encoders import HERE, device_setup


def load_founder():
    os.environ.setdefault("MPLCONFIGDIR",str(HERE/"plot_cache"))
    spec=importlib.util.spec_from_file_location("diagnostic_founder", HERE/"upstream_founder/net1d.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net=module.Net1D(in_channels=12,base_filters=64,ratio=1,
        filter_list=[64,160,160,400,400,1024,1024],m_blocks_list=[2,2,2,3,3,4,4],
        kernel_size=16,stride=2,groups_width=16,n_classes=150,use_bn=False,use_do=False)
    import _codecs
    allowed=[(np._core.multiarray.scalar,"numpy.core.multiarray.scalar"),np.dtype,
             type(np.dtype("float64")),type(np.dtype("float32")),_codecs.encode]
    with torch.serialization.safe_globals(allowed):
        state=torch.load(HERE/"assets/founder.pth",map_location="cpu",weights_only=True)["state_dict"]
    net.load_state_dict(state)
    return net


def founder_features(net,x):
    # Follow the upstream PTB-XL global z-score convention. Interpolate the common
    # 400-Hz view to 5000 samples, preserving the full ten-second acquisition.
    x=F.interpolate(x[:,:,48:4048],size=5000,mode="linear",align_corners=True)
    x=(x-x.mean((1,2),keepdim=True))/(x.std((1,2),unbiased=False,keepdim=True)+1e-8)
    x=net.first_activation(net.first_conv(x))
    parts=[]
    for i,block in enumerate(net.stage_list):
        x=block(x)
        if i in (3,5,6):
            parts.extend([x.mean(-1),x.std(-1,unbiased=False)])
    return torch.cat([*parts,net.dense(x.mean(-1))],dim=1)


@torch.inference_mode()
def extract(split):
    if split!="dev" and not (HERE/"model_lock.json").exists():
        raise RuntimeError("Freeze before scoring")
    dev=device_setup()
    net=load_founder().eval().requires_grad_(False).to(dev)
    x=np.load(HERE/f"{split}_400.npy",mmap_mode="r")
    out=None
    tmp=HERE/f"{split}_founder_features.partial.npy"
    for start in range(0,len(x),16):
        batch=torch.from_numpy(x[start:start+16].copy()).to(dev)
        vec=founder_features(net,batch).cpu().numpy()
        assert np.isfinite(vec).all()
        if out is None:
            out=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.float32,shape=(len(x),vec.shape[1]))
        out[start:start+len(vec)]=vec
        if start%1600==0:
            print("ECGFounder",split,start,len(x),flush=True)
    out.flush()
    del out
    tmp.replace(HERE/f"{split}_founder_features.npy")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split")
    extract(p.parse_args().split)
