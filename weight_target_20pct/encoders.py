"""ECG-only feature extraction and frozen model baselines."""

import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from study import HERE, ROOT, PREV, ptb, save_json
from local_architecture import ResNet1D_AgePredictor


def device_setup(seed=124):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def model_for(name):
    if name in ("base","donor"):
        model = ResNet1D_AgePredictor(fs=100)
        path = HERE/"assets"/f"{name}_state.pth"
        if not path.exists():
            path = ROOT / "outputs/checkpoints" / ("best_model.pth" if name=="base" else "resnet1d_fold4.pt")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved.get("model_state_dict", saved))
        return model
    sys.path.insert(0, str(HERE / "upstream_code_age"))
    from resnet import ResNet1d
    config = json.loads((HERE / "assets/config.json").read_text())
    model = ResNet1d(input_dim=(12,config["seq_length"]),
                     blocks_dim=list(zip(config["net_filter_size"],config["net_seq_lengh"])),
                     n_classes=1, kernel_size=config["kernel_size"], dropout_rate=config["dropout_rate"])
    # The authors' 2021 checkpoint contains a NumPy float64 validation statistic.
    # Retain the restricted loader and name the three NumPy types used by that scalar.
    import _codecs
    scalar = np._core.multiarray.scalar
    allowed=[(scalar,"numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("float64")), _codecs.encode]
    with torch.serialization.safe_globals(allowed):
        saved = torch.load(HERE / "assets/model.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    return model


def moments(x):
    return [x.mean(-1), x.std(dim=-1,unbiased=False)]


def local_features(model, x):
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    x = model.layer1(x)
    x = model.layer2(x)
    features = moments(x)
    x = model.layer3(x)
    features.extend(moments(x))
    x = model.layer4(x)
    features.extend(moments(x))
    pred = model.fc(model.avgpool(x).flatten(1))
    return torch.cat([pred, *features], dim=1)


def code_features(model, x, with_context=False):
    x = model.bn1(model.conv1(x))
    skip = x
    features = []
    for i, block in enumerate(model.res_blocks):
        x, skip = block(x,skip)
        if i == len(model.res_blocks)-3:
            context = skip
        if i >= len(model.res_blocks)-3:
            features.extend(moments(x))
    features.append(F.adaptive_avg_pool1d(x,4).flatten(1))
    values = torch.cat([model.lin(x.flatten(1)), *features], dim=1)
    return (values, context) if with_context else values


@torch.inference_mode()
def extract(name, split):
    if split != "dev" and not (HERE / "model_lock.json").is_file():
        raise RuntimeError("Test and external scoring require a frozen model.")
    device = device_setup()
    model = model_for(name).requires_grad_(False).eval().to(device)
    gain = json.loads((HERE/"code_units.json").read_text())["selected_gain"] if name=="code" else 1.0
    if split in ("dev","test"):
        frame = ptb(split)
        if name == "code":
            x = np.load(HERE / f"{split}_400.npy",mmap_mode="r")
            rows = np.arange(len(frame))
        else:
            x = np.load(ROOT / "outputs/ptbxl_ecgs_100hz.npy", mmap_mode="r")
            rows = frame.source_row.to_numpy()
    else:
        x = np.load(HERE / f"{split}_{400 if name=='code' else 100}.npy",mmap_mode="r")
        rows = np.arange(len(x))
    bsz = 24 if name == "code" else 64
    temp = HERE / f"{split}_{name}_features.partial.npy"
    out, contexts = None, None
    for start in range(0, len(rows), bsz):
        a = torch.from_numpy(np.ascontiguousarray(x[rows[start:start+bsz]])).to(device) * gain
        if name == "code":
            features, ctx = code_features(model,a,with_context=True)
            # The upstream residual stream is pre-BatchNorm and can exceed 500,000.
            # A power-of-two scale keeps float16 storage finite without clipping.
            ctx = (ctx / 1024.).cpu().numpy().astype(np.float16)
            if contexts is None:
                ctx_tmp = HERE / f"{split}_code_context.partial.npy"
                contexts = np.lib.format.open_memmap(ctx_tmp,mode="w+",dtype=np.float16,shape=(len(rows),*ctx.shape[1:]))
            assert np.isfinite(ctx).all()
            contexts[start:start+len(ctx)] = ctx
        else:
            features = local_features(model,a)
        f = features.cpu().numpy()
        if out is None:
            np.testing.assert_allclose(model(a).cpu().numpy().flatten(), f[:,0], atol=1e-4, rtol=0)
            out = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(len(rows),f.shape[1]))
        assert np.isfinite(f).all()
        out[start:start+len(f)] = f
        if start and start % (bsz*100) == 0:
            print(name,split,start,"/",len(rows),flush=True)
    if split == "dev":
        val = frame.strat_fold.to_numpy()==9
        score = float(np.abs(frame.age.to_numpy()[val]-out[val,0]).mean())
        save_json(f"frozen_{name}_validation.json", {"fold9_mae":score, "n":int(val.sum())})
        print(name,"validation MAE",score,flush=True)
    out.flush()
    del out
    temp.replace(HERE / f"{split}_{name}_features.npy")
    if contexts is not None:
        contexts.flush()
        del contexts
        ctx_tmp.replace(HERE / f"{split}_code_context.npy")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split")
    parser.add_argument("names",nargs="+",choices=["base","donor","code"])
    args=parser.parse_args()
    for n in args.names:
        extract(n,args.split)
