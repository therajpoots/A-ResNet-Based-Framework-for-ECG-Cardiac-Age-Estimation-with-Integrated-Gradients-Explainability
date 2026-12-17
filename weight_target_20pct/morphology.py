"""Reproducible waveform-only rhythm, median-beat morphology and spectral measures."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import signal

from study import HERE, ROOT, ptb


HP = signal.butter(2, 0.5, btype="highpass", fs=100, output="sos")
QRS = signal.butter(2, [5, 24], btype="bandpass", fs=100, output="sos")
FREQ = np.fft.rfftfreq(1000, d=.01)
WINDOWS = [(0,18),(18,26),(26,38),(38,50),(50,77)]


def describe(x):
    x = signal.sosfiltfilt(HP, np.asarray(x, dtype=np.float32), axis=-1)
    q = signal.sosfiltfilt(QRS, x[[0,1,6,9,10]], axis=-1)
    lead_scale = np.maximum(np.quantile(np.abs(q), .95, axis=1), .015)
    energy = np.mean(np.square(q/lead_scale[:,None]),axis=0)
    smooth = np.convolve(energy, np.ones(7)/7.0, mode="same")
    low, high = np.quantile(smooth,[.25,.975])
    peaks = signal.find_peaks(smooth, distance=25, prominence=max(.12*(high-low),1e-6))[0]
    if len(peaks):
        peaks = np.unique([max(0,p-4)+int(np.argmax(energy[max(0,p-4):min(len(energy),p+5)])) for p in peaks])
    middle = peaks[(peaks >= 28) & (peaks <= 951)]
    rr = np.diff(peaks) * .01
    rr = rr[(rr >= .22) & (rr <= 3.)]
    rhythm = [len(peaks), len(middle), np.median(rr) if len(rr) else 0, np.std(rr) if len(rr) else 0,
              np.mean(np.abs(np.diff(rr))) if len(rr)>1 else 0, *(np.quantile(rr,[.1,.25,.75,.9]) if len(rr) else [0]*4)]
    if len(middle):
        beats = np.stack([x[:,p-28:p+49] for p in middle])
        template = np.median(beats,axis=0)
        spread = np.median(np.abs(beats-template[None]),axis=0)
    else:
        template = np.zeros((12,77))
        spread = np.zeros_like(template)
    power = np.square(np.abs(np.fft.rfft(x,axis=-1)))/x.shape[1]**2
    bands = [np.log1p(1000*power[:,(FREQ>=lo)&(FREQ<hi)].sum(1))
             for lo,hi in [(0.5,3),(3,8),(8,15),(15,25),(25,40)]]
    parts = [np.asarray(rhythm), template[:,::2].ravel(),
             np.quantile(x,[.01,.1,.5,.9,.99],axis=1).ravel(), *bands]
    for lo,hi in WINDOWS:
        seg = template[:,lo:hi]
        parts.extend([seg.min(1), seg.max(1), seg.mean(1), np.abs(seg).mean(1), spread[:,lo:hi].mean(1)])
    out = np.concatenate(parts).astype(np.float32)
    assert np.isfinite(out).all()
    return out


def extract(split):
    if split != "dev" and not (HERE / "model_lock.json").exists():
        raise RuntimeError("Freeze predictor before evaluation.")
    if split in ("dev","test"):
        rows=ptb(split).source_row.to_numpy()
        x=np.load(ROOT/"outputs/ptbxl_ecgs_100hz.npy",mmap_mode="r")
    else:
        x=np.load(HERE/f"{split}_100.npy",mmap_mode="r")
        rows=np.arange(len(x))
    start_path=HERE/f"{split}_morph_features.partial.npy"
    out=None
    with ThreadPoolExecutor(max_workers=4) as workers:
        for start in range(0,len(rows),128):
            feats=np.stack(list(workers.map(describe,x[rows[start:start+128]])))
            if out is None:
                out=np.lib.format.open_memmap(start_path,mode="w+",dtype=np.float32,shape=(len(rows),feats.shape[1]))
            out[start:start+len(feats)]=feats
            if start % 4096 == 0:
                print("morphology",split,start,"/",len(rows),flush=True)
    out.flush()
    del out
    start_path.replace(HERE/f"{split}_morph_features.npy")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split")
    extract(p.parse_args().split)
