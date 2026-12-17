"""Frozen per-cohort model inference using the CUDA runtime."""
import sys
from study import HERE
from encoders import extract
import adapt,beat_transfer,finetune,founder,reference_edit


def run(split):
    assert split in ("test","chapman","sami","ludb") and (HERE/"model_lock.json").exists()
    for n in ("base","donor","code"):
        if not (HERE/f"{split}_{n}_features.npy").exists() or (n=="code" and not (HERE/f"{split}_code_context.npy").exists()):
            extract(n,split)
    if not (HERE/f"{split}_beat_features.npy").exists():
        beat_transfer.extract(split)
    if not (HERE/f"{split}_founder_features.npy").exists():
        founder.extract(split)
    if not (HERE/f"{split}_local_context.npy").exists():
        adapt.local_context(split)
    for name in ("local","code"):
        adapt.score(name,split)
    for name in ("donor","code"):
        finetune.score(name,split)
    reference_edit.score(split)


if __name__=="__main__":
    run(sys.argv[1])
