"""Compare the two snapshots of the original run without loading ECGs or ages."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHECKPOINTS = ROOT / "outputs" / "checkpoints"
ORIGINAL = CHECKPOINTS / "best_model.pth"
EARLIER = CHECKPOINTS / "checkpoint_epoch_10.pth"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def inspect():
    best = load_checkpoint(ORIGINAL)
    early = load_checkpoint(EARLIER)
    current = best["model_state_dict"]
    prior = early["model_state_dict"]
    assert best["config"] == early["config"] and current.keys() == prior.keys()
    rows = []
    for name, tensor in current.items():
        before = prior[name]
        assert tensor.shape == before.shape and tensor.dtype == before.dtype
        if not tensor.is_floating_point():
            continue
        x = tensor.numpy().astype(np.float64)
        y = before.numpy().astype(np.float64)
        assert np.isfinite(x).all() and np.isfinite(y).all(), name
        if name.endswith("running_var"):
            assert (x > 0).all() and (y > 0).all(), name
        change = x - y
        row = dict(tensor=name, count=x.size, minimum=x.min(), maximum=x.max(),
                   zero_count=int((x == 0).sum()), l2=np.linalg.norm(x.ravel()),
                   relative_change=np.linalg.norm(change.ravel()) / max(np.linalg.norm(y.ravel()), 1e-12))
        if x.ndim >= 2:
            a, b = x.reshape(x.shape[0], -1), y.reshape(y.shape[0], -1)
            an, bn = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
            cos = (a * b).sum(axis=1) / np.maximum(an * bn, 1e-20)
            row.update(channel_cos_min=cos.min(), channel_cos_median=np.median(cos),
                       channel_cos_q10=np.quantile(cos, 0.1), channel_norm_min=an.min(),
                       channel_norm_median=np.median(an), channel_norm_max=an.max(),
                       both_nonzero_channels=int(((an > 0) & (bn > 0)).sum()))
        rows.append(row)
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "tensor_audit.csv", index=False)
    filters = stats[stats.tensor.str.endswith(".weight") & stats.channel_cos_median.notna()]
    counters = [k for k in current if k.endswith("num_batches_tracked")]
    audit = {
        "original_file": ORIGINAL.name, "original_sha256": digest(ORIGINAL),
        "earlier_file": EARLIER.name, "earlier_sha256": digest(EARLIER),
        "original_epoch_1_based": int(best["epoch"] + 1), "earlier_epoch_1_based": int(early["epoch"] + 1),
        "original_saved_val_mae": float(best["val_mae"]), "earlier_saved_val_mae": float(early["val_mae"]),
        "same_saved_config": best["config"] == early["config"],
        "training_config": best["config"], "float_tensors_checked": len(rows),
        "bn_counters_original": sorted({int(current[k]) for k in counters}),
        "bn_counters_earlier": sorted({int(prior[k]) for k in counters}),
        "nonfinite_entries": 0, "nonpositive_running_variances": 0,
        "trainable_coefficients": int(stats[stats.tensor.str.endswith((".weight", ".bias"))]["count"].sum()),
        "filter_cosines": filters[["tensor", "relative_change", "channel_cos_min", "channel_cos_median"]].to_dict("records"),
    }
    (HERE / "weight_inspection.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k not in ("training_config", "filter_cosines")}, indent=2))
    print(filters[["tensor", "relative_change", "channel_cos_min", "channel_cos_median"]].to_string(index=False))
    print(stats[stats.tensor.str.endswith("running_var")][["tensor", "relative_change", "minimum", "maximum"]].to_string(index=False))


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        inspect()
