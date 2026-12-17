"""Shared loaders for the attribution analysis: data, models and the verified model set.

Every network here has the supplied ResNet-1D architecture, so integrated gradients apply to all of
them. The transfer fusion is not differentiable end to end (CatBoost heads) and is not included.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WT = ROOT / "weight_target_20pct"
WA = ROOT / "weight_audit_2026-11-19"
CONTROLS = ROOT / "publication_validation" / "runtime" / "controls"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WA))
from utils.model import ResNet1D_AgePredictor  # noqa: E402
from weight_edits import make_edit  # noqa: E402

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 100

# Einthoven-Goldberger basis of the six limb leads (columns: leads I and II).
LIMB_BASIS = np.array([[1, 0], [0, 1], [-1, 1], [-0.5, -0.5], [1, -0.5], [-0.5, 1]], dtype=np.float64)
LIMB_PROJECTOR = LIMB_BASIS @ np.linalg.inv(LIMB_BASIS.T @ LIMB_BASIS) @ LIMB_BASIS.T


def load_state(path: Path) -> dict:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(saved, dict) and "model_state_dict" in saved:
        saved = saved["model_state_dict"]
    if isinstance(saved, dict) and "state_dict" in saved:
        saved = saved["state_dict"]
    return saved


def network(state: dict, device) -> ResNet1D_AgePredictor:
    model = ResNet1D_AgePredictor(fs=FS)
    model.load_state_dict(state)
    return model.to(device).eval()


def model_states() -> dict[str, dict]:
    """Supplied network, its direct edits and independently retrained comparison networks."""
    supplied = load_state(WT / "assets" / "base_state.pth")
    epoch17 = load_state(ROOT / "outputs" / "checkpoints" / "best_model.pth")
    epoch10 = load_state(ROOT / "outputs" / "checkpoints" / "checkpoint_epoch_10.pth")
    states = {
        "supplied": supplied,
        "agent_edit": load_state(WT / "contrast_head.pth"),
        "limb_projection": load_state(WT / "limb_projection.pth"),
        "interpolation_75_25": make_edit("blend_quarter", epoch17, epoch10),
        "donor_alignment": load_state(WT / "donor_alignment.pth"),
    }
    for seed in (29, 71, 124, 495):
        path = CONTROLS / f"seed_{seed}.pt"
        if path.exists():
            states[f"seed_{seed}"] = load_state(path)
    return states


def fold10_frame() -> pd.DataFrame:
    """Fold-10 ECGs with their row in the 100 Hz waveform cache and archived predictions."""
    meta = pd.read_csv(ROOT / "outputs" / "cohort_metadata.csv")
    meta["source_row"] = np.arange(len(meta))
    test = meta[meta.strat_fold == 10].reset_index(drop=True)
    archived = pd.read_csv(WT / "test_predictions.csv")
    test = test.merge(archived[["record_id", "base", "contrast_head", "limb_projection", "donor_alignment"]],
                      left_on="ecg_id", right_on="record_id", how="left")
    audit = pd.read_csv(WA / "test_predictions.csv")
    id_column = "record_id" if "record_id" in audit.columns else "ecg_id"
    test = test.merge(audit[[id_column, "comparison_age_prediction"]].rename(columns={id_column: "ecg_id"}),
                      on="ecg_id", how="left")
    return test


def waveforms(rows: np.ndarray) -> np.ndarray:
    cache = np.load(ROOT / "outputs" / "ptbxl_ecgs_100hz.npy", mmap_mode="r")
    return np.asarray(cache[np.sort(rows)], dtype=np.float32)[np.argsort(np.argsort(rows))]


@torch.no_grad()
def predict(model, x: np.ndarray, device, batch: int = 256) -> np.ndarray:
    out = []
    for start in range(0, len(x), batch):
        out.append(model(torch.from_numpy(x[start:start + batch]).to(device)).float().cpu().numpy())
    return np.concatenate(out)


def device_setup(seed: int = 20261217):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    device = device_setup()
    frame = fold10_frame()
    x = waveforms(frame.source_row.to_numpy())
    print("waveforms", x.shape, x.dtype, "device", device)
    reference = {"supplied": "base", "agent_edit": "contrast_head", "limb_projection": "limb_projection",
                 "donor_alignment": "donor_alignment", "interpolation_75_25": "comparison_age_prediction"}
    for name, state in model_states().items():
        pred = predict(network(state, device), x, device)
        mae = np.abs(pred - frame.age.to_numpy()).mean()
        line = f"{name:22s} fold-10 MAE {mae:.4f}"
        if name in reference:
            diff = np.abs(pred - frame[reference[name]].to_numpy()).max()
            line += f"   max |diff| vs archived {diff:.2e}"
        print(line)
