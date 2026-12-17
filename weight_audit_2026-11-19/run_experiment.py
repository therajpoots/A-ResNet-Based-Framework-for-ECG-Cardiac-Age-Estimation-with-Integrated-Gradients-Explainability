"""Select the fixed weight edit on PTB-XL fold 9, then test the locked file."""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from inspect_weights import HERE, ROOT, ORIGINAL, EARLIER, digest, load_checkpoint
from weight_edits import make_edit

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from utils.model import ResNet1D_AgePredictor


OUTPUT = ROOT / "outputs"
EDITED = HERE / "adjusted_model.pth"
LOCK = HERE / "selection_lock.json"
PROTOCOL = HERE / "protocol.json"
BATCH = 64


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def setup():
    torch.set_num_threads(4)
    torch.manual_seed(124)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(state, device):
    model = ResNet1D_AgePredictor(fs=100)
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval().to(device)


@torch.inference_mode()
def predict_batch(model, signals, device):
    x = np.ascontiguousarray(signals, dtype=np.float32)
    if x.shape[1:] != (12, 1000) or not np.isfinite(x).all():
        raise ValueError("Invalid ECG batch")
    values = model(torch.from_numpy(x).to(device)).cpu().numpy().astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite predictions")
    return values


def predict_rows(model, cache, rows, device):
    return np.concatenate([predict_batch(model, cache[rows[s:s + BATCH]], device)
                           for s in range(0, len(rows), BATCH)])


def data_manifest():
    ids = pd.read_csv(OUTPUT / "cohort_metadata.csv", usecols=["ecg_id", "patient_id", "strat_fold"])
    assert ids.notna().all().all() and ids.ecg_id.is_unique
    assert (ids.patient_id % 1 == 0).all() and ids.strat_fold.between(1, 10).all()
    ids["patient_id"] = ids.patient_id.astype(int)
    ids["cache_row"] = np.arange(len(ids))
    assert ids.groupby("patient_id").strat_fold.nunique().max() == 1
    for name, mask in (("train", ids.strat_fold <= 8), ("val", ids.strat_fold == 9), ("test", ids.strat_fold == 10)):
        np.testing.assert_array_equal(ids.loc[mask, "ecg_id"], np.load(ROOT / "splits" / f"{name}_ids.npy"))
    cache = np.load(OUTPUT / "ptbxl_ecgs_100hz.npy", mmap_mode="r")
    assert cache.shape == (len(ids), 12, 1000) and cache.dtype == np.float32
    return ids, cache


def split_frame(ids, fold):
    name = {9: "val", 10: "test"}[fold]
    expected = ids[ids.strat_fold == fold]
    raw_check = read_json(HERE / f"raw_verification_{name}.json")
    assert raw_check["records"] == len(expected) and raw_check["max_waveform_difference_mv"] == 0.0
    assert raw_check["metadata_sha256"] == digest(OUTPUT / "cohort_metadata.csv")
    # The split-specific file supplies the reference prediction for a parity
    # check. The ages and patient IDs are independently checked against metadata.
    records = pd.read_csv(OUTPUT / f"{name}_predictions.csv", usecols=["ecg_id", "patient_id", "age", "pred_age"])
    assert len(expected) == len(records) and set(records.ecg_id) == set(expected.ecg_id)
    frame = expected.merge(records, on=["ecg_id", "patient_id"], how="left", validate="one_to_one")
    source = pd.read_csv(OUTPUT / "cohort_metadata.csv", usecols=["ecg_id", "age"]).set_index("ecg_id")
    np.testing.assert_array_equal(frame.age, source.loc[frame.ecg_id, "age"])
    assert frame.notna().all().all() and frame.age.between(18, 89).all()
    return frame.rename(columns={"pred_age": "archived_original"})


def confirmation_patient(patient_id):
    digest_bytes = hashlib.sha256(f"cardiac-age-v1|{int(patient_id)}".encode()).digest()
    return int.from_bytes(digest_bytes[:8], "big") % 3 == 0


def mae(frame, predictions):
    return float(np.abs(frame.age.to_numpy() - predictions).mean())


def archived_discrepancy(frame, original):
    # These prediction CSVs predate the supplied checkpoint. Keep the discrepancy
    # for provenance. Raw-record parity and the checkpoint's own validation MAE
    # independently identify the inputs and baseline for the paired comparison.
    return float(np.max(np.abs(frame.archived_original - original)))


def validation_line(phase, name, frame, prediction, base_mae):
    result = dict(phase=phase, candidate=name, ecgs=len(frame), patients=int(frame.patient_id.nunique()),
                  mae_years=mae(frame, prediction), improvement_years=base_mae - mae(frame, prediction))
    print(f"{phase:<12} {name:<26} MAE {result['mae_years']:.5f}", flush=True)
    return result


def select():
    if LOCK.exists():
        raise FileExistsError("A locked checkpoint already exists. Run the test stage or reproduce in a fresh folder.")
    device = setup()
    print("Inference device", device, flush=True)
    audit = read_json(HERE / "weight_inspection.json")
    assert digest(ORIGINAL) == audit["original_sha256"] and digest(EARLIER) == audit["earlier_sha256"]
    protocol = read_json(PROTOCOL)
    best, earlier = load_checkpoint(ORIGINAL), load_checkpoint(EARLIER)
    current, prior = best["model_state_dict"], earlier["model_state_dict"]
    ids, cache = data_manifest()
    validation = split_frame(ids, 9)
    confirm_mask = validation.patient_id.map(confirmation_patient)
    screen = validation.loc[~confirm_mask]
    confirm = validation.loc[confirm_mask]
    assert set(screen.patient_id).isdisjoint(confirm.patient_id)
    base_model = build_model(current, device)
    screen_base = predict_rows(base_model, cache, screen.cache_row.to_numpy(), device)
    parity_screen = archived_discrepancy(screen, screen_base)
    baseline_mae = mae(screen, screen_base)
    lines = [validation_line("screen", "original", screen, screen_base, baseline_mae)]
    for candidate in protocol["candidates"]:
        name = candidate["name"]
        model = build_model(make_edit(name, current, prior), device)
        pred = predict_rows(model, cache, screen.cache_row.to_numpy(), device)
        lines.append(validation_line("screen", name, screen, pred, baseline_mae))
        del model

    winner = min(lines[1:], key=lambda row: row["mae_years"])
    name = winner["candidate"]
    chosen = make_edit(name, current, prior)
    param_keys = dict(base_model.named_parameters())
    changed = {k: int((v != current[k]).sum()) for k, v in chosen.items() if v.is_floating_point()}
    changed = {k: n for k, n in changed.items() if n}
    assert changed and all(torch.isfinite(v).all() for v in chosen.values() if v.is_floating_point())
    checkpoint = {
        "model_state_dict": chosen, "architecture": "utils.model.ResNet1D_AgePredictor",
        "sampling_rate_hz": 100, "signal_length": 1000, "edit": name,
        "edit_rule": next(c["rule"] for c in protocol["candidates"] if c["name"] == name),
        "source_sha256": audit["original_sha256"], "reference_sha256": audit["earlier_sha256"],
        "protocol_sha256": digest(PROTOCOL),
    }
    torch.save(checkpoint, EDITED)
    saved = load_checkpoint(EDITED)
    assert all(torch.equal(v, saved["model_state_dict"][k]) for k, v in chosen.items())
    confirm_base = predict_rows(base_model, cache, confirm.cache_row.to_numpy(), device)
    parity_confirm = archived_discrepancy(confirm, confirm_base)
    confirm_pred = predict_rows(build_model(saved["model_state_dict"], device), cache, confirm.cache_row.to_numpy(), device)
    confirm_mae = mae(confirm, confirm_base)
    lines.append(validation_line("confirmation", "original", confirm, confirm_base, confirm_mae))
    lines.append(validation_line("confirmation", name, confirm, confirm_pred, confirm_mae))
    pd.DataFrame(lines).to_csv(HERE / "validation_candidates.csv", index=False)
    lock = {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(), "candidate": name,
        "edit_rule": checkpoint["edit_rule"], "adjusted_sha256": digest(EDITED),
        "original_sha256": digest(ORIGINAL), "earlier_sha256": digest(EARLIER), "protocol_sha256": digest(PROTOCOL),
        "screen_improvement": winner["improvement_years"], "confirmation_improvement": lines[-1]["improvement_years"],
        "passed_both_validation_parts": winner["improvement_years"] > 0 and lines[-1]["improvement_years"] > 0,
        "validation_original_max_discrepancy_vs_archive_years": max(parity_screen, parity_confirm),
        "validation_original_mae": (baseline_mae * len(screen) + confirm_mae * len(confirm)) / len(validation),
        "changed_trainable_entries": sum(n for k, n in changed.items() if k in param_keys),
        "changed_buffer_entries": sum(n for k, n in changed.items() if k not in param_keys),
        "changed_by_tensor": changed,
        "torch_version": str(torch.__version__), "device": str(device),
    }
    assert abs(lock["validation_original_mae"] - float(best["val_mae"])) < 1e-3
    write_json(LOCK, lock)
    print("Locked", name, lock["adjusted_sha256"], flush=True)


def locked_models(device):
    from localize import TARGET, TARGET_LOCK, ADDENDUM
    lock = read_json(LOCK)
    local = read_json(TARGET_LOCK)
    assert digest(TARGET) == local["targeted_sha256"] and digest(ADDENDUM) == local["protocol_sha256"]
    assert digest(EDITED) == lock["adjusted_sha256"] and digest(ORIGINAL) == lock["original_sha256"]
    assert digest(PROTOCOL) == lock["protocol_sha256"]
    paths = {"original": ORIGINAL, "adjusted": TARGET}
    if local["candidate"] != lock["candidate"]:
        paths["comparison"] = EDITED
    else:
        first = load_checkpoint(TARGET)["model_state_dict"]
        second = load_checkpoint(EDITED)["model_state_dict"]
        assert all(torch.equal(v, second[k]) for k, v in first.items())
    return {name: build_model(load_checkpoint(path)["model_state_dict"], device) for name, path in paths.items()}


def test():
    device = setup()
    models = locked_models(device)
    ids, cache = data_manifest()
    frame = split_frame(ids, 10)
    rows = frame.cache_row.to_numpy()
    predictions = frame[["ecg_id", "patient_id", "age"]].copy()
    for name, model in models.items():
        col = name + "_age_prediction"
        predictions[col] = predict_rows(model, cache, rows, device)
        predictions[name + "_absolute_error"] = (predictions[col] - predictions.age).abs()
    discrepancy = archived_discrepancy(frame, predictions.original_age_prediction.to_numpy())
    predictions.to_csv(HERE / "test_predictions.csv", index=False)
    write_json(HERE / "test_integrity.json", {
        "ecgs": len(frame), "patients": int(frame.patient_id.nunique()), "age_min": float(frame.age.min()),
        "age_max": float(frame.age.max()), "max_original_discrepancy_vs_archive_years": discrepancy,
        "predictions_sha256": digest(HERE / "test_predictions.csv"),
        "targeted_sha256": digest(HERE / "targeted_model.pth"), "comparison_sha256": digest(EDITED),
        "original_sha256": digest(ORIGINAL),
        "cross_split_patient_overlap": 0, "manifest_ecg_ids_match_all_three_saved_splits": True,
        "torch_version": str(torch.__version__), "device": str(device),
    })
    print("Test ECGs", len(frame), "original MAE", predictions.original_absolute_error.mean(),
          "adjusted MAE", predictions.adjusted_absolute_error.mean(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "test"])
    args = parser.parse_args()
    (select if args.stage == "select" else test)()
