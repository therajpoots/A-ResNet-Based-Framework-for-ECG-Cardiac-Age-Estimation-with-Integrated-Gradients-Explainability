"""Choose only among localized weight rules, record exact edits and test three channels in isolation."""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from run_experiment import (
    HERE, ORIGINAL, EARLIER, LOCK, PROTOCOL, data_manifest, split_frame, confirmation_patient,
    setup, digest, load_checkpoint, build_model, predict_rows, read_json, write_json, mae,
    validation_line,
)
from weight_edits import make_edit, conv_bn_pairs, affine_map


TARGET = HERE / "targeted_model.pth"
TARGET_LOCK = HERE / "targeted_lock.json"
ADDENDUM = HERE / "localization_protocol.json"
HEAD_RULE = "Replace each sign-reversing final-layer coefficient with its two-snapshot midpoint."


def summarize_channels(current, prior, selected, rule):
    rows = []
    for key, bn in conv_bn_pairs(current):
        a = affine_map(current, key, bn)[0]
        b = affine_map(prior, key, bn)[0]
        gain = a.flatten(1).norm(dim=1)
        log_gain = gain.clamp_min(1e-20).log()
        mid = log_gain.median()
        mad = (log_gain - mid).abs().median()
        score = (log_gain - mid) / (1.4826 * mad.clamp_min(1e-20))
        agreement = F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)
        counts = (selected[key] != current[key]).flatten(1).sum(dim=1)
        bn_change = (selected[bn + ".bias"] != current[bn + ".bias"]).long()
        moved = (selected[key] - current[key]).abs().flatten(1)
        max_index = moved.argmax(dim=1)
        tap = current[key].shape[2]
        for ch in range(len(gain)):
            j = int(max_index[ch])
            inp, k = divmod(j, tap)
            rows.append(dict(tensor=key, channel=ch, bn_tensor=bn + ".bias", effective_cosine=float(agreement[ch]),
                             gain_epoch17=float(gain[ch]), robust_log_gain_score=float(score[ch]),
                             changed_coefficients=int(counts[ch] + bn_change[ch]),
                             representative_input_channel=inp, representative_kernel_index=k,
                             representative_original=float(current[key][ch, inp, k]),
                             representative_earlier=float(prior[key][ch, inp, k]),
                             representative_edited=float(selected[key][ch, inp, k]),
                             anomaly_rank_value=float(score[ch] if rule == "cap_late_gain" else -agreement[ch])))
    key = "fc.weight"
    for j in range(current[key].numel()):
        a, b, c = (float(s[key][0, j]) for s in (current, prior, selected))
        rows.append(dict(tensor=key, channel=j, changed_coefficients=int(a != c), sign_reversal=a*b < 0,
                         representative_input_channel=j, representative_original=a,
                         representative_earlier=b, representative_edited=c,
                         anomaly_rank_value=abs(a-b) if rule == "repair_head_signs" else np.nan))
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "channel_audit.csv", index=False)
    changed = frame[frame.changed_coefficients > 0].sort_values(
        ["anomaly_rank_value", "tensor", "channel"], ascending=[False, True, True])
    changed.to_csv(HERE / "targeted_changes.csv", index=False)
    return changed


def save_exact_changes(current, selected):
    arrays = {}
    changes = {}
    for key, tensor in selected.items():
        idx = (tensor.flatten() != current[key].flatten()).nonzero().flatten()
        if len(idx):
            changes[key] = len(idx)
            arrays[key + "__flat_index"] = idx.numpy().astype(np.int32)
            arrays[key + "__original"] = current[key].flatten()[idx].numpy()
            arrays[key + "__adjusted"] = tensor.flatten()[idx].numpy()
    np.savez_compressed(HERE / "exact_targeted_changes.npz", **arrays)
    return changes


def localized_select():
    if TARGET_LOCK.exists():
        raise FileExistsError("Localized selection already locked")
    device = setup()
    audit = read_json(LOCK)
    assert digest(ORIGINAL) == audit["original_sha256"] and digest(EARLIER) == audit["earlier_sha256"]
    prior = load_checkpoint(EARLIER)["model_state_dict"]
    current = load_checkpoint(ORIGINAL)["model_state_dict"]
    old_results = pd.read_csv(HERE / "validation_candidates.csv")
    candidate_names = ["cap_late_gain", "stabilize_late_filters", "repair_head_signs"]
    candidates = old_results[(old_results.phase == "screen") & old_results.candidate.isin(candidate_names[:2])]
    assert candidates.candidate.tolist() == candidate_names[:2]
    ids, cache = data_manifest()
    val = split_frame(ids, 9)
    keep = val.patient_id.map(confirmation_patient)
    screen, confirm = val[~keep], val[keep]
    refrow = old_results[(old_results.phase == "screen") & (old_results.candidate == "original")].iloc[0].to_dict()
    rows = [refrow, *candidates.to_dict("records")]
    head_model = build_model(make_edit("repair_head_signs", current, prior), device)
    head_pred = predict_rows(head_model, cache, screen.cache_row.to_numpy(), device)
    rows.append(validation_line("screen", "repair_head_signs", screen, head_pred, refrow["mae_years"]))
    del head_model
    winner = min(rows[1:], key=lambda row: row["mae_years"])
    name = winner["candidate"]
    selected = make_edit(name, current, prior)
    rule = next((c["rule"] for c in read_json(PROTOCOL)["candidates"] if c["name"] == name), HEAD_RULE)
    torch.save({"model_state_dict": selected, "architecture": "utils.model.ResNet1D_AgePredictor",
                "sampling_rate_hz": 100, "signal_length": 1000, "edit": name, "edit_rule": rule,
                "source_sha256": digest(ORIGINAL), "reference_sha256": digest(EARLIER),
                "protocol_sha256": digest(ADDENDUM)}, TARGET)
    restored = load_checkpoint(TARGET)["model_state_dict"]
    assert all(torch.equal(restored[k], v) for k, v in selected.items())
    changed_channels = summarize_channels(current, prior, selected, name)
    changes = save_exact_changes(current, selected)
    assert int(changed_channels.changed_coefficients.sum()) == sum(changes.values())
    original_model = build_model(current, device)
    row_ids = confirm.cache_row.to_numpy()
    base = predict_rows(original_model, cache, row_ids, device)
    base_mae = mae(confirm, base)
    modified = predict_rows(build_model(restored, device), cache, row_ids, device)
    rows.append(validation_line("confirmation", "original", confirm, base, base_mae))
    rows.append(validation_line("confirmation", name, confirm, modified, base_mae))
    pd.DataFrame(rows).to_csv(HERE / "localized_validation.csv", index=False)
    param_keys = dict(original_model.named_parameters())
    assert set(changes).issubset(param_keys)
    write_json(TARGET_LOCK, {
        "candidate": name, "rule": rule, "targeted_sha256": digest(TARGET),
        "original_sha256": digest(ORIGINAL), "reference_sha256": digest(EARLIER),
        "protocol_sha256": digest(ADDENDUM), "screen_improvement": float(winner["improvement_years"]),
        "confirmation_improvement": rows[-1]["improvement_years"],
        "passed_both_validation_parts": bool(winner["improvement_years"] > 0 and rows[-1]["improvement_years"] > 0),
        "changed_channels": len(changed_channels), "changed_parameters": sum(changes.values()),
        "changed_by_tensor": changes, "original_total_parameters": sum(p.numel() for p in original_model.parameters()),
        "changed_buffers": 0, "torch_version": str(torch.__version__), "device": str(device),
    })
    # Explain the locked model. No outcome below feeds back into model selection.
    diagnostics = []
    for row in changed_channels.head(3).itertuples():
        key, ch = row.tensor, row.channel
        one = dict(current)
        one[key] = current[key].clone()
        if key == "fc.weight":
            one[key][0, ch] = restored[key][0, ch]
        else:
            one[key][ch] = restored[key][ch]
            one[row.bn_tensor] = current[row.bn_tensor].clone()
            one[row.bn_tensor][ch] = restored[row.bn_tensor][ch]
        pred = predict_rows(build_model(one, device), cache, row_ids, device)
        diagnostics.append(dict(tensor=key, channel=ch, ecgs=len(confirm),
                                confirmation_original_mae=base_mae, isolated_edit_mae=mae(confirm, pred),
                                improvement_years=base_mae-mae(confirm, pred),
                                mean_absolute_prediction_shift=float(np.abs(pred-base).mean())))
    pd.DataFrame(diagnostics).to_csv(HERE / "isolated_channel_checks.csv", index=False)
    print("Localized checkpoint", name, "changed entries", sum(changes.values()), flush=True)


if __name__ == "__main__":
    localized_select()
