"""Account for the localized prediction change using the nine frozen head coefficients."""

import numpy as np
import pandas as pd
import torch

from run_experiment import (
    HERE, ORIGINAL, BATCH, setup, load_checkpoint, build_model, data_manifest, split_frame,
    confirmation_patient, read_json, write_json, digest, predict_batch,
)


@torch.inference_mode()
def main():
    lock = read_json(HERE / "targeted_lock.json")
    target = HERE / "targeted_model.pth"
    assert lock["candidate"] == "repair_head_signs" and digest(target) == lock["targeted_sha256"]
    device = setup()
    old = load_checkpoint(ORIGINAL)["model_state_dict"]
    new = load_checkpoint(target)["model_state_dict"]
    model = build_model(old, device)
    edited = build_model(new, device)
    delta = (new["fc.weight"] - old["fc.weight"])[0]
    changed = delta.nonzero().flatten().numpy()
    assert (delta[changed] > 0).all()
    ids, cache = data_manifest()
    val = split_frame(ids, 9)
    rows = val[val.patient_id.map(confirmation_patient)]
    features = []

    def save_input(module, inputs):
        features.append(inputs[0][:, changed].cpu().numpy().astype(np.float64))

    handle = model.fc.register_forward_pre_hook(save_input)
    base, adj = [], []
    for start in range(0, len(rows), BATCH):
        signals = cache[rows.cache_row.iloc[start:start+BATCH].to_numpy()]
        base.append(predict_batch(model, signals, device))
        adj.append(predict_batch(edited, signals, device))
    handle.remove()
    h = np.concatenate(features)
    base, adj = np.concatenate(base), np.concatenate(adj)
    assert (h >= 0).all()
    contributions = h * delta[changed].numpy()
    verify = float(np.max(np.abs(contributions.sum(axis=1) - (adj - base))))
    assert verify < 5e-5
    detail = pd.read_csv(HERE / "targeted_changes.csv").set_index("channel")
    detail = detail.loc[changed, ["representative_earlier", "representative_original", "representative_edited"]]
    detail.columns = ["epoch10_weight", "supplied_epoch17_weight", "edited_weight"]
    detail["weight_change"] = delta[changed].numpy()
    detail["fraction_positive_activations"] = (h > 0).mean(axis=0)
    detail["mean_years_added"] = contributions.mean(axis=0)
    detail["maximum_years_added"] = contributions.max(axis=0)
    err = np.abs(base - rows.age.to_numpy())
    separate_errors = np.abs(base[:, None] + contributions - rows.age.to_numpy()[:, None])
    detail["isolated_mae_improvement_years"] = (err[:, None] - separate_errors).mean(axis=0)
    detail.to_csv(HERE / "head_weight_effects.csv")
    write_json(HERE / "head_effect_summary.json", {
        "population": "Fold 9 confirmation patients", "ecgs": len(rows),
        "positive_to_negative_sign_flips": len(changed), "largest_decomposition_discrepancy_years": verify,
        "combined_mean_years_added": float((adj-base).mean()), "combined_maximum_years_added": float((adj-base).max()),
        "combined_minimum_years_added": float((adj-base).min()),
        "explanation": "Nonnegative global-average-pooled ReLU features multiplied by nine positive weight changes.",
    })


if __name__ == "__main__":
    main()
