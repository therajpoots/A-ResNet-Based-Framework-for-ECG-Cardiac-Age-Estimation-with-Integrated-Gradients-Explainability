"""Population-level integrated-gradient (IG) analysis of the supplied network and its direct edits.

Answers the reviewer request for population-level, stability-tested and physiologically checked
explanations, and measures how each direct weight edit changes them.

Sample: one ECG per PTB-XL fold-10 patient (first recording by ECG identifier).
Attribution: IG with a zero-voltage baseline and 64 midpoint steps (years per 10-ms sample).
Analyses:
  1. Age-band butterflies: beat-aligned median templates of voltage and signed IG for all 12 leads.
  2. Stability: integration steps, input noise, baseline choice, split-half reliability and agreement
     with four independently retrained networks.
  3. Faithfulness: directional deletion of 250-ms lead windows and sensitivity-n correlation.
  4. Sanity check: cascading randomization of the learned weights.
  5. Edit effects: similarity to the supplied explanations, edit attribution maps (IG difference),
     limb-lead sensitivity outside the Einthoven-Goldberger subspace and explanation change under
     non-physiological limb-lead perturbations.
  6. Physiological concordance: do attributions concentrate where the waveform itself changes with age?

Run from this folder with a PyTorch interpreter (CUDA recommended; about 30 minutes on a 4 GB GPU):
    python -B ig_xai_analysis.py
Large per-ECG arrays are cached in _ig_cache (not for version control); summaries go to ./xai.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import signal, stats
from scipy.ndimage import gaussian_filter1d

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))   # embeddable Python omits the script folder
from xai_models import (HERE, LEADS, LIMB_PROJECTOR, device_setup, fold10_frame, model_states, network,  # noqa: E402
                        waveforms)

CACHE = HERE / "_ig_cache"
OUT = HERE / "xai"
SEED = 20261217
STEPS = 64
PER_BATCH = 4                      # ECGs per IG pass (x 64 steps = 256 inputs)
BANDS = [(18, 29), (30, 39), (40, 49), (50, 59), (60, 69), (70, 79), (80, 89)]
PRE, POST = 28, 48                 # beat window -280 to +470 ms at 100 Hz
SEGMENTS = {"P": (-24, -10), "QRS": (-6, 6), "ST-T": (6, 44)}
WINDOW = 25                        # 250-ms lead windows for deletion tests
EDITS = ["agent_edit", "limb_projection", "interpolation_75_25", "donor_alignment"]
SEEDS = ["seed_29", "seed_71", "seed_124", "seed_495"]
T0 = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - T0:7.1f} s] {message}", flush=True)


# ---------------------------------------------------------------------------
# Attribution
# ---------------------------------------------------------------------------

def freeze(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def integrated_gradients(model, x, device, baseline=None, steps=STEPS, per_batch=PER_BATCH):
    """Return IG, path-averaged gradients, f(x) and f(baseline)."""
    n = len(x)
    alphas = ((torch.arange(steps, device=device, dtype=torch.float32) + 0.5) / steps).view(1, steps, 1, 1)
    ig = np.empty_like(x)
    mean_grad = np.empty_like(x)
    f_x = np.empty(n, np.float64)
    f_b = np.empty(n, np.float64)
    batch = max(1, per_batch * STEPS // steps)
    for start in range(0, n, batch):
        xb = torch.from_numpy(x[start:start + batch]).to(device)
        bb = torch.zeros_like(xb) if baseline is None else torch.from_numpy(baseline[start:start + batch]).to(device)
        diff = xb - bb
        path = (bb.unsqueeze(1) + alphas * diff.unsqueeze(1)).reshape(-1, *xb.shape[1:]).requires_grad_(True)
        out = model(path)
        grad = torch.autograd.grad(out.sum(), path)[0].view(len(xb), steps, *xb.shape[1:]).mean(1)
        stop = start + len(xb)
        ig[start:stop] = (diff * grad).cpu().numpy()
        mean_grad[start:stop] = grad.cpu().numpy()
        with torch.no_grad():
            f_x[start:stop] = model(xb).double().cpu().numpy()
            f_b[start:stop] = model(bb).double().cpu().numpy()
    return ig, mean_grad, f_x, f_b


def gradient_times_input(model, x, device, batch=128):
    out = np.empty_like(x)
    for start in range(0, len(x), batch):
        xb = torch.from_numpy(x[start:start + batch]).to(device).requires_grad_(True)
        grad = torch.autograd.grad(model(xb).sum(), xb)[0]
        out[start:start + len(xb)] = (grad * xb).detach().cpu().numpy()
    return out


@torch.no_grad()
def forward(model, x, device, batch=512):
    out = []
    for start in range(0, len(x), batch):
        out.append(model(torch.from_numpy(x[start:start + batch]).to(device)).double().cpu().numpy())
    return np.concatenate(out)


def non_physiological_fraction(grad: np.ndarray) -> np.ndarray:
    """Share of limb-lead sensitivity (path-averaged gradient energy) outside the physiological subspace."""
    limb = grad[:, :6].astype(np.float64)
    outside = np.einsum("ij,njt->nit", np.eye(6) - LIMB_PROJECTOR, limb)
    return (outside ** 2).sum(axis=(1, 2)) / np.maximum((limb ** 2).sum(axis=(1, 2)), 1e-30)


def cached_ig(name, model, x, device):
    """IG for all patients; cached as float32 maps plus the per-ECG scalars (gradients are not kept)."""
    path = CACHE / f"ig_{name}.npz"
    if path.exists():
        data = np.load(path)
        return data["ig"], data["f_x"], data["f_b"], data["npf"]
    ig, grad, f_x, f_b = integrated_gradients(model, x, device)
    npf = non_physiological_fraction(grad)
    del grad
    np.savez(path, ig=ig, f_x=f_x, f_b=f_b, npf=npf)
    return ig, f_x, f_b, npf


# ---------------------------------------------------------------------------
# Beats, templates and summaries
# ---------------------------------------------------------------------------

SOS_QRS = signal.butter(2, [5, 24], btype="bandpass", fs=100, output="sos")


def qrs_centres(ecg: np.ndarray) -> np.ndarray:
    """Multilead QRS-energy detector on leads I, II, V1, V4 and V5 (no labels or fiducials used)."""
    selected = ecg[[0, 1, 6, 9, 10]].astype(np.float64)
    filtered = signal.sosfiltfilt(SOS_QRS, selected, axis=-1)
    centred = filtered - np.median(filtered, axis=1, keepdims=True)
    scale = 1.4826 * np.median(np.abs(centred), axis=1, keepdims=True) + 1e-6
    energy = np.square(filtered / scale).sum(0)
    smooth = np.convolve(energy, np.ones(7) / 7, mode="same")
    peaks, _ = signal.find_peaks(smooth, height=0.3 * np.percentile(smooth, 99), distance=30)
    refined = [max(0, p - 5) + int(np.argmax(energy[max(0, p - 5):p + 6])) for p in peaks]
    return np.unique(np.asarray(refined, dtype=int))


def templates(signals: np.ndarray, centres: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Median beat (12 x 76) per ECG; NaN when no complete beat window exists."""
    out = np.full((len(signals), 12, PRE + POST), np.nan, dtype=np.float64)
    counts = np.zeros(len(signals), dtype=int)
    for i, (sig, cs) in enumerate(zip(signals, centres)):
        keep = [c for c in cs if c - PRE >= 0 and c + POST <= sig.shape[-1]]
        if keep:
            out[i] = np.median(np.stack([sig[:, c - PRE:c + POST] for c in keep]), axis=0)
            counts[i] = len(keep)
    return out, counts


def band_index(age: np.ndarray) -> np.ndarray:
    idx = np.full(len(age), -1)
    for b, (lo, hi) in enumerate(BANDS):
        idx[(age >= lo) & (age <= hi)] = b
    return idx


def segment_slices():
    return {name: slice(PRE + a, PRE + b) for name, (a, b) in SEGMENTS.items()}


def lead_shares(ig: np.ndarray) -> np.ndarray:
    absolute = np.abs(ig).sum(axis=-1)
    return 100 * absolute / absolute.sum(axis=1, keepdims=True)


def segment_shares(template_ig: np.ndarray) -> dict[str, np.ndarray]:
    absolute = np.abs(template_ig)
    total = absolute.sum(axis=(1, 2))
    return {name: 100 * absolute[:, :, s].sum(axis=(1, 2)) / total for name, s in segment_slices().items()}


def flat_spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-ECG Spearman correlation between flattened attribution maps."""
    out = np.empty(len(a))
    for i in range(len(a)):
        out[i] = stats.spearmanr(a[i].ravel(), b[i].ravel()).statistic
    return out


def flat_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a2 = a.reshape(len(a), -1) - a.reshape(len(a), -1).mean(1, keepdims=True)
    b2 = b.reshape(len(b), -1) - b.reshape(len(b), -1).mean(1, keepdims=True)
    return (a2 * b2).sum(1) / np.sqrt((a2 ** 2).sum(1) * (b2 ** 2).sum(1) + 1e-30)


def band_templates(template: np.ndarray, bands: np.ndarray) -> np.ndarray:
    return np.stack([np.nanmean(template[bands == b], axis=0) for b in range(len(BANDS))])


def summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return {"median": float(np.median(values)), "q1": float(np.percentile(values, 25)),
            "q3": float(np.percentile(values, 75)), "mean": float(values.mean()), "n": int(len(values))}


def bootstrap_mean(values: np.ndarray, rng, reps: int = 2000) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), (reps, len(values)))
    means = values[idx].mean(1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def null_space_perturbation(n: int, rng, rms_mv: float = 0.05) -> np.ndarray:
    """Sinusoids (0.5-3 Hz) projected onto the four-dimensional non-physiological limb-lead subspace."""
    null = np.eye(6) - LIMB_PROJECTOR
    t = np.arange(1000) / 100.0
    out = np.zeros((n, 12, 1000), dtype=np.float32)
    for i in range(n):
        freq = rng.uniform(0.5, 3.0, size=6)
        phase = rng.uniform(0, 2 * np.pi, size=6)
        raw = np.sin(2 * np.pi * freq[:, None] * t[None, :] + phase[:, None])
        projected = null @ raw
        projected *= rms_mv / np.sqrt(np.mean(projected ** 2))
        out[i, :6] = projected
    return out


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def main() -> None:
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    device = device_setup(SEED)
    rng = np.random.default_rng(SEED)
    metrics: dict = {"steps": STEPS, "baseline": "zero voltage", "device": torch.cuda.get_device_name(0)
                     if torch.cuda.is_available() else "cpu"}

    frame = fold10_frame().sort_values("ecg_id")
    patients = frame.groupby("patient_id", sort=False).head(1).reset_index(drop=True)
    x = waveforms(patients.source_row.to_numpy())
    age = patients.age.to_numpy(float)
    bands = band_index(age)
    metrics["patients"] = int(len(patients))
    metrics["band_counts"] = [int((bands == b).sum()) for b in range(len(BANDS))]
    log(f"{len(patients)} patients, waveforms {x.shape}")

    centres = [qrs_centres(ecg) for ecg in x]
    volt_template, beat_counts = templates(x, centres)
    has_beat = beat_counts > 0
    metrics["patients_with_complete_beat"] = int(has_beat.sum())
    metrics["beats_per_ecg"] = summary(beat_counts[has_beat])
    log(f"beat templates: {has_beat.sum()} ECGs with complete beats")

    states = model_states()
    models = {name: freeze(network(state, device)) for name, state in states.items()}

    # --- 1. IG for every network ---------------------------------------------------------
    results = {}
    for name, model in models.items():
        ig, f_x, f_b, npf = cached_ig(name, model, x, device)
        completeness = np.abs(ig.astype(np.float64).reshape(len(ig), -1).sum(1) - (f_x - f_b)) / np.maximum(
            np.abs(f_x - f_b), 1e-6)
        ig_template, _ = templates(ig, centres)
        results[name] = dict(ig=ig, f_x=f_x, f_b=f_b, template=ig_template, completeness=completeness, npf=npf)
        log(f"IG {name}: completeness median {np.median(completeness):.4f}, "
            f"non-physiological limb sensitivity {100 * np.mean(npf):.2f}%")
    supplied = results["supplied"]

    # --- 2. Age-band butterflies and shares -------------------------------------------------
    save = {"time_ms": np.arange(-PRE, POST) * 10, "band_counts": np.array(metrics["band_counts"]),
            "voltage": band_templates(volt_template, bands)}
    for name in ["supplied", *EDITS, *SEEDS]:
        if name in results:
            save[f"ig_{name}"] = band_templates(results[name]["template"], bands)
    for name in EDITS:
        save[f"delta_{name}"] = band_templates(results[name]["template"] - supplied["template"], bands)
    np.savez(OUT / "age_band_templates.npz", **save)

    share_rows, segment_rows = [], []
    for name in ["supplied", *EDITS]:
        shares = lead_shares(results[name]["ig"])
        seg = segment_shares(results[name]["template"][has_beat])
        for b in range(-1, len(BANDS)):
            mask = np.ones(len(age), bool) if b < 0 else bands == b
            label = "All" if b < 0 else f"{BANDS[b][0]}-{BANDS[b][1]}"
            row = {"model": name, "band": label, "patients": int(mask.sum())}
            for j, lead in enumerate(LEADS):
                row[lead] = float(shares[mask, j].mean())
            share_rows.append(row)
            seg_mask = mask[has_beat]
            srow = {"model": name, "band": label, "patients": int(seg_mask.sum())}
            for key, values in seg.items():
                mean, lo, hi = bootstrap_mean(values[seg_mask], rng, 1000)
                srow.update({key: mean, f"{key}_lo": lo, f"{key}_hi": hi})
            srow["other"] = 100 - sum(srow[k] for k in SEGMENTS)
            segment_rows.append(srow)
    pd.DataFrame(share_rows).to_csv(OUT / "age_band_lead_shares.csv", index=False)
    pd.DataFrame(segment_rows).to_csv(OUT / "age_band_segment_shares.csv", index=False)

    # Signed segment contributions by age band (years), supplied network.
    signed_rows = []
    for name in ["supplied", "limb_projection"]:
        tmpl = results[name]["template"][has_beat]
        for b in range(len(BANDS)):
            mask = bands[has_beat] == b
            row = {"model": name, "band": f"{BANDS[b][0]}-{BANDS[b][1]}", "patients": int(mask.sum())}
            for key, s in segment_slices().items():
                values = tmpl[mask][:, :, s].sum(axis=(1, 2))
                mean, lo, hi = bootstrap_mean(values, rng, 1000)
                row.update({key: mean, f"{key}_lo": lo, f"{key}_hi": hi})
            signed_rows.append(row)
    pd.DataFrame(signed_rows).to_csv(OUT / "age_band_signed_segments.csv", index=False)
    log("age-band templates and shares written")

    # --- 3. Stability -----------------------------------------------------------------------
    stability = {}
    subset = np.sort(rng.choice(len(x), size=512, replace=False))
    xs = x[subset]
    ig_s = supplied["ig"][subset]
    model = models["supplied"]

    noisy = xs + rng.normal(0, 0.02, size=xs.shape).astype(np.float32)
    ig_noise = integrated_gradients(model, noisy, device)[0]
    stability["input_noise_0.02mV_spearman_abs"] = summary(flat_spearman(np.abs(ig_s), np.abs(ig_noise)))
    stability["input_noise_0.02mV_pearson_signed"] = summary(flat_pearson(ig_s, ig_noise))

    blurred = gaussian_filter1d(xs, sigma=10, axis=-1).astype(np.float32)
    ig_blur = integrated_gradients(model, xs, device, baseline=blurred)[0]
    stability["blurred_baseline_spearman_abs"] = summary(flat_spearman(np.abs(ig_s), np.abs(ig_blur)))
    stability["blurred_baseline_pearson_signed"] = summary(flat_pearson(ig_s, ig_blur))

    small = subset[:128]
    ig_256, _, f_x256, f_b256 = integrated_gradients(model, x[small], device, steps=256)
    stability["steps_64_vs_256_spearman_abs"] = summary(flat_spearman(np.abs(supplied["ig"][small]), np.abs(ig_256)))
    comp256 = np.abs(ig_256.reshape(len(ig_256), -1).sum(1) - (f_x256 - f_b256)) / np.abs(f_x256 - f_b256)
    stability["completeness_error_64_steps"] = summary(supplied["completeness"])
    stability["completeness_error_256_steps"] = summary(comp256)

    reps = []
    tmpl = supplied["template"]
    for _ in range(200):
        r_band = []
        for b in range(len(BANDS)):
            members = np.flatnonzero((bands == b) & has_beat)
            perm = rng.permutation(members)
            half = len(perm) // 2
            a = np.nanmean(tmpl[perm[:half]], axis=0).ravel()
            c = np.nanmean(tmpl[perm[half:]], axis=0).ravel()
            r_band.append(stats.pearsonr(a, c).statistic)
        reps.append(r_band)
    reps = np.asarray(reps)
    stability["split_half_band_template_r"] = {
        f"{lo}-{hi}": {"median": float(np.median(reps[:, b])), "lo": float(np.percentile(reps[:, b], 2.5)),
                       "hi": float(np.percentile(reps[:, b], 97.5))} for b, (lo, hi) in enumerate(BANDS)}

    seed_rows = []
    supplied_bands = band_templates(supplied["template"], bands)
    supplied_share = lead_shares(supplied["ig"]).mean(0)
    for name in SEEDS:
        if name not in results:
            continue
        other_bands = band_templates(results[name]["template"], bands)
        r_t = [stats.pearsonr(supplied_bands[b].ravel(), other_bands[b].ravel()).statistic for b in range(len(BANDS))]
        r_share = stats.pearsonr(supplied_share, lead_shares(results[name]["ig"]).mean(0)).statistic
        seed_rows.append({"network": name, "median_band_template_r": float(np.median(r_t)),
                          "min_band_template_r": float(np.min(r_t)), "lead_share_profile_r": float(r_share),
                          "per_ecg_spearman_abs": float(np.median(flat_spearman(np.abs(supplied["ig"][subset]),
                                                                                np.abs(results[name]["ig"][subset]))))})
    stability["retrained_networks"] = seed_rows
    metrics["stability"] = stability
    log("stability done")

    # --- 4. Faithfulness ----------------------------------------------------------------------
    n_windows = 12 * (1000 // WINDOW)

    def window_sums(attr):
        return attr.reshape(len(attr), 12, 1000 // WINDOW, WINDOW).sum(-1).reshape(len(attr), -1)

    def delete(xb, window_ids):
        out = xb.copy().reshape(12, 1000 // WINDOW, WINDOW)
        for w in window_ids:
            out[w // (1000 // WINDOW), w % (1000 // WINDOW)] = 0.0
        return out.reshape(12, 1000)

    faith_rows, sens_rows = [], []
    fractions = [0.02, 0.05, 0.10, 0.20]
    for name in ["supplied", *EDITS]:
        model = models[name]
        ig_sub = results[name]["ig"][subset]
        sums = window_sums(ig_sub)
        base_pred = results[name]["f_x"][subset]
        energy = window_sums(xs ** 2)
        for frac in fractions:
            k = max(1, int(round(frac * n_windows)))
            batches = {"top_positive": [], "top_negative": [], "top_absolute": [], "top_voltage": [], "random": []}
            for i in range(len(xs)):
                order = np.argsort(sums[i])
                batches["top_positive"].append(delete(xs[i], order[::-1][:k]))
                batches["top_negative"].append(delete(xs[i], order[:k]))
                batches["top_absolute"].append(delete(xs[i], np.argsort(np.abs(sums[i]))[::-1][:k]))
                batches["top_voltage"].append(delete(xs[i], np.argsort(energy[i])[::-1][:k]))
                batches["random"].append(delete(xs[i], rng.choice(n_windows, k, replace=False)))
            row = {"model": name, "fraction": frac, "windows": k}
            for key, arrays in batches.items():
                change = forward(model, np.stack(arrays).astype(np.float32), device) - base_pred
                row[f"{key}_mean_change"] = float(change.mean())
                row[f"{key}_mean_abs_change"] = float(np.abs(change).mean())
            faith_rows.append(row)

        gxi = gradient_times_input(model, xs, device)
        gxi_sums = window_sums(gxi)
        for share in (0.05, 0.10, 0.25):
            k = int(round(share * n_windows))
            r_ig, r_gxi, r_rand = [], [], []
            for i in range(len(xs)):
                picks = [rng.choice(n_windows, k, replace=False) for _ in range(32)]
                deleted = np.stack([delete(xs[i], p) for p in picks]).astype(np.float32)
                actual = base_pred[i] - forward(model, deleted, device)
                r_ig.append(stats.pearsonr([sums[i][p].sum() for p in picks], actual).statistic)
                r_gxi.append(stats.pearsonr([gxi_sums[i][p].sum() for p in picks], actual).statistic)
                random_attr = rng.normal(size=n_windows)
                r_rand.append(stats.pearsonr([random_attr[p].sum() for p in picks], actual).statistic)
            sens_rows.append({"model": name, "subset_share": share, "windows": k,
                              "ig_median_r": float(np.nanmedian(r_ig)), "ig_q1": float(np.nanpercentile(r_ig, 25)),
                              "ig_q3": float(np.nanpercentile(r_ig, 75)),
                              "gradxinput_median_r": float(np.nanmedian(r_gxi)),
                              "random_median_r": float(np.nanmedian(r_rand))})
        log(f"faithfulness {name} done")
    pd.DataFrame(faith_rows).to_csv(OUT / "faithfulness_deletion.csv", index=False)
    pd.DataFrame(sens_rows).to_csv(OUT / "sensitivity_n.csv", index=False)

    # --- 5. Cascading randomization -------------------------------------------------------------
    order = [("readout", ["fc"]), ("stage 4", ["layer4"]), ("stage 3", ["layer3"]), ("stage 2", ["layer2"]),
             ("stage 1", ["layer1"]), ("stem", ["conv1", "bn1"])]
    sanity_subset = subset[:256]
    randomized = copy.deepcopy(models["supplied"])
    torch.manual_seed(SEED)
    sanity_rows = []
    reference_ig = supplied["ig"][sanity_subset]
    for label, names in order:
        for module_name in names:
            for module in getattr(randomized, module_name).modules():
                if hasattr(module, "reset_parameters"):
                    module.reset_parameters()
                if hasattr(module, "reset_running_stats"):
                    module.reset_running_stats()
        freeze(randomized)
        ig_r = integrated_gradients(randomized, x[sanity_subset], device)[0]
        sanity_rows.append({"randomized_through": label,
                            "spearman_abs_median": float(np.median(flat_spearman(np.abs(reference_ig), np.abs(ig_r)))),
                            "pearson_signed_median": float(np.median(flat_pearson(reference_ig, ig_r)))})
        log(f"randomized through {label}: {sanity_rows[-1]}")
    pd.DataFrame(sanity_rows).to_csv(OUT / "randomization_sanity.csv", index=False)

    # --- 6. Edit effects -------------------------------------------------------------------------
    edit_rows = []
    delta_perturb = null_space_perturbation(len(subset), rng)
    perturbed = xs + delta_perturb
    for name in ["supplied", *EDITS]:
        res = results[name]
        row = {"model": name, "non_physiological_limb_sensitivity_pct": float(100 * np.mean(res["npf"])),
               "completeness_error_median": float(np.median(res["completeness"]))}
        if name != "supplied":
            row["spearman_abs_vs_supplied"] = float(np.median(flat_spearman(np.abs(supplied["ig"][subset]),
                                                                            np.abs(res["ig"][subset]))))
            row["pearson_signed_vs_supplied"] = float(np.median(flat_pearson(supplied["ig"], res["ig"])))
            delta = res["ig"] - supplied["ig"]
            expected = (res["f_x"] - supplied["f_x"]) - (res["f_b"] - supplied["f_b"])
            row["edit_attribution_completeness_error_years"] = float(np.median(np.abs(delta.reshape(len(delta), -1).sum(1)
                                                                                     - expected)))
            row["mean_abs_prediction_change_years"] = float(np.mean(np.abs(res["f_x"] - supplied["f_x"])))
            delta_share = lead_shares(delta).mean(0)
            row.update({f"edit_share_{lead}": float(delta_share[j]) for j, lead in enumerate(LEADS)})
        ig_p, _, f_p, _ = integrated_gradients(models[name], perturbed, device)
        ig_clean = res["ig"][subset]
        rel = np.linalg.norm((ig_p - ig_clean).reshape(len(ig_p), -1), axis=1) / np.linalg.norm(
            ig_clean.reshape(len(ig_p), -1), axis=1)
        row["perturbation_relative_ig_change_median"] = float(np.median(rel))
        row["perturbation_spearman_abs_median"] = float(np.median(flat_spearman(np.abs(ig_clean), np.abs(ig_p))))
        row["perturbation_max_prediction_shift_years"] = float(np.max(np.abs(f_p - res["f_x"][subset])))
        limb_change = (ig_p - ig_clean)[:, :6].sum(axis=1)       # limb-lead attribution summed per time sample
        row["perturbation_limb_sum_change_rel"] = float(np.linalg.norm(limb_change) / np.linalg.norm(
            ig_clean[:, :6].sum(axis=1)))
        edit_rows.append(row)
        log(f"edit effects {name}: {row.get('spearman_abs_vs_supplied', 1.0):.4f}")
    pd.DataFrame(edit_rows).to_csv(OUT / "edit_effects.csv", index=False)

    # --- 7. Physiological concordance --------------------------------------------------------------
    keep = has_beat
    v_t = volt_template[keep]
    a_t = supplied["template"][keep]
    ages = age[keep]
    cells = []
    for name, s in segment_slices().items():
        for j, lead in enumerate(LEADS):
            cells.append((name, j, lead, s))

    def concordance(idx):
        r_v, share, r_a = [], [], []
        volt, attr, ages_idx = v_t[idx], a_t[idx], ages[idx]
        absolute = np.abs(attr)
        total = absolute.sum(axis=(1, 2))
        for name, j, lead, s in cells:
            voltage_feature = volt[:, j, s].mean(axis=1)
            attribution_feature = attr[:, j, s].sum(axis=1)
            r_v.append(stats.spearmanr(voltage_feature, ages_idx).statistic)
            r_a.append(stats.spearmanr(attribution_feature, ages_idx).statistic)
            share.append(100 * (absolute[:, j, s].sum(axis=1) / total).mean())
        return np.array(r_v), np.array(share), np.array(r_a)

    all_idx = np.arange(len(ages))
    r_v, share, r_a = concordance(all_idx)
    rho = stats.spearmanr(np.abs(r_v), share).statistic
    rho_a = stats.spearmanr(np.abs(r_v), np.abs(r_a)).statistic
    boot = []
    for _ in range(300):
        idx = rng.integers(0, len(ages), len(ages))
        bv, bs, ba = concordance(idx)
        boot.append((stats.spearmanr(np.abs(bv), bs).statistic, stats.spearmanr(np.abs(bv), np.abs(ba)).statistic))
    boot = np.asarray(boot)
    perm = []
    for _ in range(2000):
        perm.append(stats.spearmanr(np.abs(r_v), rng.permutation(share)).statistic)
    metrics["physiological_concordance"] = {
        "cells": len(cells),
        "rho_voltage_age_vs_attribution_share": float(rho),
        "rho_ci": [float(np.percentile(boot[:, 0], 2.5)), float(np.percentile(boot[:, 0], 97.5))],
        "rho_permutation_p": float((np.sum(np.asarray(perm) >= rho) + 1) / (len(perm) + 1)),
        "rho_voltage_age_vs_attribution_age": float(rho_a),
        "rho_attribution_age_ci": [float(np.percentile(boot[:, 1], 2.5)), float(np.percentile(boot[:, 1], 97.5))],
    }
    pd.DataFrame([{"segment": name, "lead": lead, "voltage_age_rho": float(rv), "attribution_share_pct": float(sh),
                   "attribution_age_rho": float(ra)} for (name, j, lead, s), rv, sh, ra in zip(cells, r_v, share, r_a)]
                 ).to_csv(OUT / "concordance_cells.csv", index=False)
    log(f"concordance rho {rho:.3f}")

    (OUT / "xai_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main()
