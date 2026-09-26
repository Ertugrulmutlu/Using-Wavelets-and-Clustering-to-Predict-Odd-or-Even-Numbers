#!/usr/bin/env python3
"""
Wavelet parity V4: post-freeze robustness and scalability experiments.

This script does NOT replace the primary frozen result from V3
(db2, level=3, 32-bit left-aligned binary representation, mean_abs only).
Instead, it runs secondary analyses around that frozen configuration:

  1) OOD magnitude generalization
  2) Subband ablation
  3) Repeated-seed robustness
  4) Learning curve on a larger integer range

Methodological note:
- KMeans is fit only on the designated training features.
- Cluster -> parity calibration uses training labels only.
- Evaluation labels are never used for fitting/calibration.
- The exact parity rule is not used by the model; labels are n % 2 only for
  training calibration and evaluation.
"""

import argparse
import csv
import json
import os
import platform
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pywt
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


# -----------------------------------------------------------------------------
# Frozen primary configuration from V3
# -----------------------------------------------------------------------------
DEFAULT_WAVELET = "db2"
DEFAULT_LEVEL = 3
DEFAULT_SIGNAL_LENGTH = 32
DEFAULT_DWT_MODE = "symmetric"  # PyWavelets default; now made explicit.
DEFAULT_RANDOM_STATE = 42


def subband_names(level: int) -> List[str]:
    """Names matching pywt.wavedec output: [cA_L, cD_L, ..., cD_1]."""
    return [f"A{level}"] + [f"D{i}" for i in range(level, 0, -1)]


def runtime_versions() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pywavelets": pywt.__version__,
        "scikit_learn": sklearn.__version__,
    }


def ensure_range_fits_signal(start: int, end: int, signal_length: int) -> None:
    if start < 0 or end <= start:
        raise ValueError(f"Invalid integer range [{start}, {end}).")
    max_num = end - 1
    if max_num.bit_length() > signal_length:
        raise ValueError(
            f"Range [{start}, {end}) contains {max_num}, which needs "
            f"{max_num.bit_length()} bits, but signal_length={signal_length}."
        )


def validate_wavelet_config(wavelet: str, level: int, signal_length: int) -> None:
    if signal_length < 1:
        raise ValueError("signal_length must be >= 1.")
    w = pywt.Wavelet(wavelet)
    max_supported = pywt.dwt_max_level(signal_length, w.dec_len)
    if level > max_supported:
        raise ValueError(
            f"signal_length={signal_length} supports at most DWT level "
            f"{max_supported} for wavelet='{wavelet}', requested level={level}."
        )


# -----------------------------------------------------------------------------
# Fast vectorized feature extraction
# -----------------------------------------------------------------------------
def numbers_to_left_aligned_bits(
    numbers: np.ndarray,
    signal_length: int,
    mask_lsb: bool = False,
) -> np.ndarray:
    """
    Convert non-negative integers to fixed-width MSB->LSB binary rows.

    For signal_length=8:
      5 -> 00000101

    This is the V3/V4 primary representation: fixed-width LEFT zero-padding.
    """
    numbers = np.asarray(numbers)
    if numbers.ndim != 1:
        raise ValueError("numbers must be a one-dimensional array.")
    if np.any(numbers < 0):
        raise ValueError("Only non-negative integers are supported.")
    if signal_length > 64:
        raise ValueError("This V4 vectorized extractor supports signal_length <= 64.")

    nums = numbers.astype(np.uint64, copy=False)
    if mask_lsb:
        nums = nums & np.uint64(~np.uint64(1))

    shifts = np.arange(signal_length - 1, -1, -1, dtype=np.uint64)
    bits = ((nums[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.float64)
    return bits


def extract_mean_abs_features(
    numbers: np.ndarray,
    wavelet: str,
    level: int,
    signal_length: int,
    dwt_mode: str,
    batch_size: int,
    mask_lsb: bool = False,
) -> np.ndarray:
    """
    Extract ONLY the frozen V3 feature: mean absolute coefficient magnitude.

    Output shape: (N, number_of_subbands)
    Columns follow pywt.wavedec order: A_L, D_L, ..., D_1.

    Extraction is batched and vectorized over samples for scalability.
    """
    numbers = np.asarray(numbers, dtype=np.int64)
    n = len(numbers)
    n_bands = level + 1
    out = np.empty((n, n_bands), dtype=np.float64)

    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        signals = numbers_to_left_aligned_bits(
            numbers[start:stop],
            signal_length=signal_length,
            mask_lsb=mask_lsb,
        )
        coeffs = pywt.wavedec(
            signals,
            wavelet=wavelet,
            mode=dwt_mode,
            level=level,
            axis=1,
        )
        out[start:stop, :] = np.column_stack(
            [np.mean(np.abs(c), axis=1) for c in coeffs]
        )

    return out


# -----------------------------------------------------------------------------
# Leakage-safe 1D-per-subband KMeans + training-label calibration
# -----------------------------------------------------------------------------
def fit_band_calibrator(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
) -> Tuple[List[KMeans], np.ndarray]:
    """
    Fit one k=2 KMeans per subband and derive P_train(odd | cluster).

    These empirical proportions are used as component oddness scores; they are
    not claimed to be calibrated predictive probabilities.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=int)
    n_bands = X_train.shape[1]

    models: List[KMeans] = []
    p_odd = np.empty((n_bands, 2), dtype=np.float64)
    global_p = float(np.mean(y_train))

    for band_idx in range(n_bands):
        x = X_train[:, band_idx].reshape(-1, 1)
        if np.unique(x).size < 2:
            # Rare degenerate case: make a KMeans-like placeholder impossible;
            # for the current frozen configuration this should not occur.
            raise ValueError(
                f"Subband {band_idx} has fewer than 2 unique values in training."
            )

        km = KMeans(n_clusters=2, n_init=20, random_state=random_state)
        clusters = km.fit_predict(x)
        models.append(km)

        for cluster_id in (0, 1):
            members = clusters == cluster_id
            p_odd[band_idx, cluster_id] = (
                float(np.mean(y_train[members])) if np.any(members) else global_p
            )

    return models, p_odd


def component_oddness_scores(
    X: np.ndarray,
    models: Sequence[KMeans],
    p_odd: np.ndarray,
) -> np.ndarray:
    """Return per-sample, per-subband oddness scores, shape (N, bands)."""
    X = np.asarray(X, dtype=np.float64)
    scores = np.empty_like(X, dtype=np.float64)

    for band_idx, model in enumerate(models):
        cluster_ids = model.predict(X[:, band_idx].reshape(-1, 1))
        scores[:, band_idx] = p_odd[band_idx, cluster_ids]

    return scores


def aggregate_scores(component_scores: np.ndarray, band_indices: Sequence[int]) -> np.ndarray:
    band_indices = list(band_indices)
    if not band_indices:
        raise ValueError("At least one subband must be selected.")
    return np.mean(component_scores[:, band_indices], axis=1)


# -----------------------------------------------------------------------------
# Metrics and splitting
# -----------------------------------------------------------------------------
def wilson_interval(correct: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = correct / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (
        z
        * np.sqrt((p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))
        / denom
    )
    return float(center - half), float(center + half)


def evaluate_scores(y_true: np.ndarray, scores: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    preds = (np.asarray(scores) > 0.5).astype(int)
    acc = float(accuracy_score(y_true, preds))
    bal_acc = float(balanced_accuracy_score(y_true, preds))
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    ci_low, ci_high = wilson_interval(int(np.sum(preds == y_true)), len(y_true))
    return {
        "n_samples": int(len(y_true)),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "accuracy_ci95_wilson": [ci_low, ci_high],
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def make_v3_split(
    labels: np.ndarray,
    random_state: int = 42,
    test_size: float = 0.20,
    val_size: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce V3's 60/20/20 stratified split logic."""
    indices = np.arange(len(labels))
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    relative_val_size = val_size / (1.0 - test_size)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=relative_val_size,
        random_state=random_state,
        stratify=labels[train_val_idx],
    )
    return train_idx, val_idx, test_idx


def parse_int_list(value: str) -> List[int]:
    out = [int(x.strip()) for x in value.split(",") if x.strip()]
    if not out:
        raise ValueError("Expected at least one integer.")
    return out


def parse_ranges(value: str) -> List[Tuple[int, int]]:
    """Parse '10001:20001,20001:50001' into half-open ranges."""
    ranges: List[Tuple[int, int]] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid range '{item}'. Expected start:end.")
        a, b = item.split(":", 1)
        start, end = int(a), int(b)
        if start < 0 or end <= start:
            raise ValueError(f"Invalid range '{item}'.")
        ranges.append((start, end))
    if not ranges:
        raise ValueError("At least one OOD range is required.")
    return ranges


def save_csv(path: Path, rows: List[dict], fieldnames: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def common_meta(args: argparse.Namespace) -> dict:
    return {
        "frozen_config": {
            "wavelet": args.wavelet,
            "level": int(args.max_level),
            "signal_length": int(args.signal_length),
            "padding": "left",
            "feature": "mean_abs",
            "subbands": subband_names(args.max_level),
            "dwt_mode": args.dwt_mode,
            "kmeans_k": 2,
            "kmeans_n_init": 20,
            "threshold": 0.5,
        },
        "runtime_versions": runtime_versions(),
    }


# -----------------------------------------------------------------------------
# 1) OOD magnitude generalization
# -----------------------------------------------------------------------------
def run_ood(args: argparse.Namespace, root: Path) -> None:
    out_dir = root / "ood_generalization"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_start, base_end = 0, 10001
    ensure_range_fits_signal(base_start, base_end, args.signal_length)
    ranges = parse_ranges(args.ood_ranges)
    for start, end in ranges:
        ensure_range_fits_signal(start, end, args.signal_length)

    print("\n=== V4 OOD MAGNITUDE GENERALIZATION ===")
    print("Frozen model config: db2/L3/32-bit-left/mean_abs unless overridden.")
    print(
        "Fit data: the SAME 8000 train+validation samples from the frozen V3 "
        "0..10000 split; the original 2001-sample primary test is not used for OOD fitting."
    )
    print("OOD labels are used ONLY for evaluation.\n")

    base_numbers = np.arange(base_start, base_end, dtype=np.int64)
    base_labels = base_numbers % 2
    train_idx, val_idx, primary_test_idx = make_v3_split(
        base_labels, random_state=args.random_state
    )
    final_fit_idx = np.concatenate([train_idx, val_idx])
    train_numbers = base_numbers[final_fit_idx]
    y_train = base_labels[final_fit_idx]

    X_train = extract_mean_abs_features(
        train_numbers,
        wavelet=args.wavelet,
        level=args.max_level,
        signal_length=args.signal_length,
        dwt_mode=args.dwt_mode,
        batch_size=args.batch_size,
    )
    models, p_odd = fit_band_calibrator(X_train, y_train, args.random_state)
    train_scores = aggregate_scores(
        component_oddness_scores(X_train, models, p_odd),
        range(X_train.shape[1]),
    )
    train_metrics = evaluate_scores(y_train, train_scores)

    rows: List[dict] = []
    details: Dict[str, dict] = {}

    print(
        f"Fit-set accuracy (8000 frozen train+val samples): "
        f"{100*train_metrics['accuracy']:.2f}%"
    )
    print("-" * 88)
    print(f"{'OOD range':22s} {'N':>10s} {'Accuracy':>10s} {'Balanced':>10s} {'95% CI':>24s}")
    print("-" * 88)

    for start, end in ranges:
        nums = np.arange(start, end, dtype=np.int64)

        if args.ood_cap > 0 and len(nums) > args.ood_cap:
            rng = np.random.default_rng(args.random_state)
            chosen = rng.choice(len(nums), size=args.ood_cap, replace=False)
            chosen.sort()
            nums = nums[chosen]

        y = nums % 2
        X = extract_mean_abs_features(
            nums,
            wavelet=args.wavelet,
            level=args.max_level,
            signal_length=args.signal_length,
            dwt_mode=args.dwt_mode,
            batch_size=args.batch_size,
        )
        scores = aggregate_scores(
            component_oddness_scores(X, models, p_odd),
            range(X.shape[1]),
        )
        metrics = evaluate_scores(y, scores)

        label = f"{start}-{end-1}"
        ci = metrics["accuracy_ci95_wilson"]
        print(
            f"{label:22s} {metrics['n_samples']:10d} "
            f"{100*metrics['accuracy']:9.2f}% {100*metrics['balanced_accuracy']:9.2f}% "
            f"[{100*ci[0]:.2f}%, {100*ci[1]:.2f}%]"
        )

        row = {
            "range_start": start,
            "range_end_exclusive": end,
            "n_evaluated": metrics["n_samples"],
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "ci95_low": ci[0],
            "ci95_high": ci[1],
            "tn": metrics["tn"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tp": metrics["tp"],
        }
        rows.append(row)
        details[label] = metrics

    print("-" * 88)

    save_csv(
        out_dir / "ood_generalization.csv",
        rows,
        [
            "range_start", "range_end_exclusive", "n_evaluated", "accuracy",
            "balanced_accuracy", "ci95_low", "ci95_high", "tn", "fp", "fn", "tp"
        ],
    )

    payload = common_meta(args)
    payload.update({
        "analysis": "OOD magnitude generalization",
        "fit_source_range": [base_start, base_end],
        "fit_n_samples": int(len(final_fit_idx)),
        "primary_test_n_not_used_for_ood_fit": int(len(primary_test_idx)),
        "fit_metrics": train_metrics,
        "ood_cap": int(args.ood_cap),
        "ranges": details,
        "note": (
            "The frozen OOD model is fit/calibrated only on the original V3 "
            "train+validation samples from 0..10000 (8000 samples). The original "
            "primary held-out test is excluded from OOD fitting. No OOD labels are "
            "used for fitting or calibration."
        ),
    })
    with open(out_dir / "ood_generalization.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    labels = [f"{r['range_start']}-{r['range_end_exclusive']-1}" for r in rows]
    values = [100*r["accuracy"] for r in rows]
    plt.figure(figsize=(10, 5))
    pos = np.arange(len(rows))
    plt.bar(pos, values)
    plt.axhline(50.0, linestyle="--", label="50% chance reference")
    plt.xticks(pos, labels, rotation=25, ha="right")
    plt.ylabel("Accuracy (%)")
    plt.title("OOD magnitude generalization")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "ood_generalization.png", dpi=300)
    plt.close()

    print(f"Saved: {out_dir.resolve()}")


# -----------------------------------------------------------------------------
# 2) Subband ablation on the original V3 validation split
# -----------------------------------------------------------------------------
def run_subbands(args: argparse.Namespace, root: Path) -> None:
    out_dir = root / "subband_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    numbers = np.arange(0, 10001, dtype=np.int64)
    labels = numbers % 2
    X = extract_mean_abs_features(
        numbers,
        wavelet=args.wavelet,
        level=args.max_level,
        signal_length=args.signal_length,
        dwt_mode=args.dwt_mode,
        batch_size=args.batch_size,
    )
    train_idx, val_idx, test_idx = make_v3_split(labels, args.random_state)

    models, p_odd = fit_band_calibrator(X[train_idx], labels[train_idx], args.random_state)
    train_components = component_oddness_scores(X[train_idx], models, p_odd)
    val_components = component_oddness_scores(X[val_idx], models, p_odd)

    names = subband_names(args.max_level)
    name_to_idx = {name: i for i, name in enumerate(names)}

    # Explanatory ablations; the primary model remains all four subbands.
    subset_names = [
        ["A3"], ["D3"], ["D2"], ["D1"],
        ["A3", "D3"], ["D3", "D2"], ["D2", "D1"],
        ["D3", "D2", "D1"], ["A3", "D3", "D2", "D1"],
    ]
    # Adapt automatically if level is not 3.
    if args.max_level != 3:
        subset_names = [[n] for n in names] + [names]

    rows: List[dict] = []
    details: Dict[str, dict] = {}

    print("\n=== V4 SUBBAND ABLATION ===")
    print("Uses V3's original 60/20/20 split; evaluates validation only.")
    print(f"Subbands: {', '.join(names)}\n")
    print("-" * 82)
    print(f"{'Subbands':24s} {'Train':>10s} {'Validation':>12s} {'95% CI':>24s}")
    print("-" * 82)

    for subset in subset_names:
        indices = [name_to_idx[n] for n in subset]
        train_scores = aggregate_scores(train_components, indices)
        val_scores = aggregate_scores(val_components, indices)
        train_m = evaluate_scores(labels[train_idx], train_scores)
        val_m = evaluate_scores(labels[val_idx], val_scores)
        label = "+".join(subset)
        ci = val_m["accuracy_ci95_wilson"]

        print(
            f"{label:24s} {100*train_m['accuracy']:9.2f}% "
            f"{100*val_m['accuracy']:11.2f}% "
            f"[{100*ci[0]:.2f}%, {100*ci[1]:.2f}%]"
        )
        rows.append({
            "subbands": label,
            "n_subbands": len(subset),
            "train_accuracy": train_m["accuracy"],
            "validation_accuracy": val_m["accuracy"],
            "validation_balanced_accuracy": val_m["balanced_accuracy"],
            "ci95_low": ci[0],
            "ci95_high": ci[1],
        })
        details[label] = {"train": train_m, "validation": val_m}

    print("-" * 82)

    save_csv(
        out_dir / "subband_ablation.csv",
        rows,
        [
            "subbands", "n_subbands", "train_accuracy", "validation_accuracy",
            "validation_balanced_accuracy", "ci95_low", "ci95_high"
        ],
    )
    payload = common_meta(args)
    payload.update({
        "analysis": "subband ablation",
        "dataset": {"start": 0, "end_exclusive": 10001},
        "split": {
            "n_train": int(len(train_idx)),
            "n_validation": int(len(val_idx)),
            "n_primary_test_not_used_here": int(len(test_idx)),
            "random_state": int(args.random_state),
        },
        "results": details,
        "note": "This is an explanatory validation ablation; it does not redefine the frozen primary model.",
    })
    with open(out_dir / "subband_ablation.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plt.figure(figsize=(11, 5))
    pos = np.arange(len(rows))
    vals = [100*r["validation_accuracy"] for r in rows]
    plt.bar(pos, vals)
    plt.axhline(50.0, linestyle="--", label="50% chance reference")
    plt.xticks(pos, [r["subbands"] for r in rows], rotation=30, ha="right")
    plt.ylabel("Validation accuracy (%)")
    plt.title("Subband ablation: mean absolute wavelet coefficient")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "subband_ablation.png", dpi=300)
    plt.close()

    print(f"Saved: {out_dir.resolve()}")


# -----------------------------------------------------------------------------
# 3) Repeated-seed robustness
# -----------------------------------------------------------------------------
def run_seeds(args: argparse.Namespace, root: Path) -> None:
    out_dir = root / "repeated_seeds"
    out_dir.mkdir(parents=True, exist_ok=True)

    numbers = np.arange(0, 10001, dtype=np.int64)
    labels = numbers % 2
    X = extract_mean_abs_features(
        numbers,
        wavelet=args.wavelet,
        level=args.max_level,
        signal_length=args.signal_length,
        dwt_mode=args.dwt_mode,
        batch_size=args.batch_size,
    )

    seeds = list(range(args.n_seeds))
    indices = np.arange(len(numbers))
    rows: List[dict] = []

    print("\n=== V4 REPEATED-SEED ROBUSTNESS ===")
    print(
        "Each seed creates a fresh stratified 80/20 split. Config is fixed; "
        "there is no hyperparameter selection.\n"
    )
    print("-" * 66)
    print(f"{'Seed':>6s} {'Train N':>10s} {'Test N':>10s} {'Accuracy':>12s} {'Balanced':>12s}")
    print("-" * 66)

    for seed in seeds:
        train_idx, test_idx = train_test_split(
            indices,
            test_size=0.20,
            random_state=seed,
            stratify=labels,
        )
        models, p_odd = fit_band_calibrator(X[train_idx], labels[train_idx], seed)
        scores = aggregate_scores(
            component_oddness_scores(X[test_idx], models, p_odd),
            range(X.shape[1]),
        )
        m = evaluate_scores(labels[test_idx], scores)
        rows.append({
            "seed": seed,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "accuracy": m["accuracy"],
            "balanced_accuracy": m["balanced_accuracy"],
        })
        print(
            f"{seed:6d} {len(train_idx):10d} {len(test_idx):10d} "
            f"{100*m['accuracy']:11.2f}% {100*m['balanced_accuracy']:11.2f}%"
        )

    accuracies = np.asarray([r["accuracy"] for r in rows], dtype=float)
    balanced = np.asarray([r["balanced_accuracy"] for r in rows], dtype=float)
    summary = {
        "n_seeds": len(seeds),
        "mean_accuracy": float(np.mean(accuracies)),
        "std_accuracy": float(np.std(accuracies, ddof=1)) if len(seeds) > 1 else 0.0,
        "min_accuracy": float(np.min(accuracies)),
        "max_accuracy": float(np.max(accuracies)),
        "mean_balanced_accuracy": float(np.mean(balanced)),
    }

    print("-" * 66)
    print(
        f"Mean accuracy: {100*summary['mean_accuracy']:.2f}% ± "
        f"{100*summary['std_accuracy']:.2f}% SD "
        f"(min={100*summary['min_accuracy']:.2f}%, max={100*summary['max_accuracy']:.2f}%)"
    )

    save_csv(
        out_dir / "repeated_seeds.csv",
        rows,
        ["seed", "n_train", "n_test", "accuracy", "balanced_accuracy"],
    )
    payload = common_meta(args)
    payload.update({
        "analysis": "repeated-seed robustness",
        "dataset": {"start": 0, "end_exclusive": 10001},
        "split_per_seed": "stratified 80/20 train/test",
        "summary": summary,
        "runs": rows,
        "note": (
            "The same frozen configuration is evaluated across repeated random splits. "
            "Mean ± SD is descriptive; test sets overlap across seeds."
        ),
    })
    with open(out_dir / "repeated_seeds.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plt.figure(figsize=(10, 5))
    plt.scatter(seeds, 100*accuracies)
    plt.axhline(100*summary["mean_accuracy"], linestyle="--", label="Mean accuracy")
    plt.xlabel("Random seed")
    plt.ylabel("Test accuracy (%)")
    plt.title("Repeated-seed robustness")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "repeated_seeds.png", dpi=300)
    plt.close()

    print(f"Saved: {out_dir.resolve()}")


# -----------------------------------------------------------------------------
# 4) Learning curve on a larger in-distribution range
# -----------------------------------------------------------------------------
def run_learning(args: argparse.Namespace, root: Path) -> None:
    out_dir = root / "learning_curve"
    out_dir.mkdir(parents=True, exist_ok=True)

    start, end = 0, args.learning_end
    ensure_range_fits_signal(start, end, args.signal_length)
    numbers = np.arange(start, end, dtype=np.int64)
    labels = numbers % 2

    print("\n=== V4 LEARNING CURVE ===")
    print(f"Larger dataset: 0..{end-1} ({len(numbers)} integers)")
    print("A fixed stratified 20% holdout is used; train subsets come from the remaining 80%.")
    print("This is a scalability analysis, not a replacement for the V3 primary result.\n")

    X = extract_mean_abs_features(
        numbers,
        wavelet=args.wavelet,
        level=args.max_level,
        signal_length=args.signal_length,
        dwt_mode=args.dwt_mode,
        batch_size=args.batch_size,
    )

    all_idx = np.arange(len(numbers))
    pool_idx, holdout_idx = train_test_split(
        all_idx,
        test_size=0.20,
        random_state=args.random_state,
        stratify=labels,
    )

    requested_sizes = parse_int_list(args.learning_sizes)
    sizes = sorted(set(s for s in requested_sizes if 2 <= s <= len(pool_idx)))
    if not sizes:
        raise ValueError(
            f"No learning size fits the training pool of {len(pool_idx)} samples."
        )

    individual_rows: List[dict] = []
    summary_rows: List[dict] = []

    print("-" * 78)
    print(f"{'Train size':>12s} {'Repeats':>9s} {'Mean acc':>12s} {'SD':>10s} {'Min':>10s} {'Max':>10s}")
    print("-" * 78)

    y_pool = labels[pool_idx]
    for size in sizes:
        accs: List[float] = []
        bals: List[float] = []
        repeats = 1 if size == len(pool_idx) else args.learning_repeats

        for rep in range(repeats):
            if size == len(pool_idx):
                train_idx = pool_idx
            else:
                train_idx, _ = train_test_split(
                    pool_idx,
                    train_size=size,
                    random_state=args.random_state + rep,
                    stratify=y_pool,
                )

            models, p_odd = fit_band_calibrator(
                X[train_idx], labels[train_idx], args.random_state + rep
            )
            scores = aggregate_scores(
                component_oddness_scores(X[holdout_idx], models, p_odd),
                range(X.shape[1]),
            )
            m = evaluate_scores(labels[holdout_idx], scores)
            accs.append(m["accuracy"])
            bals.append(m["balanced_accuracy"])
            individual_rows.append({
                "train_size": size,
                "repeat": rep,
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "holdout_size": len(holdout_idx),
            })

        arr = np.asarray(accs, dtype=float)
        summary = {
            "train_size": size,
            "repeats": repeats,
            "mean_accuracy": float(np.mean(arr)),
            "std_accuracy": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "min_accuracy": float(np.min(arr)),
            "max_accuracy": float(np.max(arr)),
            "mean_balanced_accuracy": float(np.mean(bals)),
            "holdout_size": len(holdout_idx),
        }
        summary_rows.append(summary)
        print(
            f"{size:12d} {repeats:9d} {100*summary['mean_accuracy']:11.2f}% "
            f"{100*summary['std_accuracy']:9.2f}% {100*summary['min_accuracy']:9.2f}% "
            f"{100*summary['max_accuracy']:9.2f}%"
        )

    print("-" * 78)

    save_csv(
        out_dir / "learning_curve_runs.csv",
        individual_rows,
        ["train_size", "repeat", "accuracy", "balanced_accuracy", "holdout_size"],
    )
    save_csv(
        out_dir / "learning_curve_summary.csv",
        summary_rows,
        [
            "train_size", "repeats", "mean_accuracy", "std_accuracy",
            "min_accuracy", "max_accuracy", "mean_balanced_accuracy", "holdout_size"
        ],
    )

    payload = common_meta(args)
    payload.update({
        "analysis": "learning curve",
        "dataset": {"start": start, "end_exclusive": end, "n_total": len(numbers)},
        "fixed_holdout_size": int(len(holdout_idx)),
        "training_pool_size": int(len(pool_idx)),
        "random_state": int(args.random_state),
        "learning_repeats": int(args.learning_repeats),
        "summary": summary_rows,
        "note": (
            "The holdout is fixed across train sizes. Training subsets are stratified samples "
            "from the remaining 80% of the larger 0..learning_end-1 range."
        ),
    })
    with open(out_dir / "learning_curve.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    x = np.asarray([r["train_size"] for r in summary_rows], dtype=float)
    y = 100*np.asarray([r["mean_accuracy"] for r in summary_rows], dtype=float)
    yerr = 100*np.asarray([r["std_accuracy"] for r in summary_rows], dtype=float)
    plt.figure(figsize=(9, 5))
    plt.errorbar(x, y, yerr=yerr, marker="o", capsize=4)
    plt.axhline(50.0, linestyle="--", label="50% chance reference")
    plt.xscale("log")
    plt.xlabel("Training samples (log scale)")
    plt.ylabel("Fixed-holdout accuracy (%)")
    plt.title("Learning curve on larger integer range")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "learning_curve.png", dpi=300)
    plt.close()

    print(f"Saved: {out_dir.resolve()}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "V4 robustness/scalability analyses for the frozen wavelet parity model: "
            "OOD magnitude generalization, subband ablation, repeated seeds, and learning curve."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("ood", "subbands", "seeds", "learning", "all"),
        required=True,
    )

    # Frozen config; exposed only for reproducibility/sensitivity work.
    parser.add_argument("--wavelet", type=str, default=DEFAULT_WAVELET)
    parser.add_argument("--max_level", type=int, default=DEFAULT_LEVEL)
    parser.add_argument("--signal_length", type=int, default=DEFAULT_SIGNAL_LENGTH)
    parser.add_argument("--dwt_mode", type=str, default=DEFAULT_DWT_MODE)
    parser.add_argument("--random_state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--batch_size", type=int, default=20000)
    parser.add_argument("--results_dir", type=str, default="results_v4")

    # OOD
    parser.add_argument(
        "--ood_ranges",
        type=str,
        default="10001:20001,20001:50001,50001:100001,100001:1000001",
        help="Comma-separated half-open integer ranges, e.g. 10001:20001,20001:50001",
    )
    parser.add_argument(
        "--ood_cap",
        type=int,
        default=0,
        help="0 = exhaustive range; positive value = deterministic random cap per OOD range.",
    )

    # Repeated seeds
    parser.add_argument("--n_seeds", type=int, default=20)

    # Learning curve
    parser.add_argument(
        "--learning_end",
        type=int,
        default=100001,
        help="Use integers 0..learning_end-1 for the larger learning-curve dataset.",
    )
    parser.add_argument(
        "--learning_sizes",
        type=str,
        default="500,1000,2500,5000,10000,25000,50000,80000",
    )
    parser.add_argument("--learning_repeats", type=int, default=5)

    args = parser.parse_args()

    validate_wavelet_config(args.wavelet, args.max_level, args.signal_length)
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1.")
    if args.n_seeds < 1:
        raise ValueError("--n_seeds must be >= 1.")
    if args.learning_repeats < 1:
        raise ValueError("--learning_repeats must be >= 1.")

    root = Path(args.results_dir)
    root.mkdir(parents=True, exist_ok=True)

    # Write the exact V4 invocation/config before running anything expensive.
    manifest = common_meta(args)
    manifest.update({
        "mode": args.mode,
        "methodological_status": (
            "Secondary robustness/scalability analysis. The V3 primary frozen result "
            "remains unchanged."
        ),
    })
    with open(root / "v4_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if args.mode in ("ood", "all"):
        run_ood(args, root)
    if args.mode in ("subbands", "all"):
        run_subbands(args, root)
    if args.mode in ("seeds", "all"):
        run_seeds(args, root)
    if args.mode in ("learning", "all"):
        run_learning(args, root)

    print("\nV4 complete.")
    print(f"Root results directory: {root.resolve()}")


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", str(Path.home() / ".matplotlib"))
    main()
