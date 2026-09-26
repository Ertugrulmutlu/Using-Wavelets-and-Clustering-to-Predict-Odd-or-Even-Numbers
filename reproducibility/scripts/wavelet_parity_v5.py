#!/usr/bin/env python3
"""
Wavelet parity V5: final mechanism-focused analysis suite.

This script DOES NOT replace the frozen primary V3 result:
    db2, level=3, 32-bit left-zero-padded binary representation,
    mean absolute wavelet coefficient feature,
    held-out test accuracy = 84.26%.

V5 is deliberately limited to secondary mechanism/robustness analyses that
explain why the frozen pipeline works and where it fails:

  1) LSB position sweep
  2) Spatial reordering controls (original / reversed / fixed permutation)
  3) Bit-length-controlled in-distribution experiments
  4) DWT boundary-mode sensitivity
  5) Coarse-representation baselines (db2 A3 vs simpler low-pass summaries)
  6) KMeans cluster-count sensitivity

Methodological rules:
- The primary frozen model/result is not re-selected or replaced by V5.
- V5 uses validation-style or fresh secondary splits, not the frozen primary
  2001-sample test set, unless explicitly stated otherwise (it is not by default).
- KMeans fitting uses training features only.
- Cluster -> oddness calibration uses training labels only.
- Evaluation labels are used only for metrics.
- The exact parity rule is never used as a predictive feature.
"""

import argparse
import csv
import json
import os
import platform
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pywt
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


# -----------------------------------------------------------------------------
# Frozen primary configuration
# -----------------------------------------------------------------------------
DEFAULT_WAVELET = "db2"
DEFAULT_LEVEL = 3
DEFAULT_SIGNAL_LENGTH = 32
DEFAULT_DWT_MODE = "symmetric"
DEFAULT_RANDOM_STATE = 42
DEFAULT_BATCH_SIZE = 20000


def runtime_versions() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pywavelets": pywt.__version__,
        "scikit_learn": sklearn.__version__,
    }


def validate_wavelet_config(wavelet: str, level: int, signal_length: int) -> None:
    if signal_length < 1 or signal_length > 64:
        raise ValueError("signal_length must be between 1 and 64.")
    w = pywt.Wavelet(wavelet)
    max_supported = pywt.dwt_max_level(signal_length, w.dec_len)
    if level > max_supported:
        raise ValueError(
            f"signal_length={signal_length} supports at most DWT level "
            f"{max_supported} for wavelet='{wavelet}', requested level={level}."
        )


def ensure_range_fits_signal(start: int, end: int, signal_length: int) -> None:
    if start < 0 or end <= start:
        raise ValueError(f"Invalid range [{start}, {end}).")
    max_num = end - 1
    if max_num.bit_length() > signal_length:
        raise ValueError(
            f"{max_num} requires {max_num.bit_length()} bits, but "
            f"signal_length={signal_length}."
        )


def save_csv(path: Path, rows: List[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def common_meta(args: argparse.Namespace) -> dict:
    return {
        "script": "wavelet_parity_v5.py",
        "runtime_versions": runtime_versions(),
        "frozen_primary_reference": {
            "wavelet": DEFAULT_WAVELET,
            "level": DEFAULT_LEVEL,
            "signal_length": DEFAULT_SIGNAL_LENGTH,
            "padding": "left",
            "feature": "mean_abs",
            "primary_test_accuracy": 0.8426,
            "status": "not replaced by V5",
        },
        "active_config": {
            "wavelet": args.wavelet,
            "level": args.max_level,
            "signal_length": args.signal_length,
            "dwt_mode": args.dwt_mode,
            "random_state": args.random_state,
            "batch_size": args.batch_size,
        },
    }


# -----------------------------------------------------------------------------
# Binary representation and spatial transforms
# -----------------------------------------------------------------------------
def numbers_to_bits(numbers: np.ndarray, signal_length: int, mask_lsb: bool = False) -> np.ndarray:
    """Fixed-width MSB->LSB binary rows; e.g. 5 -> 00000101 for length 8."""
    numbers = np.asarray(numbers)
    if numbers.ndim != 1:
        raise ValueError("numbers must be 1-D.")
    if np.any(numbers < 0):
        raise ValueError("Only non-negative integers are supported.")
    if signal_length > 64:
        raise ValueError("signal_length > 64 is not supported by uint64 extraction.")

    nums = numbers.astype(np.uint64, copy=False)
    if mask_lsb:
        nums = nums & np.uint64(~np.uint64(1))
    shifts = np.arange(signal_length - 1, -1, -1, dtype=np.uint64)
    return ((nums[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.float64)


def permutation_for_lsb_position(signal_length: int, position_from_lsb: int) -> np.ndarray:
    """
    Return a column permutation that swaps the original LSB with a target bit position.

    position_from_lsb=0 -> original ordering.
    position_from_lsb=signal_length-1 -> parity bit moved to the MSB-side column.

    The operation is a pure permutation: no information is added or removed.
    """
    if not (0 <= position_from_lsb < signal_length):
        raise ValueError("position_from_lsb out of range.")
    perm = np.arange(signal_length)
    lsb_col = signal_length - 1
    target_col = signal_length - 1 - position_from_lsb
    perm[lsb_col], perm[target_col] = perm[target_col], perm[lsb_col]
    return perm


def fixed_random_permutation(signal_length: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.permutation(signal_length)


def transform_bits(bits: np.ndarray, transform: str, random_seed: int = 42,
                   lsb_position: int = 0) -> np.ndarray:
    if transform == "original":
        return bits
    if transform == "reversed":
        return bits[:, ::-1]
    if transform == "random_permutation":
        perm = fixed_random_permutation(bits.shape[1], random_seed)
        return bits[:, perm]
    if transform == "lsb_position":
        perm = permutation_for_lsb_position(bits.shape[1], lsb_position)
        return bits[:, perm]
    raise ValueError(f"Unknown transform: {transform}")


# -----------------------------------------------------------------------------
# Feature extraction
# -----------------------------------------------------------------------------
def wavelet_mean_abs_from_bits(
    bits: np.ndarray,
    wavelet: str,
    level: int,
    dwt_mode: str,
) -> np.ndarray:
    """Return mean(abs(coefficients)) per wavedec subband: A_L,D_L,...,D_1."""
    coeffs = pywt.wavedec(bits, wavelet=wavelet, mode=dwt_mode, level=level, axis=1)
    return np.column_stack([np.mean(np.abs(c), axis=1) for c in coeffs])


def extract_wavelet_features(
    numbers: np.ndarray,
    wavelet: str,
    level: int,
    signal_length: int,
    dwt_mode: str,
    batch_size: int,
    transform: str = "original",
    random_seed: int = 42,
    lsb_position: int = 0,
) -> np.ndarray:
    numbers = np.asarray(numbers, dtype=np.int64)
    out = np.empty((len(numbers), level + 1), dtype=np.float64)
    for start in range(0, len(numbers), batch_size):
        stop = min(start + batch_size, len(numbers))
        bits = numbers_to_bits(numbers[start:stop], signal_length)
        bits = transform_bits(
            bits,
            transform=transform,
            random_seed=random_seed,
            lsb_position=lsb_position,
        )
        out[start:stop] = wavelet_mean_abs_from_bits(bits, wavelet, level, dwt_mode)
    return out


def extract_a3_only(
    numbers: np.ndarray,
    wavelet: str,
    level: int,
    signal_length: int,
    dwt_mode: str,
    batch_size: int,
) -> np.ndarray:
    X = extract_wavelet_features(
        numbers, wavelet, level, signal_length, dwt_mode, batch_size
    )
    return X[:, [0]]


def average_pool(signal: np.ndarray, levels: int) -> np.ndarray:
    """Repeated non-overlapping [0.5, 0.5] average pooling, preserving no labels."""
    x = signal
    for _ in range(levels):
        if x.shape[1] % 2 != 0:
            x = np.pad(x, ((0, 0), (0, 1)), mode="constant")
        x = 0.5 * (x[:, 0::2] + x[:, 1::2])
    return x


def triangular_lowpass_downsample(signal: np.ndarray, levels: int) -> np.ndarray:
    """
    Generic non-wavelet low-pass: symmetric pad + [0.25,0.5,0.25] filter,
    then downsample by 2, repeated `levels` times.
    """
    x = signal
    for _ in range(levels):
        padded = np.pad(x, ((0, 0), (1, 1)), mode="symmetric")
        filt = (
            0.25 * padded[:, 0:-2]
            + 0.50 * padded[:, 1:-1]
            + 0.25 * padded[:, 2:]
        )
        x = filt[:, ::2]
    return x


def extract_coarse_baselines(numbers: np.ndarray, signal_length: int, level: int) -> Dict[str, np.ndarray]:
    bits = numbers_to_bits(numbers, signal_length)
    raw_mean_abs = np.mean(np.abs(bits), axis=1, keepdims=True)
    pooled = average_pool(bits, level)
    pooled_mean_abs = np.mean(np.abs(pooled), axis=1, keepdims=True)
    triangular = triangular_lowpass_downsample(bits, level)
    triangular_mean_abs = np.mean(np.abs(triangular), axis=1, keepdims=True)
    return {
        "raw_mean_abs": raw_mean_abs,
        "avg_pool_L3_mean_abs": pooled_mean_abs,
        "triangular_lowpass_L3_mean_abs": triangular_mean_abs,
    }


# -----------------------------------------------------------------------------
# Leakage-safe clustering and metrics
# -----------------------------------------------------------------------------
def fit_calibrator(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
    n_clusters: int = 2,
) -> Tuple[List[KMeans], np.ndarray]:
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=int)
    n_features = X_train.shape[1]

    models: List[KMeans] = []
    p_odd = np.empty((n_features, n_clusters), dtype=np.float64)
    global_p = float(np.mean(y_train))

    for j in range(n_features):
        x = X_train[:, j].reshape(-1, 1)
        n_unique = np.unique(x).size
        if n_unique < n_clusters:
            raise ValueError(
                f"Feature {j} has only {n_unique} unique values, fewer than "
                f"n_clusters={n_clusters}."
            )
        km = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
        cluster_ids = km.fit_predict(x)
        models.append(km)
        for c in range(n_clusters):
            members = cluster_ids == c
            p_odd[j, c] = float(np.mean(y_train[members])) if np.any(members) else global_p
    return models, p_odd


def predict_component_scores(X: np.ndarray, models: Sequence[KMeans], p_odd: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    scores = np.empty_like(X, dtype=np.float64)
    for j, model in enumerate(models):
        ids = model.predict(X[:, j].reshape(-1, 1))
        scores[:, j] = p_odd[j, ids]
    return scores


def aggregate_scores(component_scores: np.ndarray) -> np.ndarray:
    return np.mean(component_scores, axis=1)


def wilson_interval(correct: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = correct / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1 - p) / n) + (z * z) / (4 * n * n)) / denom
    return float(center - half), float(center + half)


def evaluate(y_true: np.ndarray, scores: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    pred = (np.asarray(scores) > 0.5).astype(int)
    acc = float(accuracy_score(y_true, pred))
    bal = float(balanced_accuracy_score(y_true, pred))
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    ci = wilson_interval(int(np.sum(pred == y_true)), len(y_true))
    return {
        "n_samples": int(len(y_true)),
        "accuracy": acc,
        "balanced_accuracy": bal,
        "ci95_low": ci[0],
        "ci95_high": ci[1],
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def fit_and_eval(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    random_state: int,
    n_clusters: int = 2,
) -> Tuple[dict, dict]:
    models, p_odd = fit_calibrator(X_train, y_train, random_state, n_clusters=n_clusters)
    train_scores = aggregate_scores(predict_component_scores(X_train, models, p_odd))
    eval_scores = aggregate_scores(predict_component_scores(X_eval, models, p_odd))
    return evaluate(y_train, train_scores), evaluate(y_eval, eval_scores)


def make_v3_split(labels: np.ndarray, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce the original V3 60/20/20 stratified split."""
    idx = np.arange(len(labels))
    train_val, test = train_test_split(
        idx, test_size=0.20, random_state=random_state, stratify=labels
    )
    train, val = train_test_split(
        train_val, test_size=0.25, random_state=random_state, stratify=labels[train_val]
    )
    return train, val, test


def fmt_ci(m: dict) -> str:
    return f"[{100*m['ci95_low']:.2f}%, {100*m['ci95_high']:.2f}%]"


# -----------------------------------------------------------------------------
# 1) LSB position sweep
# -----------------------------------------------------------------------------
def run_position(args: argparse.Namespace, root: Path) -> None:
    out = root / "lsb_position_sweep"
    out.mkdir(parents=True, exist_ok=True)

    numbers = np.arange(0, 10001, dtype=np.int64)
    labels = numbers % 2
    train_idx, val_idx, primary_test_idx = make_v3_split(labels, args.random_state)

    rows = []
    print("\n=== V5 LSB POSITION SWEEP ===")
    print("Pure bit permutation: the original parity bit is swapped across all 32 positions.")
    print("Uses the original V3 train/validation split; primary test remains untouched.\n")
    print("-" * 76)
    print(f"{'Position from LSB':>17s} {'Train':>11s} {'Validation':>12s} {'95% CI':>24s}")
    print("-" * 76)

    for pos in range(args.signal_length):
        X = extract_wavelet_features(
            numbers,
            args.wavelet,
            args.max_level,
            args.signal_length,
            args.dwt_mode,
            args.batch_size,
            transform="lsb_position",
            lsb_position=pos,
        )
        tr, va = fit_and_eval(
            X[train_idx], labels[train_idx], X[val_idx], labels[val_idx], args.random_state
        )
        rows.append({
            "position_from_lsb": pos,
            "target_column_from_msb": args.signal_length - 1 - pos,
            "train_accuracy": tr["accuracy"],
            "validation_accuracy": va["accuracy"],
            "balanced_accuracy": va["balanced_accuracy"],
            "ci95_low": va["ci95_low"],
            "ci95_high": va["ci95_high"],
        })
        print(f"{pos:17d} {100*tr['accuracy']:10.2f}% {100*va['accuracy']:11.2f}% {fmt_ci(va):>24s}")

    print("-" * 76)
    save_csv(out / "lsb_position_sweep.csv", rows, list(rows[0].keys()))
    payload = common_meta(args)
    payload.update({
        "analysis": "LSB position sweep",
        "split": {"n_train": len(train_idx), "n_validation": len(val_idx),
                  "n_primary_test_not_used": len(primary_test_idx)},
        "results": rows,
        "note": "Each condition preserves all 32 bits and only swaps the parity bit with another position.",
    })
    with open(out / "lsb_position_sweep.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    x = [r["position_from_lsb"] for r in rows]
    y = [100*r["validation_accuracy"] for r in rows]
    plt.figure(figsize=(10, 5))
    plt.plot(x, y, marker="o")
    plt.axhline(50, linestyle="--", label="50% chance reference")
    plt.xlabel("Parity-bit position (0 = original LSB position)")
    plt.ylabel("Validation accuracy (%)")
    plt.title("Sensitivity to parity-bit spatial position")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "lsb_position_sweep.png", dpi=300)
    plt.close()
    print(f"Saved: {out.resolve()}")


# -----------------------------------------------------------------------------
# 2) Spatial reordering controls
# -----------------------------------------------------------------------------
def run_permutation(args: argparse.Namespace, root: Path) -> None:
    out = root / "spatial_reordering"
    out.mkdir(parents=True, exist_ok=True)

    numbers = np.arange(0, 10001, dtype=np.int64)
    labels = numbers % 2
    train_idx, val_idx, primary_test_idx = make_v3_split(labels, args.random_state)
    conditions = ["original", "reversed", "random_permutation"]
    rows = []

    print("\n=== V5 SPATIAL REORDERING CONTROLS ===")
    print("All conditions contain exactly the same 32 bits; only their positions change.\n")
    print("-" * 82)
    print(f"{'Condition':26s} {'Train':>11s} {'Validation':>12s} {'95% CI':>24s}")
    print("-" * 82)

    for cond in conditions:
        X = extract_wavelet_features(
            numbers, args.wavelet, args.max_level, args.signal_length,
            args.dwt_mode, args.batch_size,
            transform=cond, random_seed=args.permutation_seed,
        )
        tr, va = fit_and_eval(
            X[train_idx], labels[train_idx], X[val_idx], labels[val_idx], args.random_state
        )
        rows.append({
            "condition": cond,
            "train_accuracy": tr["accuracy"],
            "validation_accuracy": va["accuracy"],
            "balanced_accuracy": va["balanced_accuracy"],
            "ci95_low": va["ci95_low"],
            "ci95_high": va["ci95_high"],
        })
        print(f"{cond:26s} {100*tr['accuracy']:10.2f}% {100*va['accuracy']:11.2f}% {fmt_ci(va):>24s}")

    print("-" * 82)
    save_csv(out / "spatial_reordering.csv", rows, list(rows[0].keys()))
    payload = common_meta(args)
    payload.update({
        "analysis": "spatial reordering controls",
        "permutation_seed": args.permutation_seed,
        "fixed_random_permutation": fixed_random_permutation(args.signal_length, args.permutation_seed).tolist(),
        "split": {"n_train": len(train_idx), "n_validation": len(val_idx),
                  "n_primary_test_not_used": len(primary_test_idx)},
        "results": rows,
    })
    with open(out / "spatial_reordering.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plt.figure(figsize=(8, 5))
    pos = np.arange(len(rows))
    vals = [100*r["validation_accuracy"] for r in rows]
    plt.bar(pos, vals)
    plt.axhline(50, linestyle="--", label="50% chance reference")
    plt.xticks(pos, [r["condition"] for r in rows], rotation=15)
    plt.ylabel("Validation accuracy (%)")
    plt.title("Spatial reordering controls")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "spatial_reordering.png", dpi=300)
    plt.close()
    print(f"Saved: {out.resolve()}")


# -----------------------------------------------------------------------------
# 3) Bit-length-controlled in-distribution experiments
# -----------------------------------------------------------------------------
def parse_int_list(value: str) -> List[int]:
    vals = [int(v.strip()) for v in value.split(",") if v.strip()]
    if not vals:
        raise ValueError("Expected at least one integer.")
    return vals


def balanced_cap_indices(labels: np.ndarray, cap: int, seed: int) -> np.ndarray:
    if cap <= 0 or len(labels) <= cap:
        return np.arange(len(labels))
    if cap < 2:
        raise ValueError("cap must be 0 or >=2.")
    idx = np.arange(len(labels))
    chosen, _ = train_test_split(
        idx, train_size=cap, random_state=seed, stratify=labels
    )
    return np.sort(chosen)


def run_bitlength(args: argparse.Namespace, root: Path) -> None:
    out = root / "bitlength_control"
    out.mkdir(parents=True, exist_ok=True)
    bit_lengths = sorted(set(parse_int_list(args.bit_lengths)))
    rows = []

    print("\n=== V5 BIT-LENGTH-CONTROLLED EXPERIMENT ===")
    print("Each bit length is trained and tested within its own magnitude band.")
    print("This separates within-band learnability from cross-magnitude OOD shift.\n")
    print("-" * 94)
    print(f"{'Bits':>6s} {'Range':>25s} {'Used N':>10s} {'Train':>10s} {'Test':>10s} {'95% CI':>24s}")
    print("-" * 94)

    for b in bit_lengths:
        if b < 2 or b > args.signal_length:
            raise ValueError(f"bit length {b} must be between 2 and signal_length={args.signal_length}.")
        start = 1 << (b - 1)
        end = 1 << b
        ensure_range_fits_signal(start, end, args.signal_length)
        numbers = np.arange(start, end, dtype=np.int64)
        labels = numbers % 2

        cap_idx = balanced_cap_indices(labels, args.bitlength_cap, args.random_state + b)
        numbers = numbers[cap_idx]
        labels = labels[cap_idx]

        X = extract_wavelet_features(
            numbers, args.wavelet, args.max_level, args.signal_length,
            args.dwt_mode, args.batch_size
        )
        idx = np.arange(len(numbers))
        train_idx, test_idx = train_test_split(
            idx, test_size=0.20, random_state=args.random_state + b, stratify=labels
        )
        tr, te = fit_and_eval(
            X[train_idx], labels[train_idx], X[test_idx], labels[test_idx],
            args.random_state + b
        )
        rows.append({
            "bit_length": b,
            "range_start": start,
            "range_end_exclusive": end,
            "n_used": len(numbers),
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "train_accuracy": tr["accuracy"],
            "test_accuracy": te["accuracy"],
            "balanced_accuracy": te["balanced_accuracy"],
            "ci95_low": te["ci95_low"],
            "ci95_high": te["ci95_high"],
        })
        label = f"{start}-{end-1}"
        print(f"{b:6d} {label:>25s} {len(numbers):10d} {100*tr['accuracy']:9.2f}% {100*te['accuracy']:9.2f}% {fmt_ci(te):>24s}")

    print("-" * 94)
    save_csv(out / "bitlength_control.csv", rows, list(rows[0].keys()))
    payload = common_meta(args)
    payload.update({
        "analysis": "bit-length-controlled within-band generalization",
        "bitlength_cap": args.bitlength_cap,
        "results": rows,
        "note": "Each bit-length band receives its own fresh stratified 80/20 split and calibration; this is secondary analysis, not a replacement primary test.",
    })
    with open(out / "bitlength_control.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plt.figure(figsize=(9, 5))
    plt.plot([r["bit_length"] for r in rows], [100*r["test_accuracy"] for r in rows], marker="o")
    plt.axhline(50, linestyle="--", label="50% chance reference")
    plt.xlabel("Integer bit length")
    plt.ylabel("Within-band test accuracy (%)")
    plt.title("Bit-length-controlled performance")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "bitlength_control.png", dpi=300)
    plt.close()
    print(f"Saved: {out.resolve()}")


# -----------------------------------------------------------------------------
# 4) Boundary-mode sensitivity
# -----------------------------------------------------------------------------
def run_boundary(args: argparse.Namespace, root: Path) -> None:
    out = root / "boundary_modes"
    out.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.boundary_modes.split(",") if m.strip()]
    valid_modes = set(pywt.Modes.modes)
    bad = [m for m in modes if m not in valid_modes]
    if bad:
        raise ValueError(f"Unsupported PyWavelets modes: {bad}. Valid: {sorted(valid_modes)}")

    numbers = np.arange(0, 10001, dtype=np.int64)
    labels = numbers % 2
    train_idx, val_idx, primary_test_idx = make_v3_split(labels, args.random_state)
    rows = []

    print("\n=== V5 BOUNDARY-MODE SENSITIVITY ===")
    print("Frozen representation/config; only PyWavelets boundary extension mode changes.\n")
    print("-" * 82)
    print(f"{'Mode':24s} {'Train':>11s} {'Validation':>12s} {'95% CI':>24s}")
    print("-" * 82)

    for mode in modes:
        X = extract_wavelet_features(
            numbers, args.wavelet, args.max_level, args.signal_length,
            mode, args.batch_size
        )
        tr, va = fit_and_eval(
            X[train_idx], labels[train_idx], X[val_idx], labels[val_idx], args.random_state
        )
        rows.append({
            "dwt_mode": mode,
            "train_accuracy": tr["accuracy"],
            "validation_accuracy": va["accuracy"],
            "balanced_accuracy": va["balanced_accuracy"],
            "ci95_low": va["ci95_low"],
            "ci95_high": va["ci95_high"],
        })
        print(f"{mode:24s} {100*tr['accuracy']:10.2f}% {100*va['accuracy']:11.2f}% {fmt_ci(va):>24s}")

    print("-" * 82)
    save_csv(out / "boundary_modes.csv", rows, list(rows[0].keys()))
    payload = common_meta(args)
    payload.update({
        "analysis": "DWT boundary-mode sensitivity",
        "split": {"n_train": len(train_idx), "n_validation": len(val_idx),
                  "n_primary_test_not_used": len(primary_test_idx)},
        "results": rows,
    })
    with open(out / "boundary_modes.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plt.figure(figsize=(9, 5))
    pos = np.arange(len(rows))
    vals = [100*r["validation_accuracy"] for r in rows]
    plt.bar(pos, vals)
    plt.axhline(50, linestyle="--", label="50% chance reference")
    plt.xticks(pos, [r["dwt_mode"] for r in rows], rotation=20)
    plt.ylabel("Validation accuracy (%)")
    plt.title("Boundary-mode sensitivity")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "boundary_modes.png", dpi=300)
    plt.close()
    print(f"Saved: {out.resolve()}")


# -----------------------------------------------------------------------------
# 5) A3 vs simple coarse baselines
# -----------------------------------------------------------------------------
def run_coarse_baseline(args: argparse.Namespace, root: Path) -> None:
    out = root / "coarse_baseline"
    out.mkdir(parents=True, exist_ok=True)

    numbers = np.arange(0, 10001, dtype=np.int64)
    labels = numbers % 2
    train_idx, val_idx, primary_test_idx = make_v3_split(labels, args.random_state)

    feature_sets: Dict[str, np.ndarray] = {}
    feature_sets["db2_A3_mean_abs"] = extract_a3_only(
        numbers, args.wavelet, args.max_level, args.signal_length,
        args.dwt_mode, args.batch_size
    )
    # Haar A3 is a useful wavelet-low-pass comparison if level 3 is supported.
    validate_wavelet_config("haar", args.max_level, args.signal_length)
    feature_sets["haar_A3_mean_abs"] = extract_a3_only(
        numbers, "haar", args.max_level, args.signal_length,
        args.dwt_mode, args.batch_size
    )
    feature_sets.update(extract_coarse_baselines(numbers, args.signal_length, args.max_level))

    rows = []
    print("\n=== V5 COARSE-REPRESENTATION BASELINES ===")
    print("Tests whether db2 A3 adds value beyond simpler coarse low-pass summaries.")
    print("Each method contributes one scalar feature per integer.\n")
    print("-" * 92)
    print(f"{'Representation':36s} {'Train':>11s} {'Validation':>12s} {'95% CI':>24s}")
    print("-" * 92)

    for name, X in feature_sets.items():
        tr, va = fit_and_eval(
            X[train_idx], labels[train_idx], X[val_idx], labels[val_idx], args.random_state
        )
        rows.append({
            "representation": name,
            "train_accuracy": tr["accuracy"],
            "validation_accuracy": va["accuracy"],
            "balanced_accuracy": va["balanced_accuracy"],
            "ci95_low": va["ci95_low"],
            "ci95_high": va["ci95_high"],
        })
        print(f"{name:36s} {100*tr['accuracy']:10.2f}% {100*va['accuracy']:11.2f}% {fmt_ci(va):>24s}")

    print("-" * 92)
    save_csv(out / "coarse_baseline.csv", rows, list(rows[0].keys()))
    payload = common_meta(args)
    payload.update({
        "analysis": "coarse representation baselines",
        "split": {"n_train": len(train_idx), "n_validation": len(val_idx),
                  "n_primary_test_not_used": len(primary_test_idx)},
        "results": rows,
        "note": "All baselines are one-dimensional summaries and use the same k=2 clustering/calibration protocol.",
    })
    with open(out / "coarse_baseline.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plt.figure(figsize=(11, 5))
    pos = np.arange(len(rows))
    vals = [100*r["validation_accuracy"] for r in rows]
    plt.bar(pos, vals)
    plt.axhline(50, linestyle="--", label="50% chance reference")
    plt.xticks(pos, [r["representation"] for r in rows], rotation=25, ha="right")
    plt.ylabel("Validation accuracy (%)")
    plt.title("A3 versus simpler coarse representations")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "coarse_baseline.png", dpi=300)
    plt.close()
    print(f"Saved: {out.resolve()}")


# -----------------------------------------------------------------------------
# 6) K sensitivity
# -----------------------------------------------------------------------------
def run_k_sensitivity(args: argparse.Namespace, root: Path) -> None:
    out = root / "k_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    ks = sorted(set(parse_int_list(args.k_values)))
    if any(k < 2 for k in ks):
        raise ValueError("All k values must be >= 2.")

    numbers = np.arange(0, 10001, dtype=np.int64)
    labels = numbers % 2
    X = extract_wavelet_features(
        numbers, args.wavelet, args.max_level, args.signal_length,
        args.dwt_mode, args.batch_size
    )
    train_idx, val_idx, primary_test_idx = make_v3_split(labels, args.random_state)
    rows = []

    print("\n=== V5 K-MEANS CLUSTER-COUNT SENSITIVITY ===")
    print("Frozen features; only number of clusters per subband changes.\n")
    print("-" * 76)
    print(f"{'k':>6s} {'Train':>11s} {'Validation':>12s} {'95% CI':>24s}")
    print("-" * 76)

    for k in ks:
        try:
            tr, va = fit_and_eval(
                X[train_idx], labels[train_idx], X[val_idx], labels[val_idx],
                args.random_state, n_clusters=k
            )
        except ValueError as exc:
            rows.append({
                "k": k,
                "status": f"skipped: {exc}",
                "train_accuracy": "",
                "validation_accuracy": "",
                "balanced_accuracy": "",
                "ci95_low": "",
                "ci95_high": "",
            })
            print(f"{k:6d} {'SKIPPED':>10s} {'SKIPPED':>12s} {str(exc)[:24]:>24s}")
            continue

        rows.append({
            "k": k,
            "status": "ok",
            "train_accuracy": tr["accuracy"],
            "validation_accuracy": va["accuracy"],
            "balanced_accuracy": va["balanced_accuracy"],
            "ci95_low": va["ci95_low"],
            "ci95_high": va["ci95_high"],
        })
        print(f"{k:6d} {100*tr['accuracy']:10.2f}% {100*va['accuracy']:11.2f}% {fmt_ci(va):>24s}")

    print("-" * 76)
    save_csv(out / "k_sensitivity.csv", rows, list(rows[0].keys()))
    payload = common_meta(args)
    payload.update({
        "analysis": "KMeans cluster-count sensitivity",
        "split": {"n_train": len(train_idx), "n_validation": len(val_idx),
                  "n_primary_test_not_used": len(primary_test_idx)},
        "results": rows,
        "note": "Exploratory sensitivity analysis only; k=2 remains the frozen primary setting.",
    })
    with open(out / "k_sensitivity.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    valid_rows = [r for r in rows if r.get("status") == "ok"]
    plt.figure(figsize=(8, 5))
    plt.plot([r["k"] for r in valid_rows], [100*r["validation_accuracy"] for r in valid_rows], marker="o")
    plt.axhline(50, linestyle="--", label="50% chance reference")
    plt.xlabel("KMeans clusters per subband (k)")
    plt.ylabel("Validation accuracy (%)")
    plt.title("Cluster-count sensitivity")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "k_sensitivity.png", dpi=300)
    plt.close()
    print(f"Saved: {out.resolve()}")


# -----------------------------------------------------------------------------
# Summary builder
# -----------------------------------------------------------------------------
def build_summary(root: Path) -> None:
    """Collect available V5 CSVs into a compact JSON manifest."""
    files = {
        "lsb_position_sweep": root / "lsb_position_sweep" / "lsb_position_sweep.csv",
        "spatial_reordering": root / "spatial_reordering" / "spatial_reordering.csv",
        "bitlength_control": root / "bitlength_control" / "bitlength_control.csv",
        "boundary_modes": root / "boundary_modes" / "boundary_modes.csv",
        "coarse_baseline": root / "coarse_baseline" / "coarse_baseline.csv",
        "k_sensitivity": root / "k_sensitivity" / "k_sensitivity.csv",
    }
    present = {k: str(v.resolve()) for k, v in files.items() if v.exists()}
    with open(root / "v5_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "status": "final mechanism-focused secondary analysis suite",
            "frozen_primary_test_accuracy": 0.8426,
            "available_result_tables": present,
        }, f, indent=2)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="V5 final mechanism-focused analyses for the frozen wavelet parity model."
    )
    parser.add_argument(
        "--mode",
        choices=(
            "position", "permutation", "bitlength", "boundary",
            "coarse_baseline", "k_sensitivity", "all"
        ),
        required=True,
    )
    parser.add_argument("--wavelet", type=str, default=DEFAULT_WAVELET)
    parser.add_argument("--max_level", type=int, default=DEFAULT_LEVEL)
    parser.add_argument("--signal_length", type=int, default=DEFAULT_SIGNAL_LENGTH)
    parser.add_argument("--dwt_mode", type=str, default=DEFAULT_DWT_MODE)
    parser.add_argument("--random_state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--results_dir", type=str, default="results_v5")

    # permutation controls
    parser.add_argument("--permutation_seed", type=int, default=42)

    # bit-length control
    parser.add_argument(
        "--bit_lengths",
        type=str,
        default="10,12,14,16,18,20",
        help="Comma-separated exact integer bit lengths.",
    )
    parser.add_argument(
        "--bitlength_cap",
        type=int,
        default=50000,
        help="Maximum balanced samples per bit-length band; 0 means exhaustive.",
    )

    # boundary modes
    parser.add_argument(
        "--boundary_modes",
        type=str,
        default="symmetric,reflect,zero,constant,periodization",
    )

    # K sensitivity
    parser.add_argument("--k_values", type=str, default="2,4,8,16")

    args = parser.parse_args()
    validate_wavelet_config(args.wavelet, args.max_level, args.signal_length)
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1.")
    if args.bitlength_cap == 1 or args.bitlength_cap < 0:
        raise ValueError("--bitlength_cap must be 0 or >= 2.")

    root = Path(args.results_dir)
    root.mkdir(parents=True, exist_ok=True)

    manifest = common_meta(args)
    manifest.update({
        "mode": args.mode,
        "methodological_status": (
            "Final secondary mechanism analysis. The frozen primary V3 held-out "
            "result remains unchanged and is not re-optimized from these analyses."
        ),
    })
    with open(root / "v5_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if args.mode in ("position", "all"):
        run_position(args, root)
    if args.mode in ("permutation", "all"):
        run_permutation(args, root)
    if args.mode in ("bitlength", "all"):
        run_bitlength(args, root)
    if args.mode in ("boundary", "all"):
        run_boundary(args, root)
    if args.mode in ("coarse_baseline", "all"):
        run_coarse_baseline(args, root)
    if args.mode in ("k_sensitivity", "all"):
        run_k_sensitivity(args, root)

    build_summary(root)
    print("\nV5 complete.")
    print(f"Root results directory: {root.resolve()}")
    print("Primary frozen 84.26% held-out result remains unchanged.")


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", str(Path.home() / ".matplotlib"))
    main()
