#!/usr/bin/env python3
import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pywt
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


FEATURE_NAMES = ("energy", "mean_abs", "std")
FEATURE_TO_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}


def next_power_of_two(n: int) -> int:
    """Return the smallest power of two >= n."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def choose_signal_length(max_num: int, wavelet: str, max_level: int) -> int:
    """
    Choose one fixed signal length for the entire dataset.

    The length is:
      1) at least as large as the binary width of max_num,
      2) a power of two (design choice, not a DWT requirement), and
      3) long enough for the requested DWT level.
    """
    bit_width = max(1, int(max_num).bit_length())
    signal_length = next_power_of_two(bit_width)

    w = pywt.Wavelet(wavelet)
    while pywt.dwt_max_level(signal_length, w.dec_len) < max_level:
        signal_length *= 2

    return signal_length


def number_to_bit_signal(
    num: int,
    signal_length: int,
    padding: str = "left",
    mask_lsb: bool = False,
) -> np.ndarray:
    """
    Convert a non-negative integer to a fixed-length binary signal.

    left padding (primary):   5 -> 00000101
    right padding (ablation): 5 -> 10100000

    If mask_lsb=True, the natural binary least-significant bit is replaced by 0
    before padding. This removes the explicit parity bit.
    """
    if num < 0:
        raise ValueError("This experiment expects non-negative integers.")

    bit_str = bin(int(num))[2:]  # MSB -> LSB

    if mask_lsb:
        bit_str = bit_str[:-1] + "0"

    bit_arr = np.fromiter((int(b) for b in bit_str), dtype=np.float64)

    if len(bit_arr) > signal_length:
        raise ValueError(
            f"signal_length={signal_length} is too short for number {num} "
            f"({len(bit_arr)} bits)."
        )

    pad_len = signal_length - len(bit_arr)
    if padding == "left":
        return np.pad(bit_arr, (pad_len, 0), mode="constant")
    if padding == "right":
        return np.pad(bit_arr, (0, pad_len), mode="constant")

    raise ValueError("padding must be either 'left' or 'right'.")


def summarize_coefficients(c: np.ndarray) -> np.ndarray:
    """Return [energy, mean_abs, std] for one coefficient/signal vector."""
    c = np.asarray(c, dtype=np.float64)
    energy = float(np.sum(c ** 2))
    mean_abs = float(np.mean(np.abs(c)))
    std = float(np.std(c))
    return np.asarray([energy, mean_abs, std], dtype=np.float64)


def subband_names(level: int) -> List[str]:
    """Names matching pywt.wavedec output: [cA_L, cD_L, ..., cD_1]."""
    return [f"A{level}"] + [f"D{i}" for i in range(level, 0, -1)]


def extract_wavelet_features(
    num: int,
    signal_length: int,
    wavelet: str,
    max_level: int,
    padding: str,
    mask_lsb: bool,
) -> np.ndarray:
    """
    Return shape (number_of_subbands, 3), using energy/MAV/std per subband.
    """
    sig = number_to_bit_signal(
        num,
        signal_length=signal_length,
        padding=padding,
        mask_lsb=mask_lsb,
    )

    w = pywt.Wavelet(wavelet)
    max_possible = pywt.dwt_max_level(len(sig), w.dec_len)
    if max_level > max_possible:
        raise ValueError(
            f"Requested DWT level {max_level}, but signal_length={len(sig)} and "
            f"wavelet='{wavelet}' support at most level {max_possible}."
        )

    coeffs = pywt.wavedec(sig, wavelet, level=max_level)
    return np.stack([summarize_coefficients(c) for c in coeffs], axis=0)


def extract_raw_features(
    num: int,
    signal_length: int,
    padding: str,
    mask_lsb: bool,
) -> np.ndarray:
    """
    No-wavelet baseline.

    The exact same summary statistics are applied directly to the fixed-width
    binary signal. Output shape is (1, 3), where the single band is named RAW.
    """
    sig = number_to_bit_signal(
        num,
        signal_length=signal_length,
        padding=padding,
        mask_lsb=mask_lsb,
    )
    return summarize_coefficients(sig).reshape(1, -1)


def extract_dataset_features(
    numbers: np.ndarray,
    representation: str,
    signal_length: int,
    wavelet: str,
    max_level: int,
    padding: str,
    mask_lsb: bool,
) -> np.ndarray:
    """Return feature tensor with shape (N, bands, 3)."""
    rows = []
    for n in numbers:
        if representation == "wavelet":
            feat = extract_wavelet_features(
                int(n),
                signal_length=signal_length,
                wavelet=wavelet,
                max_level=max_level,
                padding=padding,
                mask_lsb=mask_lsb,
            )
        elif representation == "raw":
            feat = extract_raw_features(
                int(n),
                signal_length=signal_length,
                padding=padding,
                mask_lsb=mask_lsb,
            )
        else:
            raise ValueError("representation must be 'wavelet' or 'raw'.")
        rows.append(feat)

    return np.stack(rows, axis=0)


def parse_feature_names(value: str) -> Tuple[str, ...]:
    """Parse --features energy,mean_abs,std."""
    names = tuple(x.strip().lower() for x in value.split(",") if x.strip())
    if not names:
        raise ValueError("At least one feature must be selected.")

    invalid = [x for x in names if x not in FEATURE_TO_INDEX]
    if invalid:
        raise ValueError(
            f"Unknown feature(s): {invalid}. Valid choices: {FEATURE_NAMES}"
        )

    if len(set(names)) != len(names):
        raise ValueError("Do not repeat feature names in --features.")

    return names


def select_features(X: np.ndarray, feature_names: Sequence[str]) -> np.ndarray:
    indices = [FEATURE_TO_INDEX[name] for name in feature_names]
    return X[:, :, indices]


def fit_cluster_calibrator(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
) -> Tuple[List[List[Optional[KMeans]]], np.ndarray]:
    """
    Fit KMeans on TRAIN FEATURES ONLY, then map each training cluster to its
    empirical odd proportion using TRAIN LABELS ONLY.

    KMeans is unsupervised; the cluster-to-parity mapping is supervised
    calibration. The returned proportions are used as oddness scores, not as
    claimed calibrated probabilities.
    """
    _, n_bands, n_features = X_train.shape

    models: List[List[Optional[KMeans]]] = [
        [None for _ in range(n_features)] for _ in range(n_bands)
    ]
    p_odd = np.zeros((n_bands, n_features, 2), dtype=np.float64)
    global_p_odd = float(np.mean(y_train))

    for band_idx in range(n_bands):
        for feat_idx in range(n_features):
            x = X_train[:, band_idx, feat_idx].reshape(-1, 1)

            if np.unique(x).size < 2:
                models[band_idx][feat_idx] = None
                p_odd[band_idx, feat_idx, :] = global_p_odd
                continue

            km = KMeans(
                n_clusters=2,
                n_init=20,
                random_state=random_state,
            )
            train_clusters = km.fit_predict(x)
            models[band_idx][feat_idx] = km

            for cluster_id in (0, 1):
                members = train_clusters == cluster_id
                if np.any(members):
                    p_odd[band_idx, feat_idx, cluster_id] = float(
                        np.mean(y_train[members])
                    )
                else:
                    p_odd[band_idx, feat_idx, cluster_id] = global_p_odd

    return models, p_odd


def predict_oddness_scores(
    X: np.ndarray,
    models: List[List[Optional[KMeans]]],
    p_odd: np.ndarray,
) -> np.ndarray:
    """Predict equal-weight oddness scores from already-trained clusters."""
    n_samples, n_bands, n_features = X.shape
    component_scores = np.zeros(
        (n_samples, n_bands, n_features), dtype=np.float64
    )

    for band_idx in range(n_bands):
        for feat_idx in range(n_features):
            model = models[band_idx][feat_idx]

            if model is None:
                component_scores[:, band_idx, feat_idx] = p_odd[
                    band_idx, feat_idx, 0
                ]
                continue

            cluster_ids = model.predict(
                X[:, band_idx, feat_idx].reshape(-1, 1)
            )
            component_scores[:, band_idx, feat_idx] = p_odd[
                band_idx, feat_idx, cluster_ids
            ]

    return np.mean(component_scores, axis=(1, 2))


def wilson_interval(correct: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Approximate 95% Wilson interval for classification accuracy."""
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


def evaluate_predictions(y_true: np.ndarray, preds: np.ndarray) -> dict:
    preds = np.asarray(preds, dtype=int)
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


def evaluate_scores(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, dict]:
    preds = (scores > 0.5).astype(int)
    return preds, evaluate_predictions(y_true, preds)


def make_split(
    labels: np.ndarray,
    test_size: float,
    val_size: float,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def evaluate_feature_tensor(
    X_all: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    feature_names: Sequence[str],
    random_state: int,
) -> Tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train/calibrate on train only and evaluate train + validation."""
    X_selected = select_features(X_all, feature_names)
    X_train, y_train = X_selected[train_idx], labels[train_idx]
    X_val, y_val = X_selected[val_idx], labels[val_idx]

    models, p_odd = fit_cluster_calibrator(
        X_train=X_train,
        y_train=y_train,
        random_state=random_state,
    )

    train_scores = predict_oddness_scores(X_train, models, p_odd)
    val_scores = predict_oddness_scores(X_val, models, p_odd)

    train_preds, train_metrics = evaluate_scores(y_train, train_scores)
    val_preds, val_metrics = evaluate_scores(y_val, val_scores)

    result = {
        "features": list(feature_names),
        "train": train_metrics,
        "validation": val_metrics,
    }
    return result, train_scores, train_preds, val_scores, val_preds


def plot_scores(
    numbers: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    out_path: Path,
    split_name: str,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    order = np.argsort(numbers)
    numbers = numbers[order]
    labels = labels[order]
    scores = scores[order]

    plt.figure(figsize=(12, 5))
    plt.scatter(numbers[labels == 0], scores[labels == 0], s=10, alpha=0.7, label="Even")
    plt.scatter(numbers[labels == 1], scores[labels == 1], s=10, alpha=0.7, label="Odd")
    plt.axhline(0.5, linestyle="--", label="Decision threshold = 0.5")
    plt.title(f"Parity oddness scores ({split_name})")
    plt.xlabel("Integer n")
    plt.ylabel("Oddness score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_suite_summary(rows: List[dict], out_path: Path) -> None:
    labels = [row["name"] for row in rows]
    values = [100.0 * row["validation_accuracy"] for row in rows]

    plt.figure(figsize=(13, 6))
    positions = np.arange(len(labels))
    plt.bar(positions, values)
    plt.axhline(50.0, linestyle="--", label="50% chance reference")
    plt.xticks(positions, labels, rotation=35, ha="right")
    plt.ylabel("Validation accuracy (%)")
    plt.title("Validation ablation summary")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def validate_signal_length(
    signal_length: int,
    max_num: int,
    representation: str,
    wavelet: str,
    max_level: int,
) -> None:
    if signal_length < 1:
        raise ValueError("--signal_length must be >= 1.")

    min_bits = max(1, int(max_num).bit_length())
    if signal_length < min_bits:
        raise ValueError(
            f"--signal_length={signal_length} is shorter than the largest "
            f"integer's binary width ({min_bits})."
        )

    if representation == "wavelet":
        max_supported = pywt.dwt_max_level(
            signal_length,
            pywt.Wavelet(wavelet).dec_len,
        )
        if max_level > max_supported:
            raise ValueError(
                f"--signal_length={signal_length} supports at most DWT level "
                f"{max_supported} for wavelet='{wavelet}'."
            )


def metrics_row(name: str, kind: str, features: Sequence[str], result: dict) -> dict:
    vm = result["validation"]
    return {
        "name": name,
        "kind": kind,
        "features": "+".join(features),
        "train_accuracy": result.get("train", {}).get("accuracy", float("nan")),
        "validation_accuracy": vm["accuracy"],
        "validation_balanced_accuracy": vm["balanced_accuracy"],
        "ci95_low": vm["accuracy_ci95_wilson"][0],
        "ci95_high": vm["accuracy_ci95_wilson"][1],
    }


def run_suite(
    args: argparse.Namespace,
    numbers: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    signal_length: int,
    res_dir: Path,
) -> None:
    """
    Run the remaining paper-focused validation ablations WITHOUT touching test.

    Includes:
      - wavelet full feature set
      - one-feature wavelet ablations
      - no-wavelet raw-summary baseline
      - one-feature raw-summary baselines
      - LSB-masked wavelet ablation
      - right-padding wavelet ablation
      - train-majority baseline
      - exact-LSB reference
    """
    if args.final_test:
        raise ValueError("Do not combine --suite with --final_test. The suite is validation-only.")
    if args.representation != "wavelet":
        raise ValueError("--suite is defined around a wavelet candidate; use --representation wavelet.")

    print("\n=== V3 VALIDATION ABLATION SUITE ===")
    print(
        f"Candidate: wavelet={args.wavelet}, level={args.max_level}, "
        f"signal_length={signal_length}, primary_padding={args.padding}"
    )
    print("Held-out test set is NOT evaluated.\n")

    # Extract each expensive representation only once.
    print("[1/4] Extracting primary wavelet features...")
    X_wave = extract_dataset_features(
        numbers=numbers,
        representation="wavelet",
        signal_length=signal_length,
        wavelet=args.wavelet,
        max_level=args.max_level,
        padding=args.padding,
        mask_lsb=False,
    )

    print("[2/4] Extracting raw-binary summary baseline...")
    X_raw = extract_dataset_features(
        numbers=numbers,
        representation="raw",
        signal_length=signal_length,
        wavelet=args.wavelet,
        max_level=args.max_level,
        padding=args.padding,
        mask_lsb=False,
    )

    print("[3/4] Extracting LSB-masked wavelet features...")
    X_masked = extract_dataset_features(
        numbers=numbers,
        representation="wavelet",
        signal_length=signal_length,
        wavelet=args.wavelet,
        max_level=args.max_level,
        padding=args.padding,
        mask_lsb=True,
    )

    alternate_padding = "right" if args.padding == "left" else "left"
    print(f"[4/4] Extracting {alternate_padding}-padding wavelet features...")
    X_alt_padding = extract_dataset_features(
        numbers=numbers,
        representation="wavelet",
        signal_length=signal_length,
        wavelet=args.wavelet,
        max_level=args.max_level,
        padding=alternate_padding,
        mask_lsb=False,
    )

    experiments: List[Tuple[str, str, np.ndarray, Tuple[str, ...]]] = [
        ("wavelet_full", "wavelet", X_wave, FEATURE_NAMES),
        ("wavelet_energy", "wavelet_feature_ablation", X_wave, ("energy",)),
        ("wavelet_mean_abs", "wavelet_feature_ablation", X_wave, ("mean_abs",)),
        ("wavelet_std", "wavelet_feature_ablation", X_wave, ("std",)),
        ("raw_summary_full", "raw_baseline", X_raw, FEATURE_NAMES),
        ("raw_summary_energy", "raw_baseline", X_raw, ("energy",)),
        ("raw_summary_mean_abs", "raw_baseline", X_raw, ("mean_abs",)),
        ("raw_summary_std", "raw_baseline", X_raw, ("std",)),
        ("wavelet_lsb_masked", "lsb_ablation", X_masked, FEATURE_NAMES),
        (f"wavelet_{alternate_padding}_padding", "padding_ablation", X_alt_padding, FEATURE_NAMES),
    ]

    rows: List[dict] = []
    detailed: Dict[str, dict] = {}
    score_payload: Dict[str, np.ndarray] = {}

    for name, kind, X, features in experiments:
        result, _, _, val_scores, val_preds = evaluate_feature_tensor(
            X_all=X,
            labels=labels,
            train_idx=train_idx,
            val_idx=val_idx,
            feature_names=features,
            random_state=args.random_state,
        )
        detailed[name] = result
        rows.append(metrics_row(name, kind, features, result))
        score_payload[f"{name}__scores"] = val_scores
        score_payload[f"{name}__preds"] = val_preds

    # Baseline learned only from training-label prevalence.
    y_train = labels[train_idx]
    y_val = labels[val_idx]
    majority_class = int(np.mean(y_train) > 0.5)
    majority_preds = np.full_like(y_val, majority_class)
    majority_metrics = evaluate_predictions(y_val, majority_preds)
    majority_result = {
        "features": [],
        "train": evaluate_predictions(
            y_train, np.full_like(y_train, majority_class)
        ),
        "validation": majority_metrics,
    }
    detailed["train_majority"] = majority_result
    rows.append(metrics_row("train_majority", "baseline", (), majority_result))

    # Exact rule reference, not an ML baseline.
    exact_preds = numbers[val_idx] % 2
    exact_metrics = evaluate_predictions(y_val, exact_preds)
    exact_result = {
        "features": ["exact_lsb_rule"],
        "validation": exact_metrics,
    }
    detailed["exact_lsb_reference"] = exact_result
    rows.append(
        {
            "name": "exact_lsb_reference",
            "kind": "exact_reference",
            "features": "n & 1",
            "train_accuracy": 1.0,
            "validation_accuracy": exact_metrics["accuracy"],
            "validation_balanced_accuracy": exact_metrics["balanced_accuracy"],
            "ci95_low": exact_metrics["accuracy_ci95_wilson"][0],
            "ci95_high": exact_metrics["accuracy_ci95_wilson"][1],
        }
    )

    print("\nValidation results")
    print("-" * 95)
    print(f"{'Experiment':31s} {'Train':>9s} {'Val':>9s} {'95% CI':>22s}")
    print("-" * 95)
    for row in rows:
        train_value = row["train_accuracy"]
        train_text = "n/a" if np.isnan(train_value) else f"{100*train_value:6.2f}%"
        ci_text = f"[{100*row['ci95_low']:.2f}%, {100*row['ci95_high']:.2f}%]"
        print(
            f"{row['name']:31s} {train_text:>9s} "
            f"{100*row['validation_accuracy']:8.2f}% {ci_text:>22s}"
        )
    print("-" * 95)

    suite_meta = {
        "dataset": {
            "start": int(args.start),
            "end_exclusive": int(args.end),
            "n_total": int(len(numbers)),
            "n_train": int(len(train_idx)),
            "n_validation": int(len(val_idx)),
            "n_test_held_out": int(len(test_idx)),
        },
        "candidate": {
            "wavelet": args.wavelet,
            "max_level": int(args.max_level),
            "signal_length": int(signal_length),
            "primary_padding": args.padding,
            "subbands": subband_names(args.max_level),
            "features": list(FEATURE_NAMES),
            "random_state": int(args.random_state),
        },
        "test_evaluated": False,
        "notes": {
            "raw_summary_baseline": (
                "Applies the same energy/mean_abs/std summaries directly to the "
                "fixed-width binary signal, without DWT."
            ),
            "exact_lsb_reference": (
                "Exact arithmetic/bitwise reference only; not an ML model."
            ),
        },
        "experiments": detailed,
    }

    with open(res_dir / "ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(suite_meta, f, indent=2)

    fieldnames = [
        "name",
        "kind",
        "features",
        "train_accuracy",
        "validation_accuracy",
        "validation_balanced_accuracy",
        "ci95_low",
        "ci95_high",
    ]
    with open(res_dir / "ablation_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    np.savez_compressed(
        res_dir / "ablation_validation_scores.npz",
        numbers=numbers[val_idx],
        labels=labels[val_idx],
        indices=val_idx,
        **score_payload,
    )

    np.savez_compressed(
        res_dir / "split_indices.npz",
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )

    plot_suite_summary(rows, res_dir / "ablation_summary.png")

    print(f"\nSaved suite results to: {res_dir.resolve()}")
    print("Files: ablation_summary.csv, ablation_summary.json, ablation_summary.png")
    print("IMPORTANT: test set remains untouched. Do not run --final_test until the configuration is frozen.")


def run_single(
    args: argparse.Namespace,
    numbers: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    signal_length: int,
    feature_names: Tuple[str, ...],
    res_dir: Path,
) -> None:
    X_all = extract_dataset_features(
        numbers=numbers,
        representation=args.representation,
        signal_length=signal_length,
        wavelet=args.wavelet,
        max_level=args.max_level,
        padding=args.padding,
        mask_lsb=args.mask_lsb,
    )

    result_core, train_scores, train_preds, val_scores, val_preds = evaluate_feature_tensor(
        X_all=X_all,
        labels=labels,
        train_idx=train_idx,
        val_idx=val_idx,
        feature_names=feature_names,
        random_state=args.random_state,
    )

    if args.representation == "wavelet":
        bands = subband_names(args.max_level)
    else:
        bands = ["RAW"]

    result = {
        "experiment": {
            "start": int(args.start),
            "end_exclusive": int(args.end),
            "representation": args.representation,
            "wavelet": args.wavelet if args.representation == "wavelet" else None,
            "max_level": int(args.max_level) if args.representation == "wavelet" else None,
            "bands": bands,
            "features": list(feature_names),
            "padding": args.padding,
            "mask_lsb": bool(args.mask_lsb),
            "signal_length": int(signal_length),
            "random_state": int(args.random_state),
            "train_fraction": float(1.0 - args.val_size - args.test_size),
            "val_fraction": float(args.val_size),
            "test_fraction": float(args.test_size),
            "method_note": (
                "KMeans is fit on training features only; cluster-to-parity "
                "calibration uses training labels only."
            ),
        },
        "train": result_core["train"],
        "validation": result_core["validation"],
    }

    train_metrics = result["train"]
    val_metrics = result["validation"]

    print(
        f"Representation={args.representation}, padding={args.padding}, "
        f"mask_lsb={args.mask_lsb}, signal_length={signal_length}, "
        f"features={','.join(feature_names)}"
    )
    if args.representation == "wavelet":
        print(f"Wavelet={args.wavelet}, level={args.max_level}")
    print(
        f"Train accuracy:      {train_metrics['accuracy'] * 100:.2f}% "
        f"({train_metrics['n_samples']} samples)"
    )
    print(
        f"Validation accuracy: {val_metrics['accuracy'] * 100:.2f}% "
        f"({val_metrics['n_samples']} samples)"
    )
    print(
        "Validation 95% CI:   "
        f"[{val_metrics['accuracy_ci95_wilson'][0] * 100:.2f}%, "
        f"{val_metrics['accuracy_ci95_wilson'][1] * 100:.2f}%]"
    )

    np.savez_compressed(
        res_dir / "validation_scores.npz",
        numbers=numbers[val_idx],
        labels=labels[val_idx],
        scores=val_scores,
        preds=val_preds,
        indices=val_idx,
    )
    np.savez_compressed(
        res_dir / "split_indices.npz",
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )

    plot_scores(
        numbers=numbers[val_idx],
        labels=labels[val_idx],
        scores=val_scores,
        out_path=res_dir / "validation_scores.png",
        split_name="validation",
    )

    if args.final_test:
        # Only do this after ALL design choices are frozen.
        selected = select_features(X_all, feature_names)
        final_train_idx = np.concatenate([train_idx, val_idx])
        X_final_train = selected[final_train_idx]
        y_final_train = labels[final_train_idx]
        X_test = selected[test_idx]
        y_test = labels[test_idx]

        final_models, final_p_odd = fit_cluster_calibrator(
            X_train=X_final_train,
            y_train=y_final_train,
            random_state=args.random_state,
        )
        test_scores = predict_oddness_scores(X_test, final_models, final_p_odd)
        test_preds, test_metrics = evaluate_scores(y_test, test_scores)
        result["test"] = test_metrics

        print(
            f"FINAL test accuracy: {test_metrics['accuracy'] * 100:.2f}% "
            f"({test_metrics['n_samples']} samples)"
        )
        print(
            "Test 95% CI:         "
            f"[{test_metrics['accuracy_ci95_wilson'][0] * 100:.2f}%, "
            f"{test_metrics['accuracy_ci95_wilson'][1] * 100:.2f}%]"
        )
        print(
            f"Balanced accuracy:   {test_metrics['balanced_accuracy'] * 100:.2f}%"
        )
        print(
            f"Confusion matrix:    TN={test_metrics['tn']} FP={test_metrics['fp']} "
            f"FN={test_metrics['fn']} TP={test_metrics['tp']}"
        )

        np.savez_compressed(
            res_dir / "test_scores.npz",
            numbers=numbers[test_idx],
            labels=y_test,
            scores=test_scores,
            preds=test_preds,
            indices=test_idx,
        )
        plot_scores(
            numbers=numbers[test_idx],
            labels=y_test,
            scores=test_scores,
            out_path=res_dir / "test_scores.png",
            split_name="held-out test",
        )

    with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Saved results to: {res_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Leakage-safe parity experiments with wavelet features, raw-summary "
            "baseline, feature ablations, and a held-out final test."
        )
    )

    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=10001, help="exclusive")

    parser.add_argument(
        "--representation",
        choices=("wavelet", "raw"),
        default="wavelet",
        help="wavelet = DWT summaries; raw = same summaries directly on binary signal",
    )
    parser.add_argument("--wavelet", type=str, default="db2")
    parser.add_argument("--max_level", type=int, default=3)
    parser.add_argument(
        "--padding",
        choices=("left", "right"),
        default="left",
    )
    parser.add_argument("--mask_lsb", action="store_true")
    parser.add_argument(
        "--signal_length",
        type=int,
        default=32,
        help=(
            "Fixed binary signal length. V3 defaults to 32 because it is the "
            "smallest tested width supporting db2 level 3 for 0..10000."
        ),
    )
    parser.add_argument(
        "--features",
        type=str,
        default="energy,mean_abs,std",
        help="Comma-separated subset of: energy,mean_abs,std",
    )

    parser.add_argument("--test_size", type=float, default=0.20)
    parser.add_argument("--val_size", type=float, default=0.20)
    parser.add_argument("--random_state", type=int, default=42)

    parser.add_argument(
        "--suite",
        action="store_true",
        help=(
            "Run the validation-only paper ablation suite: wavelet feature "
            "ablations, raw baseline, LSB mask, padding ablation, and references."
        ),
    )
    parser.add_argument(
        "--final_test",
        action="store_true",
        help="Evaluate held-out test after the configuration is frozen.",
    )
    parser.add_argument("--results_dir", type=str, default="results_v3")

    args = parser.parse_args()

    if args.end <= args.start:
        raise ValueError("--end must be greater than --start.")
    if args.start < 0:
        raise ValueError("Only non-negative integers are supported.")
    if not (0.0 < args.test_size < 1.0):
        raise ValueError("--test_size must be between 0 and 1.")
    if not (0.0 < args.val_size < 1.0):
        raise ValueError("--val_size must be between 0 and 1.")
    if args.test_size + args.val_size >= 1.0:
        raise ValueError("--test_size + --val_size must be < 1.")

    feature_names = parse_feature_names(args.features)

    numbers = np.arange(args.start, args.end, dtype=int)
    labels = numbers % 2
    max_num = int(np.max(numbers))

    if args.signal_length is None:
        if args.representation == "wavelet":
            signal_length = choose_signal_length(
                max_num=max_num,
                wavelet=args.wavelet,
                max_level=args.max_level,
            )
        else:
            signal_length = next_power_of_two(max(1, max_num.bit_length()))
    else:
        signal_length = int(args.signal_length)

    # Suite always uses a wavelet candidate, so validate for wavelet even if the
    # parser's representation were accidentally changed.
    validation_representation = "wavelet" if args.suite else args.representation
    validate_signal_length(
        signal_length=signal_length,
        max_num=max_num,
        representation=validation_representation,
        wavelet=args.wavelet,
        max_level=args.max_level,
    )

    train_idx, val_idx, test_idx = make_split(
        labels=labels,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_state,
    )

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    if args.suite:
        run_suite(
            args=args,
            numbers=numbers,
            labels=labels,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            signal_length=signal_length,
            res_dir=res_dir,
        )
    else:
        validate_signal_length(
            signal_length=signal_length,
            max_num=max_num,
            representation=args.representation,
            wavelet=args.wavelet,
            max_level=args.max_level,
        )
        run_single(
            args=args,
            numbers=numbers,
            labels=labels,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            signal_length=signal_length,
            feature_names=feature_names,
            res_dir=res_dir,
        )


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", str(Path.home() / ".matplotlib"))
    main()
