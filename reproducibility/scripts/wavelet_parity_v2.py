#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pywt
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


FEATURE_NAMES = ("energy", "mean_abs", "std")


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
      2) a power of two (a design choice, not a DWT requirement), and
      3) long enough for the requested DWT level for the selected wavelet.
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
    Convert an integer to a fixed-length binary signal.

    padding='left' is the primary representation:
        5 -> 00000101
    padding='right' is useful as a boundary-artifact ablation:
        5 -> 10100000

    If mask_lsb=True, the natural binary representation's least-significant bit
    is set to zero before padding. This removes the explicit parity bit and is
    an important ablation.
    """
    if num < 0:
        raise ValueError("This experiment expects non-negative integers.")

    bit_str = bin(int(num))[2:]  # MSB -> LSB

    if mask_lsb:
        # Parity is exactly the least-significant bit in binary.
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


def subband_names(level: int) -> List[str]:
    """Names matching pywt.wavedec output: [cA_L, cD_L, ..., cD_1]."""
    return [f"A{level}"] + [f"D{i}" for i in range(level, 0, -1)]


def extract_features(
    num: int,
    signal_length: int,
    wavelet: str = "haar",
    max_level: int = 3,
    padding: str = "left",
    mask_lsb: bool = False,
) -> np.ndarray:
    """
    Compute independent summary features for every DWT subband.

    Returns shape:
        (number_of_subbands, 3)

    Features:
        energy   = sum(c^2)
        mean_abs = mean(|c|)
        std      = standard deviation(c)

    L2 norm was removed because energy = L2^2, so using both duplicates the
    same information.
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

    feats = []
    for c in coeffs:
        c = np.asarray(c, dtype=np.float64)
        energy = float(np.sum(c ** 2))
        mean_abs = float(np.mean(np.abs(c)))
        std = float(np.std(c))
        feats.append([energy, mean_abs, std])

    return np.asarray(feats, dtype=np.float64)


def extract_dataset_features(
    numbers: np.ndarray,
    signal_length: int,
    wavelet: str,
    max_level: int,
    padding: str,
    mask_lsb: bool,
) -> np.ndarray:
    """Return feature tensor with shape (N, subbands, features)."""
    return np.stack(
        [
            extract_features(
                int(n),
                signal_length=signal_length,
                wavelet=wavelet,
                max_level=max_level,
                padding=padding,
                mask_lsb=mask_lsb,
            )
            for n in numbers
        ],
        axis=0,
    )


def fit_cluster_calibrator(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
) -> Tuple[List[List[Optional[KMeans]]], np.ndarray]:
    """
    Fit KMeans on TRAIN FEATURES ONLY, then calibrate each cluster using
    TRAIN LABELS ONLY.

    KMeans itself remains unsupervised. The cluster-to-parity mapping is a
    supervised calibration step and should be described that way in the paper.

    Returns:
        models[band][feature]
        p_odd[band, feature, cluster_id]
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

            # Some subband/statistic combinations can be constant.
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
    """
    Assign each sample to TRAINED clusters and aggregate empirical train-cluster
    odd proportions using equal weights.

    This is an oddness score, not a calibrated probability estimate.
    """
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

    # Equal weighting avoids unsupported hand-chosen level weights.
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


def evaluate_scores(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, dict]:
    preds = (scores > 0.5).astype(int)

    acc = float(accuracy_score(y_true, preds))
    bal_acc = float(balanced_accuracy_score(y_true, preds))
    tn, fp, fn, tp = confusion_matrix(
        y_true, preds, labels=[0, 1]
    ).ravel()

    ci_low, ci_high = wilson_interval(int(np.sum(preds == y_true)), len(y_true))

    metrics = {
        "n_samples": int(len(y_true)),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "accuracy_ci95_wilson": [ci_low, ci_high],
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return preds, metrics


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
    plt.scatter(
        numbers[labels == 0],
        scores[labels == 0],
        s=10,
        alpha=0.7,
        label="Even",
    )
    plt.scatter(
        numbers[labels == 1],
        scores[labels == 1],
        s=10,
        alpha=0.7,
        label="Odd",
    )
    plt.axhline(0.5, linestyle="--", label="Decision threshold = 0.5")
    plt.title(f"Wavelet + KMeans oddness scores ({split_name})")
    plt.xlabel("Integer n")
    plt.ylabel("Oddness score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Leakage-safe Wavelet + KMeans parity experiment. "
            "KMeans is fit on train features only; cluster-to-parity calibration "
            "uses train labels only."
        )
    )

    # Match the paper's stated dataset: integers 0..10,000 inclusive.
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=10001, help="exclusive")

    parser.add_argument("--wavelet", type=str, default="haar")
    parser.add_argument("--max_level", type=int, default=3)
    parser.add_argument(
        "--padding",
        choices=("left", "right"),
        default="left",
        help=(
            "left = primary fixed-width representation; "
            "right = boundary-artifact ablation"
        ),
    )
    parser.add_argument(
        "--mask_lsb",
        action="store_true",
        help="Set the natural binary LSB to zero before DWT (parity-bit ablation).",
    )
    parser.add_argument(
        "--signal_length",
        type=int,
        default=None,
        help=(
            "Optional fixed binary signal length. If omitted, choose the smallest "
            "power of two that supports the data and requested DWT level."
        ),
    )

    parser.add_argument("--test_size", type=float, default=0.20)
    parser.add_argument("--val_size", type=float, default=0.20)
    parser.add_argument("--random_state", type=int, default=42)

    parser.add_argument(
        "--final_test",
        action="store_true",
        help=(
            "After validation, refit on train+validation and evaluate the held-out "
            "test set. Use this only after model/hyperparameter choices are fixed."
        ),
    )

    parser.add_argument("--results_dir", type=str, default="results_v2")
    parser.add_argument("--fig", type=str, default=None)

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

    numbers = np.arange(args.start, args.end, dtype=int)
    labels = numbers % 2
    indices = np.arange(len(numbers))

    if args.signal_length is None:
        signal_length = choose_signal_length(
            max_num=int(np.max(numbers)),
            wavelet=args.wavelet,
            max_level=args.max_level,
        )
    else:
        signal_length = int(args.signal_length)
        if signal_length < 1:
            raise ValueError("--signal_length must be >= 1.")
        if signal_length < max(1, int(np.max(numbers)).bit_length()):
            raise ValueError(
                "--signal_length is shorter than the largest integer's binary width."
            )
        max_supported = pywt.dwt_max_level(
            signal_length, pywt.Wavelet(args.wavelet).dec_len
        )
        if args.max_level > max_supported:
            raise ValueError(
                f"--signal_length={signal_length} supports at most DWT level "
                f"{max_supported} for wavelet='{args.wavelet}'."
            )

    # Fixed split. Test remains untouched during model selection unless
    # --final_test is explicitly requested.
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=labels,
    )

    relative_val_size = args.val_size / (1.0 - args.test_size)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=relative_val_size,
        random_state=args.random_state,
        stratify=labels[train_val_idx],
    )

    X_all = extract_dataset_features(
        numbers=numbers,
        signal_length=signal_length,
        wavelet=args.wavelet,
        max_level=args.max_level,
        padding=args.padding,
        mask_lsb=args.mask_lsb,
    )

    X_train, y_train = X_all[train_idx], labels[train_idx]
    X_val, y_val = X_all[val_idx], labels[val_idx]

    models, p_odd = fit_cluster_calibrator(
        X_train=X_train,
        y_train=y_train,
        random_state=args.random_state,
    )

    train_scores = predict_oddness_scores(X_train, models, p_odd)
    val_scores = predict_oddness_scores(X_val, models, p_odd)

    train_preds, train_metrics = evaluate_scores(y_train, train_scores)
    val_preds, val_metrics = evaluate_scores(y_val, val_scores)

    result = {
        "experiment": {
            "start": int(args.start),
            "end_exclusive": int(args.end),
            "wavelet": args.wavelet,
            "max_level": int(args.max_level),
            "subbands": subband_names(args.max_level),
            "features": list(FEATURE_NAMES),
            "padding": args.padding,
            "mask_lsb": bool(args.mask_lsb),
            "signal_length": int(signal_length),
            "random_state": int(args.random_state),
            "train_fraction": float(1.0 - args.val_size - args.test_size),
            "val_fraction": float(args.val_size),
            "test_fraction": float(args.test_size),
            "score_definition": (
                "Equal-weight mean of train-cluster empirical odd proportions "
                "across subband-feature components."
            ),
            "method_note": (
                "KMeans is unsupervised, but cluster-to-parity calibration uses "
                "training labels. This is not a fully unsupervised classifier."
            ),
        },
        "train": train_metrics,
        "validation": val_metrics,
    }

    print(
        f"Representation: padding={args.padding}, mask_lsb={args.mask_lsb}, "
        f"signal_length={signal_length}"
    )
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

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        res_dir / "validation_scores.npz",
        numbers=numbers[val_idx],
        labels=y_val,
        scores=val_scores,
        preds=val_preds,
        indices=val_idx,
    )

    # Save split indices so every ablation/configuration can use the exact same split.
    np.savez_compressed(
        res_dir / "split_indices.npz",
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )

    plot_target = (
        Path(args.fig)
        if args.fig is not None
        else res_dir / "validation_scores.png"
    )
    plot_scores(
        numbers=numbers[val_idx],
        labels=y_val,
        scores=val_scores,
        out_path=plot_target,
        split_name="validation",
    )

    if args.final_test:
        # Hyperparameters are assumed fixed at this point.
        # Refit/calibrate on train+validation, then evaluate test ONCE.
        final_train_idx = np.concatenate([train_idx, val_idx])
        X_final_train = X_all[final_train_idx]
        y_final_train = labels[final_train_idx]
        X_test = X_all[test_idx]
        y_test = labels[test_idx]

        final_models, final_p_odd = fit_cluster_calibrator(
            X_train=X_final_train,
            y_train=y_final_train,
            random_state=args.random_state,
        )
        test_scores = predict_oddness_scores(
            X_test, final_models, final_p_odd
        )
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

        np.savez_compressed(
            res_dir / "test_scores.npz",
            numbers=numbers[test_idx],
            labels=y_test,
            scores=test_scores,
            preds=test_preds,
            indices=test_idx,
        )

        test_plot = (
            plot_target.with_name(plot_target.stem + "_test" + plot_target.suffix)
        )
        plot_scores(
            numbers=numbers[test_idx],
            labels=y_test,
            scores=test_scores,
            out_path=test_plot,
            split_name="held-out test",
        )

    with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Saved results to: {res_dir.resolve()}")


if __name__ == "__main__":
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path.home() / ".matplotlib"),
    )
    main()
