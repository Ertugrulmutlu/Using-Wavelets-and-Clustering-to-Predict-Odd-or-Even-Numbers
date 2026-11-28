# Reproducibility Guide

This guide describes the September 2026 revision of **Wavelet-Based Parity Detection Revisited: Representation Dependence, Generalization, and Mechanistic Analysis**.

## Snapshot and environment

Use the Git tag `paper-v2`, not the moving `main` branch, for manuscript replication. Recorded runtime information is in [RUNTIME.txt](reproducibility/RUNTIME.txt), and the artifact inventory is in [MANIFEST.txt](reproducibility/MANIFEST.txt).

The recorded environment is Python 3.12.13. In an activated virtual environment, install the exact recorded dependencies:

```bash
python -m pip install -r requirements-paper-v2.txt
```

The commands below are run from the repository root. They write new outputs under `runs/` rather than overwriting the archived artifacts. Numerical results may vary across environments.

## Frozen primary configuration

| Setting | Value |
| --- | --- |
| Dataset | Integers 0–10,000 inclusive |
| Signal width | 32 bits |
| Padding | Left-zero padding |
| Wavelet | db2 |
| Decomposition level | 3 |
| Boundary mode | Symmetric |
| Feature | Mean absolute coefficient magnitude (MAV) |
| Clusters per subband | 2 |
| Random state | 42 |
| Original split | 6,000 train / 2,000 validation / 2,001 test |

After configuration selection, final clustering models and training-label calibration are refitted using the combined training and validation sets before the single held-out evaluation. The held-out test set is not used for secondary model selection.

```bash
python reproducibility/scripts/wavelet_parity_v3.py --features mean_abs --final_test --results_dir runs/primary
```

The explicit `--features mean_abs` argument is essential: the default includes three feature types. The other settings use the frozen V3 defaults.

Expected archived metrics ([JSON](reproducibility/artifacts/primary/metrics.json)):

| Metric | Value |
| --- | --- |
| N | 2,001 |
| Accuracy | 84.26% |
| Balanced accuracy | 84.26% |
| 95% Wilson CI | 82.60–85.79% |
| TN / FP / FN / TP | 837 / 164 / 151 / 849 |

## Validation-stage experiments (V3)

```bash
python reproducibility/scripts/wavelet_parity_v3.py --features mean_abs --mask_lsb --results_dir runs/lsb_masked_mav
python reproducibility/scripts/wavelet_parity_v3.py --features mean_abs --padding right --results_dir runs/right_padding_mav
python reproducibility/scripts/wavelet_parity_v3.py --suite --results_dir runs/v3_suite
```

The clean MAV-only ablations give 48.15% (LSB masked) and 65.20% (right padding) on the same validation split. Do not combine `--suite` with `--final_test`: the suite is validation-only.

Model-selection comparisons cover wavelet family, decomposition depth and signal width. For the available arguments, run:

```bash
python reproducibility/scripts/wavelet_parity_v3.py --help
```

## Secondary robustness and generalization (V4)

```bash
python reproducibility/scripts/wavelet_parity_v4.py --mode all --results_dir runs/v4
```

Individual modes: `seeds`, `subbands`, `ood`, `learning`. The default OOD analysis includes 900,000 integers in the largest range; exhaustive execution may be computationally expensive.

Across 20 stratified random 80/20 splits (seeds 0–19), the frozen representation obtains **84.20% ± 0.57 percentage points** in test accuracy. Because the test subsets overlap, the standard deviation is descriptive rather than based on independent datasets.

## Secondary mechanisms (V5)

```bash
python reproducibility/scripts/wavelet_parity_v5.py --mode all --results_dir runs/v5
```

Individual modes: `position`, `permutation`, `bitlength`, `boundary`, `coarse_baseline`, `k_sensitivity`.

Separate models are trained and evaluated within 10-, 12-, 14-, 16-, 18- and 20-bit magnitude bands. For the smaller bands all available integers are used. The 18- and 20-bit bands each use a reproducible parity-stratified cap of 50,000 samples before an 80/20 split (10,000 test examples each).

V4 and V5 explain robustness and limitations; they do not replace the frozen primary result.

## Script and artifact inventory

| Script | Purpose |
| --- | --- |
| `main.py` | Original exploratory implementation; not held-out evaluation |
| `wavelet_parity_v2.py` | Earlier leakage-safe experiment |
| `wavelet_parity_v3.py` | Model selection, primary evaluation and validation controls |
| `wavelet_parity_v4.py` | Repeated splits, learning curve, OOD and subband ablation |
| `wavelet_parity_v5.py` | Bit-position, spatial ordering, boundary, k and bit-length controls, coarse baselines |

Scripts V2–V5 are located in `reproducibility/scripts/`.

| Archived artifact directory | Contents |
| --- | --- |
| [primary](reproducibility/artifacts/primary/) | Split indices, validation and test scores, metrics and figures |
| [model_selection](reproducibility/artifacts/model_selection/) | Validation-stage configuration comparisons |
| [core_ablations](reproducibility/artifacts/core_ablations/) | Clean MAV-only controls |
| [v3_suite](reproducibility/artifacts/v3_suite/) | Broader validation ablations |
| [v4](reproducibility/artifacts/v4/) | Robustness, learning curves, OOD and subband results |
| [v5](reproducibility/artifacts/v5/) | Mechanistic controls and sensitivity analyses |

Compare newly generated JSON/CSV outputs against the archived evidence. The commands document the inspected script interfaces; they are not a report of fresh execution.
