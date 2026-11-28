# Wavelet-Based Parity Detection Revisited

**Representation Dependence, Generalization, and Mechanistic Analysis**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Research](https://img.shields.io/badge/Project-Research%20%26%20Reproducibility-596579)
[![Manuscript snapshot](https://img.shields.io/badge/Snapshot-paper--v2-26734d)](https://github.com/Ertugrulmutlu/Using-Wavelets-and-Clustering-to-Predict-Odd-or-Even-Numbers/tree/paper-v2)

Research code and experimental artifacts for the September 2026 manuscript revision by **Ertuğrul Mutlu**, RWTH Aachen University, Department of Computer Engineering.

[Reproducibility guide](REPRODUCIBILITY.md) · [Primary metrics](reproducibility/artifacts/primary/metrics.json) · [Citation](CITATION.cff) · [Frozen manuscript snapshot](https://github.com/Ertugrulmutlu/Using-Wavelets-and-Clustering-to-Predict-Odd-or-Even-Numbers/tree/paper-v2)

## Research question

Parity is exactly determined by the least significant bit (LSB): `n % 2` is an exact solution. Machine learning is unnecessary for that task.

Instead, this study uses parity as a controlled diagnostic: **how does a numerical representation affect the statistical recoverability of symbolic information already present in its input?**

The experiments examine spatial bit layout, multiscale wavelet filtering, boundary extension and distribution shift. The contribution is explanatory, not a competitive parity prediction algorithm.

## Method

```mermaid
flowchart LR
    A[Integer] --> B[32-bit binary signal]
    B --> C[Level-3 db2 DWT]
    C --> D[MAV per subband]
    D --> E[K-means per subband]
    E --> F[Cluster-to-parity calibration]
    F --> G[Parity score and prediction]
```

K-means is fitted without labels; cluster-to-parity calibration uses training labels only. The complete prediction pipeline is therefore not fully unsupervised. After selecting the configuration on validation data, the frozen model is refitted on training plus validation data before the held-out test evaluation.

| Frozen primary setting | Value |
| --- | --- |
| Dataset | Integers 0–10,000 (inclusive) |
| Signal | 32 bits, left-zero-padded |
| Wavelet | Daubechies-2 (`db2`) |
| Decomposition | Level 3, symmetric extension |
| Features | Mean absolute coefficient magnitude (MAV) |
| Subbands | A3, D3, D2, D1 |
| Clustering | Independent k-means, k = 2 per subband |
| Random seed | 42 |
| Original split | 6,000 train / 2,000 validation / 2,001 test |

## Results

### Frozen primary evaluation

| Metric | Value |
| --- | ---: |
| Held-out accuracy | **84.26%** |
| Balanced accuracy | 84.26% |
| 95% Wilson confidence interval | 82.60–85.79% |
| Held-out samples | 2,001 |
| Repeated-split accuracy (20 stratified 80/20 splits) | 84.20% ± 0.57 percentage points |

The repeated-split standard deviation is descriptive because the test subsets overlap. See the [primary metrics](reproducibility/artifacts/primary/metrics.json) and [repeated-seed results](reproducibility/artifacts/v4/repeated_seeds/repeated_seeds.json).

| Actual / predicted | Even | Odd |
| --- | ---: | ---: |
| Even | 837 | 164 |
| Odd | 151 | 849 |

![Held-out parity scores](reproducibility/artifacts/primary/test_scores.png)

### Representation and mechanism

| Secondary experiment | Result | Evaluation |
| --- | ---: | --- |
| Original MAV-only configuration | 83.20% | Validation |
| Natural LSB masked | 48.15% | Validation |
| Right padding | 65.20% | Validation |
| A3 approximation band alone | 83.20% | Validation |
| Individual detail bands | 50.30–52.35% | Validation |
| Best relocated LSB position | 98.60% | Validation |
| Boundary-mode sensitivity | 54.45–83.20% | Validation |
| Within-bit-length retraining | 78.38–87.56% | Separate held-out splits |
| OOD range 100,001–1,000,000 | 59.69% | OOD evaluation |

The 98.60% result is a secondary validation observation, **not** a replacement for the frozen 84.26% test result.

![Validation accuracy across parity-bit positions](reproducibility/artifacts/v5/lsb_position_sweep/lsb_position_sweep.png)

The position sweep, LSB masking and subband controls indicate that access to parity information depends strongly on its location and the transformation applied to it. Cross-magnitude evaluation demonstrates limited extrapolation.

| Analysis | Artifact |
| --- | --- |
| LSB masking / right padding | [Core ablations](reproducibility/artifacts/core_ablations/) |
| Subband contribution | [CSV](reproducibility/artifacts/v4/subband_ablation/subband_ablation.csv) |
| Bit-position sensitivity | [CSV](reproducibility/artifacts/v5/lsb_position_sweep/lsb_position_sweep.csv) |
| Boundary extension | [CSV](reproducibility/artifacts/v5/boundary_modes/boundary_modes.csv) |
| Cross-magnitude generalization | [CSV](reproducibility/artifacts/v4/ood_generalization/ood_generalization.csv) |
| Within-bit-length retraining | [CSV](reproducibility/artifacts/v5/bitlength_control/bitlength_control.csv) |

## Reproduce the experiments

Use the Git tag `paper-v2` rather than the moving default branch to reproduce the manuscript. The recorded environment uses Python 3.12.13; exact dependencies are in [requirements-paper-v2.txt](requirements-paper-v2.txt).

```bash
git clone https://github.com/Ertugrulmutlu/Using-Wavelets-and-Clustering-to-Predict-Odd-or-Even-Numbers.git
cd Using-Wavelets-and-Clustering-to-Predict-Odd-or-Even-Numbers
git checkout paper-v2
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` (Linux/macOS) or `.venv\Scripts\Activate.ps1` (Windows PowerShell).

```bash
python -m pip install -r requirements-paper-v2.txt
python reproducibility/scripts/wavelet_parity_v3.py --features mean_abs --final_test --results_dir runs/primary
```

This command uses the frozen default wavelet, width, padding, dataset and seed, with the MAV-only feature explicitly selected. Compare its metrics with the committed [primary results](reproducibility/artifacts/primary/metrics.json).

For validation controls and secondary analysis commands, see the [reproducibility guide](REPRODUCIBILITY.md). The archived artifacts are preserved separately from newly generated runs.

## Repository layout

```text
.
├── main.py                         # Original legacy experiment
├── requirements.txt                # Exploratory dependencies
├── requirements-paper-v2.txt       # Recorded manuscript environment
├── REPRODUCIBILITY.md
├── CITATION.cff
└── reproducibility/
    ├── MANIFEST.txt
    ├── RUNTIME.txt
    ├── scripts/
    │   ├── wavelet_parity_v2.py     # Earlier leakage-safe experiment
    │   ├── wavelet_parity_v3.py     # Model selection and frozen evaluation
    │   ├── wavelet_parity_v4.py     # Robustness and generalization
    │   └── wavelet_parity_v5.py     # Mechanistic controls
    └── artifacts/
        ├── model_selection/
        ├── primary/
        ├── core_ablations/
        ├── v3_suite/
        ├── v4/
        └── v5/
```

The original `main.py` is retained for historical reference; it fits and evaluates on the same samples and must not be used as evidence for held-out performance. Use V3–V5 for the revised study.

## Limitations and interpretation

- An exact symbolic baseline already solves parity perfectly.
- The learned pipeline does not discover a new arithmetic rule.
- Findings are specific to the tested representations, ranges and configurations.
- Secondary experiments explain behavior; they do not establish generalization across arbitrary integer distributions.
- The primary held-out result remains fixed; secondary analyses should not be used to select a new primary configuration.

## Citation and author

**Ertuğrul Mutlu** — RWTH Aachen University, Department of Computer Engineering.

If referencing the repository, use the [citation metadata](CITATION.cff) and identify the relevant snapshot (`paper-v2`). The manuscript title is *Wavelet-Based Parity Detection Revisited: Representation Dependence, Generalization, and Mechanistic Analysis*.

No publication venue or DOI is asserted in this repository citation.
