# Reproducibility Guide

This document describes the reproducibility bundle associated with the September 2026 revision of:

**Wavelet-Based Parity Detection Revisited: Representation Dependence, Generalization, and Mechanistic Analysis**

## Frozen primary configuration

The primary model is fixed to:

- signal width: 32 bits
- padding: left-zero padding
- wavelet: db2
- decomposition level: 3
- boundary mode: symmetric
- feature: mean absolute coefficient magnitude (MAV)
- k-means clusters per subband: 2
- random state: 42

The primary dataset contains integers from 0 through 10,000.

The primary split contains:

- 6,000 training samples
- 2,000 validation samples
- 2,001 held-out test samples

After configuration selection, the final clustering models and training-label calibration values are re-fit using the combined train and validation sets before the single held-out test evaluation.

## Frozen primary result

The held-out primary result is:

- N = 2,001
- accuracy = 84.26%
- balanced accuracy = 84.26%
- 95% Wilson CI = 82.60% - 85.79%
- TN = 837
- FP = 164
- FN = 151
- TP = 849

The held-out primary test set is not used for secondary model selection.

## Scripts

### wavelet_parity_v2.py

Earlier leakage-safe experimental implementation.

### wavelet_parity_v3.py

Primary model-selection and frozen evaluation pipeline.

This script is also used for the clean MAV-only representation ablations.

### wavelet_parity_v4.py

Secondary robustness and generalization analyses:

- repeated random splits
- learning curve
- cross-magnitude out-of-distribution evaluation
- subband ablation

### wavelet_parity_v5.py

Secondary mechanistic analyses:

- LSB-position sweep
- spatial reordering
- boundary-mode sensitivity
- k-means cluster-count sensitivity
- bit-length-controlled experiments
- coarse-representation controls

## Artifact directories

### artifacts/primary

Contains the frozen primary split, validation outputs, held-out test predictions, metrics, and figures.

### artifacts/model_selection

Contains validation-stage experiments used to compare:

- wavelet family
- decomposition depth
- binary signal width

### artifacts/core_ablations

Contains the clean MAV-only controlled ablations.

LSB-masked configuration:

- validation accuracy = 48.15%
- same validation split as the primary model-selection experiment

Right-padding configuration:

- validation accuracy = 65.20%
- same validation split as the primary model-selection experiment

### artifacts/v3_suite

Contains the broader V3 validation ablation suite.

### artifacts/v4

Contains:

- repeated-seed robustness
- learning curve
- cross-magnitude OOD evaluation
- subband ablation

### artifacts/v5

Contains:

- bit-length controls
- boundary-mode sensitivity
- k sensitivity
- LSB-position sweep
- spatial reordering
- coarse-representation controls

## Repeated-split robustness

Across 20 stratified 80/20 splits with random seeds 0 through 19, the frozen representation obtains:

**84.20% +/- 0.57% test accuracy**

The split-specific test subsets overlap, so the standard deviation is descriptive rather than an estimate based on independent datasets.

## Bit-length-controlled experiment

Separate models are trained and evaluated within 10-, 12-, 14-, 16-, 18-, and 20-bit magnitude bands.

For the smaller bands, the available integers are used directly.

For the 18-bit and 20-bit bands, computation is capped at a reproducibly sampled, parity-stratified set of 50,000 integers per band.

Each sampled band is subsequently split 80/20 into train and test sets, producing 10,000 test samples for the 18-bit and 20-bit experiments.

## Primary versus secondary experiments

The 84.26% held-out test result is the frozen primary result.

V4 and V5 experiments are secondary robustness and mechanistic analyses.

They are intended to explain the behavior and limitations of the representation and do not replace the primary held-out evaluation.

## Environment

Recorded dependency versions are stored in:

    requirements-paper-v2.txt

Recorded runtime metadata is stored in:

    reproducibility/RUNTIME.txt

Install the recorded dependencies with:

    python -m pip install -r requirements-paper-v2.txt

## Release identifier

The manuscript reproducibility snapshot is identified by the Git tag:

**paper-v2**

Use `paper-v2` rather than the moving default branch when reproducing the September 2026 manuscript revision.
