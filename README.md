# Wavelet-Based Parity Detection Revisited

This repository contains the code and reproducibility artifacts for:

**Wavelet-Based Parity Detection Revisited: Representation Dependence, Generalization, and Mechanistic Analysis**

**Author:** Ertuğrul Mutlu  
**Affiliation:** RWTH Aachen University, Department of Computer Engineering  
**Revision:** September 2026

## Overview

Parity is exactly determined by the least significant bit (LSB) of an integer, so machine learning is unnecessary for solving the task.

This project instead uses parity as a controlled diagnostic for studying how a classical signal-processing representation can preserve, amplify, or suppress access to symbolic information that is already explicitly present in the input.

Integers are represented as fixed-width binary signals, transformed using the Discrete Wavelet Transform (DWT), summarized using wavelet coefficient statistics, and partitioned using k-means.

The clustering stage itself is unsupervised. However, cluster-to-parity calibration uses training labels only, so the complete classifier is not fully unsupervised.

## Primary configuration

The frozen primary model uses:

- 32-bit left-zero-padded binary representation
- Daubechies-2 (`db2`) wavelet
- level-3 DWT
- symmetric boundary extension
- mean absolute coefficient magnitude (MAV)
- independent k-means clustering per subband
- `k = 2`
- random seed 42

The primary dataset contains all integers from 0 through 10,000.

The original split contains:

- 6,000 training samples
- 2,000 validation samples
- 2,001 held-out test samples

After model selection, the frozen configuration was re-fit on the combined train and validation sets and evaluated once on the held-out test set.

## Primary result

Held-out test accuracy:

**84.26%**

95% Wilson confidence interval:

**82.60% - 85.79%**

Confusion matrix:

- TN = 837
- FP = 164
- FN = 151
- TP = 849

Across 20 stratified random 80/20 resplits, the same frozen representation obtains:

**84.20% +/- 0.57%**

## Main findings

The main contribution is explanatory rather than predictive.

Key observations include:

- masking the natural LSB reduces validation accuracy to **48.15%**
- right-padding the binary representation reduces validation accuracy to **65.20%**
- the A3 approximation band alone reaches **83.20%**
- individual detail bands remain near chance
- moving the parity-carrying bit across the 32-bit signal changes validation accuracy substantially
- one parity-bit position reaches **98.60%**
- DWT boundary handling changes validation accuracy from **54.45% to 83.20%**
- cross-magnitude extrapolation degrades substantially
- within-bit-length retraining remains approximately **78-88%**

These experiments do not support the interpretation that wavelets discover the arithmetic rule of parity.

Instead, they show that the accessibility of already-encoded symbolic information depends strongly on spatial layout, multiscale filtering, and boundary handling.

## Repository structure

    .
    |-- main.py
    |-- requirements.txt
    |-- requirements-paper-v2.txt
    |-- REPRODUCIBILITY.md
    `-- reproducibility
        |-- MANIFEST.txt
        |-- RUNTIME.txt
        |-- scripts
        |   |-- wavelet_parity_v2.py
        |   |-- wavelet_parity_v3.py
        |   |-- wavelet_parity_v4.py
        |   `-- wavelet_parity_v5.py
        `-- artifacts
            |-- model_selection
            |-- primary
            |-- core_ablations
            |-- v3_suite
            |-- v4
            `-- v5

The original `main.py` is retained as a legacy implementation of the earlier experiment.

For the revised manuscript, use the scripts and artifacts under `reproducibility/`.

## Reproducibility

Detailed instructions and experiment descriptions are available in:

**REPRODUCIBILITY.md**

The exact manuscript snapshot is identified by the Git tag:

**paper-v2**

Use that tag rather than the moving `main` branch when reproducing the manuscript.

## Environment

The recorded manuscript dependency versions are stored in:

    requirements-paper-v2.txt

Runtime information is stored in:

    reproducibility/RUNTIME.txt

Install the recorded dependencies with:

    python -m pip install -r requirements-paper-v2.txt

## Important interpretation note

Parity is directly available from the least significant bit.

This work is therefore not intended as a competitive parity classifier and does not claim that wavelets replace symbolic reasoning.

The experiment is a controlled representation study: it asks how easily a known symbolic property remains statistically recoverable after a fixed numerical transformation.

## Author

**Ertuğrul Mutlu**  
RWTH Aachen University  
Department of Computer Engineering
