# Energy Mask Bench (Frozen Backbones)

Benchmark an **energy-based spatial masking layer** on top of **frozen
torchvision backbones** (ResNet / ConvNeXt / EfficientNetV2) for image
classification, with:

-   Baseline vs Energy-masked training\
-   Mask distribution analysis\
-   Robustness under granular patch deletion (energy-ranked vs random)\
-   Rich qualitative visualizations and failure-mode analysis

------------------------------------------------------------------------

## Features

### Datasets

-   **Oxford-IIIT Pets** (`pets`)
-   **CUB-200-2011** (`cub200`) -- automatic download and split
    preparation
-   **Food-101** (`food101`)

### Backbones

-   resnet50\
-   convnext_tiny\
-   efficientnet_v2_s

### Analyses Produced

-   Histogram of keep probabilities\
-   Robustness curves (energy vs random deletion)\
-   Visual panels (input / mask / faded)\
-   Examples where Energy succeeds and baseline fails\
-   Structured failure buckets

------------------------------------------------------------------------

## Installation

### 1. Virtual Environment

``` bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate       # Windows
```

### 2. Dependencies

``` bash
pip install -r requirements.txt
```

> For GPU support install PyTorch matching your CUDA version from
> https://pytorch.org

------------------------------------------------------------------------

## Run

``` bash
python -m src.main
```

Results will appear in the directory defined in\
`src/config/default_config.py` → RESULTS_DIR

------------------------------------------------------------------------

## Configuration

Main options are in:

`src/config/default_config.py`

-   DATASET_NAME: pets \| cub200 \| food101\
-   ARCHS: list of torchvision backbones\
-   SIZES: input resolutions\
-   PATCHES: patch sizes\
-   LAMBDA / GAMMA / TEMP: energy hyper-parameters

------------------------------------------------------------------------

## Outputs

Each experiment folder contains:

-   mask_dist.png\
-   robustness_curve.png\
-   sample\_\*.png\
-   improvements/\
-   failures/

Global summary:

-   all_experiments.json

------------------------------------------------------------------------

## Research Notes

-   Backbones are **frozen**
-   Only classifier head (+ energy layer) are trained
-   Runs auto-skip incompatible patch sizes
-   Deterministic seeding available
