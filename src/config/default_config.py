import os
import torch

# ===============================================================
# GLOBAL CONFIGURATION
# ===============================================================
GLOBAL_CONFIG = {
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",

    # Dataset Selection
    "DATASET_NAME": "pets",   # "pets" | "cub200" | "food101"
    "DATA_ROOT": "./data",

    # Results Container
    "RESULTS_DIR": "./ARCHS_results_multiconfig_pets",
    "JSON_PATH": "./ARCHS_results_multiconfig_pets/all_experiments.json",

    # Training Params
    "BATCH_SIZE": 32,
    "EPOCHS": 20,
    "LR": 1e-3,
    "WEIGHT_DECAY": 1e-4,
    "SEEDS": [0],

    # Energy Hyperparams
    "LAMBDA": 1e-3,
    "GAMMA": 1e-3,
    "TEMP": 1.0,

    # Architectures to benchmark (torchvision-native)
    "ARCHS": [
        "resnet50",
        "convnext_tiny",
        "efficientnet_v2_s",
    ],
}

SIZES = [224, 256, 448]
PATCHES = [1, 2]

EXPERIMENTS = [
    {"arch": a, "input_size": s, "patch_size": p}
    for a in GLOBAL_CONFIG["ARCHS"]
    for s in SIZES
    for p in PATCHES
]

os.makedirs(GLOBAL_CONFIG["RESULTS_DIR"], exist_ok=True)
