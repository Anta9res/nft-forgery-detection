"""
NFT Forgery Detection Project Configuration
"""

import os
from pathlib import Path

# ========== Path Configuration ==========
PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
REAL_DATA_DIR = RAW_DATA_DIR / "real"
FAKE_DATA_DIR = RAW_DATA_DIR / "fake"

PROCESSED_DATA_DIR = DATA_DIR / "processed"
TRAIN_DIR = PROCESSED_DATA_DIR / "train"
VAL_DIR = PROCESSED_DATA_DIR / "val"
TEST_DIR = PROCESSED_DATA_DIR / "test"

FEATURES_DIR = DATA_DIR / "features"
CLIP_FEATURES_DIR = FEATURES_DIR / "clip"
RESNET_FEATURES_DIR = FEATURES_DIR / "resnet50"

# Model paths
MODELS_DIR = PROJECT_ROOT / "models"
SAVED_MODELS_DIR = MODELS_DIR / "saved"
FATFORMER_SAVED_DIR = SAVED_MODELS_DIR / "fatformer"
CLIP_SAVED_DIR = SAVED_MODELS_DIR / "clip"
RESNET_SAVED_DIR = SAVED_MODELS_DIR / "resnet50"

# Results paths
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
LOGS_DIR = RESULTS_DIR / "logs"
REPORTS_DIR = RESULTS_DIR / "reports"

# ========== Data Configuration ==========
IMAGE_SIZE = 224
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ImageNet normalization (used by CLIP and ResNet)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# CLIP normalization
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]

# Class labels
CLASS_NAMES = ["real", "fake"]
NUM_CLASSES = 2

# ========== FatFormer Configuration ==========
FATFORMER_CONFIG = {
    "backbone": "ViT-B/16",  # Options: "ViT-B/16", "ViT-L/14"
    "batch_size": 32,
    "optimizer": "AdamW",
    "learning_rate": 1e-4,
    "weight_decay": 0.05,
    "epochs": 50,
    "early_stop_patience": 10,
    "scheduler": "cosine",
    "freeze_backbone": True,
    "adapter_hidden_dim": 64,
}

# ========== Baseline Configuration ==========
CLIP_CONFIG = {
    "model_name": "ViT-B/32",
    "feature_dim": 512,
    "freeze": True,
}

RESNET_CONFIG = {
    "model_name": "resnet50",
    "feature_dim": 2048,
    "pretrained": True,
    "freeze": True,
}

# ========== Classifier Configuration ==========
SVM_CONFIG = {
    "kernel": "rbf",
    "C_range": [0.1, 1, 10, 100],
    "gamma_range": ["scale", "auto", 0.01, 0.1],
}

LOGISTIC_REGRESSION_CONFIG = {
    "penalty": "l2",
    "max_iter": 1000,
    "C": 1.0,
}

MLP_CONFIG = {
    "hidden_layers": [512, 256],
    "activation": "relu",
    "dropout": 0.3,
    "batch_size": 64,
    "learning_rate": 1e-3,
    "epochs": 100,
    "early_stop_patience": 10,
}

# ========== Training Configuration ==========
DEVICE = "cuda"  # Will fallback to cpu if cuda not available
RANDOM_SEED = 42
NUM_WORKERS = 4

# ========== Augmentation Configuration ==========
AUGMENTATION_CONFIG = {
    "enable_train_augmentation": True,
    "random_crop": True,
    "color_jitter": {
        "brightness": 0.2,
        "contrast": 0.2,
        "saturation": 0.2,
        "hue": 0.1,
    },
    "gaussian_noise_std": 0.02,
    "jpeg_compression_quality_range": (70, 95),
    "gaussian_blur_kernel_size": 5,
    "rotation_degrees": 15,
}

# ========== Evaluation Configuration ==========
EVAL_CONFIG = {
    "metrics": ["accuracy", "precision", "recall", "f1", "roc_auc"],
    "tsne_perplexity": 30,
    "tsne_n_iter": 1000,
}


def ensure_dirs():
    """Create all necessary directories if they don't exist."""
    dirs = [
        RAW_DATA_DIR, REAL_DATA_DIR, FAKE_DATA_DIR,
        TRAIN_DIR / "real", TRAIN_DIR / "fake",
        VAL_DIR / "real", VAL_DIR / "fake",
        TEST_DIR / "real", TEST_DIR / "fake",
        CLIP_FEATURES_DIR, RESNET_FEATURES_DIR,
        FATFORMER_SAVED_DIR, CLIP_SAVED_DIR, RESNET_SAVED_DIR,
        FIGURES_DIR, LOGS_DIR, REPORTS_DIR,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    ensure_dirs()
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Models directory: {MODELS_DIR}")
    print(f"Results directory: {RESULTS_DIR}")
    print("All directories ensured.")
