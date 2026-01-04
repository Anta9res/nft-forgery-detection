"""
03_extract_features.py
Extract and save features from CLIP and ResNet50 for baseline training

Usage:
    D:\\anaconda3\\python.exe scripts/03_extract_features.py
"""

import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np
from datetime import datetime

from config.config import (
    TRAIN_DIR, VAL_DIR, TEST_DIR,
    FEATURES_DIR, IMAGE_SIZE, NUM_WORKERS,
    RANDOM_SEED
)
from utils.data_loader import get_train_val_test_loaders


def extract_clip_features():
    """Extract features using CLIP ViT-B/32"""
    from models.baselines.clip_extractor import CLIPFeatureExtractor
    
    print("=" * 60)
    print("Extracting CLIP ViT-B/32 Features")
    print("=" * 60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # Create extractor
    extractor = CLIPFeatureExtractor(model_name="ViT-B/32", device=device)
    
    # Get data loaders (use CLIP's preprocessing)
    # Note: CLIP has its own preprocessing, but our dataloader uses similar transforms
    train_loader, val_loader, test_loader = get_train_val_test_loaders(
        model_type='clip',
        batch_size=64,
        image_size=IMAGE_SIZE,
        augment=False  # No augmentation for feature extraction
    )
    
    # Extract features
    features_dir = FEATURES_DIR / "clip"
    features_dir.mkdir(parents=True, exist_ok=True)
    
    print("\nExtracting train features...")
    train_features, train_labels = extractor.extract_from_dataloader(train_loader)
    np.savez(features_dir / "train.npz", features=train_features, labels=train_labels)
    print(f"  Shape: {train_features.shape}")
    
    print("\nExtracting validation features...")
    val_features, val_labels = extractor.extract_from_dataloader(val_loader)
    np.savez(features_dir / "val.npz", features=val_features, labels=val_labels)
    print(f"  Shape: {val_features.shape}")
    
    print("\nExtracting test features...")
    test_features, test_labels = extractor.extract_from_dataloader(test_loader)
    np.savez(features_dir / "test.npz", features=test_features, labels=test_labels)
    print(f"  Shape: {test_features.shape}")
    
    print(f"\nCLIP features saved to {features_dir}")
    
    return {
        'train': (train_features, train_labels),
        'val': (val_features, val_labels),
        'test': (test_features, test_labels)
    }


def extract_resnet_features():
    """Extract features using ResNet50"""
    from models.baselines.resnet_extractor import ResNet50FeatureExtractor
    
    print("\n" + "=" * 60)
    print("Extracting ResNet50 Features")
    print("=" * 60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # Create extractor
    extractor = ResNet50FeatureExtractor(device=device)
    
    # Get data loaders (use ResNet's preprocessing - ImageNet normalization)
    train_loader, val_loader, test_loader = get_train_val_test_loaders(
        model_type='resnet',
        batch_size=64,
        image_size=IMAGE_SIZE,
        augment=False
    )
    
    # Extract features
    features_dir = FEATURES_DIR / "resnet50"
    features_dir.mkdir(parents=True, exist_ok=True)
    
    print("\nExtracting train features...")
    train_features, train_labels = extractor.extract_from_dataloader(train_loader)
    np.savez(features_dir / "train.npz", features=train_features, labels=train_labels)
    print(f"  Shape: {train_features.shape}")
    
    print("\nExtracting validation features...")
    val_features, val_labels = extractor.extract_from_dataloader(val_loader)
    np.savez(features_dir / "val.npz", features=val_features, labels=val_labels)
    print(f"  Shape: {val_features.shape}")
    
    print("\nExtracting test features...")
    test_features, test_labels = extractor.extract_from_dataloader(test_loader)
    np.savez(features_dir / "test.npz", features=test_features, labels=test_labels)
    print(f"  Shape: {test_features.shape}")
    
    print(f"\nResNet50 features saved to {features_dir}")
    
    return {
        'train': (train_features, train_labels),
        'val': (val_features, val_labels),
        'test': (test_features, test_labels)
    }


def load_features(extractor_type: str = 'clip') -> dict:
    """
    Load pre-extracted features
    
    Args:
        extractor_type: 'clip' or 'resnet50'
    
    Returns:
        Dictionary with train/val/test features and labels
    """
    features_dir = FEATURES_DIR / extractor_type
    
    result = {}
    for split in ['train', 'val', 'test']:
        data = np.load(features_dir / f"{split}.npz")
        result[split] = (data['features'], data['labels'])
        print(f"Loaded {split} features: {data['features'].shape}")
    
    return result


def main():
    print("=" * 60)
    print("NFT Forgery Detection - Feature Extraction")
    print("=" * 60)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Set random seed
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Check if features directory exists
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    
    # Extract CLIP features
    clip_features = extract_clip_features()
    
    # Extract ResNet50 features
    resnet_features = extract_resnet_features()
    
    # Summary
    print("\n" + "=" * 60)
    print("Feature Extraction Summary")
    print("=" * 60)
    print(f"CLIP features:")
    print(f"  Train: {clip_features['train'][0].shape}")
    print(f"  Val: {clip_features['val'][0].shape}")
    print(f"  Test: {clip_features['test'][0].shape}")
    print(f"\nResNet50 features:")
    print(f"  Train: {resnet_features['train'][0].shape}")
    print(f"  Val: {resnet_features['val'][0].shape}")
    print(f"  Test: {resnet_features['test'][0].shape}")
    print(f"\nFeatures saved to: {FEATURES_DIR}")
    print("=" * 60)
    print("Feature extraction completed!")


if __name__ == "__main__":
    main()
