"""
04_train_baselines.py
Train baseline classifiers (SVM, LR, MLP) on extracted features

Usage:
    D:\\anaconda3\\python.exe scripts/04_train_baselines.py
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
import json

from config.config import (
    FEATURES_DIR, SAVED_MODELS_DIR, LOGS_DIR,
    RANDOM_SEED
)
from models.classifiers import SVMClassifier, LogisticRegressionClassifier, MLPClassifier


def load_features(extractor_type: str = 'clip') -> dict:
    """Load pre-extracted features"""
    features_dir = FEATURES_DIR / extractor_type
    
    result = {}
    for split in ['train', 'val', 'test']:
        path = features_dir / f"{split}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Features not found: {path}\nRun 03_extract_features.py first.")
        data = np.load(path)
        result[split] = (data['features'], data['labels'])
        print(f"  Loaded {split}: {data['features'].shape}")
    
    return result


def train_svm(features: dict, extractor_type: str) -> dict:
    """Train SVM classifier"""
    print("\n" + "-" * 40)
    print("Training SVM Classifier")
    print("-" * 40)
    
    X_train, y_train = features['train']
    X_val, y_val = features['val']
    X_test, y_test = features['test']
    
    # Initialize and train
    clf = SVMClassifier(C=1.0, kernel='rbf', random_state=RANDOM_SEED)
    clf.fit(X_train, y_train)
    
    # Evaluate
    val_metrics = clf.evaluate(X_val, y_val)
    test_metrics = clf.evaluate(X_test, y_test)
    
    print(f"\nValidation metrics:")
    for k, v in val_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    print(f"\nTest metrics:")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # Save model
    save_dir = SAVED_MODELS_DIR / extractor_type
    save_dir.mkdir(parents=True, exist_ok=True)
    clf.save(save_dir / "svm_classifier.joblib")
    
    return {
        'classifier': 'SVM',
        'extractor': extractor_type,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics
    }


def train_lr(features: dict, extractor_type: str) -> dict:
    """Train Logistic Regression classifier"""
    print("\n" + "-" * 40)
    print("Training Logistic Regression Classifier")
    print("-" * 40)
    
    X_train, y_train = features['train']
    X_val, y_val = features['val']
    X_test, y_test = features['test']
    
    # Initialize and train
    clf = LogisticRegressionClassifier(C=1.0, random_state=RANDOM_SEED)
    clf.fit(X_train, y_train)
    
    # Evaluate
    val_metrics = clf.evaluate(X_val, y_val)
    test_metrics = clf.evaluate(X_test, y_test)
    
    print(f"\nValidation metrics:")
    for k, v in val_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    print(f"\nTest metrics:")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # Save model
    save_dir = SAVED_MODELS_DIR / extractor_type
    save_dir.mkdir(parents=True, exist_ok=True)
    clf.save(save_dir / "lr_classifier.joblib")
    
    return {
        'classifier': 'LogisticRegression',
        'extractor': extractor_type,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics
    }


def train_mlp(features: dict, extractor_type: str, device: str = "cuda") -> dict:
    """Train MLP classifier"""
    print("\n" + "-" * 40)
    print("Training MLP Classifier")
    print("-" * 40)
    
    X_train, y_train = features['train']
    X_val, y_val = features['val']
    X_test, y_test = features['test']
    
    input_dim = X_train.shape[1]
    
    # Initialize and train
    clf = MLPClassifier(
        input_dim=input_dim,
        hidden_dims=[256, 128],
        dropout=0.3,
        learning_rate=1e-3,
        epochs=50,
        early_stop_patience=10,
        device=device,
    )
    clf.fit(X_train, y_train, X_val, y_val)
    
    # Evaluate
    val_metrics = clf.evaluate(X_val, y_val)
    test_metrics = clf.evaluate(X_test, y_test)
    
    print(f"\nValidation metrics:")
    for k, v in val_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    print(f"\nTest metrics:")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # Save model
    save_dir = SAVED_MODELS_DIR / extractor_type
    save_dir.mkdir(parents=True, exist_ok=True)
    clf.save(save_dir / "mlp_classifier.pth")
    
    return {
        'classifier': 'MLP',
        'extractor': extractor_type,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics
    }


def main():
    print("=" * 60)
    print("NFT Forgery Detection - Baseline Training")
    print("=" * 60)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Set random seed
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    all_results = []
    
    # Train on CLIP features
    print("\n" + "=" * 60)
    print("CLIP Features")
    print("=" * 60)
    
    print("\nLoading CLIP features...")
    clip_features = load_features('clip')
    
    results = train_svm(clip_features, 'clip')
    all_results.append(results)
    
    results = train_lr(clip_features, 'clip')
    all_results.append(results)
    
    results = train_mlp(clip_features, 'clip', device)
    all_results.append(results)
    
    # Train on ResNet50 features
    print("\n" + "=" * 60)
    print("ResNet50 Features")
    print("=" * 60)
    
    print("\nLoading ResNet50 features...")
    resnet_features = load_features('resnet50')
    
    results = train_svm(resnet_features, 'resnet50')
    all_results.append(results)
    
    results = train_lr(resnet_features, 'resnet50')
    all_results.append(results)
    
    results = train_mlp(resnet_features, 'resnet50', device)
    all_results.append(results)
    
    # Summary
    print("\n" + "=" * 60)
    print("Baseline Training Summary")
    print("=" * 60)
    
    print("\n{:<12} {:<12} {:>10} {:>10} {:>10} {:>10}".format(
        "Extractor", "Classifier", "Acc", "Prec", "Recall", "F1"
    ))
    print("-" * 64)
    
    for r in all_results:
        m = r['test_metrics']
        print("{:<12} {:<12} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f}".format(
            r['extractor'], r['classifier'],
            m['accuracy'], m['precision'], m['recall'], m['f1']
        ))
    
    # Save results
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = LOGS_DIR / "baseline_results.json"
    
    # Convert numpy values to float for JSON serialization
    for r in all_results:
        for key in ['val_metrics', 'test_metrics']:
            r[key] = {k: float(v) for k, v in r[key].items()}
    
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\nResults saved to: {results_path}")
    print("=" * 60)
    print("Baseline training completed!")


if __name__ == "__main__":
    main()
