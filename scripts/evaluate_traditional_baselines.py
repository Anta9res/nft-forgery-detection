"""
评估传统机器学习基线 - 使用处理后的数据集
获取完整的评估指标，包括真实NFT识别率和伪造NFT识别率
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import json

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from config.config import PROJECT_ROOT as CONFIG_ROOT

# 使用raw数据目录
DATA_DIR = Path(__file__).parent.parent / 'data' / 'raw'
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def extract_features(img_path):
    """提取简单图像特征"""
    img = Image.open(img_path)
    arr = np.array(img).astype(np.float32)
    
    # 颜色直方图
    hist_r = np.histogram(arr[:,:,0], bins=32, range=(0,256))[0]
    hist_g = np.histogram(arr[:,:,1], bins=32, range=(0,256))[0]
    hist_b = np.histogram(arr[:,:,2], bins=32, range=(0,256))[0]
    
    # 空间特征
    gray = arr.mean(axis=2)
    h_diff = np.abs(np.diff(gray, axis=1)).mean()
    v_diff = np.abs(np.diff(gray, axis=0)).mean()
    
    # 颜色统计
    mean_rgb = arr.mean(axis=(0,1))
    std_rgb = arr.std(axis=(0,1))
    
    return np.concatenate([
        hist_r / (hist_r.sum() + 1e-8), 
        hist_g / (hist_g.sum() + 1e-8), 
        hist_b / (hist_b.sum() + 1e-8),
        [h_diff, v_diff], 
        mean_rgb / 255, 
        std_rgb / 255
    ])


def load_and_split_dataset():
    """加载并划分数据集"""
    real_dir = DATA_DIR / 'real'
    fake_dir = DATA_DIR / 'fake'
    
    real_files = sorted(list(real_dir.glob('*.png')))
    fake_files = sorted(list(fake_dir.glob('*.png')))
    
    print(f"Total Real: {len(real_files)}, Total Fake: {len(fake_files)}")
    
    # 设置随机种子以确保可复现
    np.random.seed(42)
    
    # 划分数据集
    n_real = len(real_files)
    n_fake = len(fake_files)
    
    # 打乱顺序
    real_indices = np.random.permutation(n_real)
    fake_indices = np.random.permutation(n_fake)
    
    # 计算划分点
    real_train_end = int(n_real * TRAIN_RATIO)
    real_val_end = int(n_real * (TRAIN_RATIO + VAL_RATIO))
    
    fake_train_end = int(n_fake * TRAIN_RATIO)
    fake_val_end = int(n_fake * (TRAIN_RATIO + VAL_RATIO))
    
    # 划分文件列表
    train_files = [real_files[i] for i in real_indices[:real_train_end]] + \
                  [fake_files[i] for i in fake_indices[:fake_train_end]]
    train_labels = [0] * real_train_end + [1] * fake_train_end
    
    test_files = [real_files[i] for i in real_indices[real_val_end:]] + \
                 [fake_files[i] for i in fake_indices[fake_val_end:]]
    test_labels = [0] * (n_real - real_val_end) + [1] * (n_fake - fake_val_end)
    
    print(f"Train: {len(train_files)} samples")
    print(f"Test: {len(test_files)} samples")
    
    # 提取训练集特征
    print("\nExtracting training features...")
    train_features = []
    for f in tqdm(train_files):
        train_features.append(extract_features(f))
    
    # 提取测试集特征
    print("\nExtracting test features...")
    test_features = []
    for f in tqdm(test_files):
        test_features.append(extract_features(f))
    
    return (np.array(train_features), np.array(train_labels),
            np.array(test_features), np.array(test_labels))


def evaluate_classifier(clf, X_test, y_test, name):
    """评估分类器并返回详细指标"""
    y_pred = clf.predict(X_test)
    
    # 整体准确率
    accuracy = accuracy_score(y_test, y_pred)
    
    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # 真实NFT识别率 (真实样本中被正确识别为真实的比例)
    real_acc = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # 伪造NFT识别率 (伪造样本中被正确识别为伪造的比例)
    fake_acc = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    # 精确率和召回率
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    results = {
        'name': name,
        'accuracy': accuracy,
        'real_acc': real_acc,
        'fake_acc': fake_acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': {
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'tp': int(tp)
        }
    }
    
    return results


def main():
    print("=" * 60)
    print("Traditional ML Baseline Evaluation")
    print("=" * 60)
    print(f"Using dataset from: {DATA_DIR}")
    
    # 加载并划分数据集
    print("\nLoading and splitting dataset...")
    X_train, y_train, X_test, y_test = load_and_split_dataset()
    
    print(f"\nTrain samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Feature dimension: {X_train.shape[1]}")
    
    # 训练分类器
    classifiers = [
        ('Logistic Regression', LogisticRegression(max_iter=1000, random_state=42)),
        ('SVM (RBF)', SVC(kernel='rbf', random_state=42, C=1.0)),
    ]
    
    results = {}
    
    print("\n" + "=" * 60)
    print("Training and Evaluation")
    print("=" * 60)
    
    for name, clf in classifiers:
        print(f"\n{name}:")
        print("  Training...")
        clf.fit(X_train, y_train)
        
        print("  Evaluating...")
        result = evaluate_classifier(clf, X_test, y_test, name)
        results[name] = result
        
        print(f"  Accuracy: {result['accuracy']*100:.1f}%")
        print(f"  Real NFT Recognition: {result['real_acc']*100:.1f}%")
        print(f"  Fake NFT Recognition: {result['fake_acc']*100:.1f}%")
        print(f"  Precision: {result['precision']*100:.1f}%")
        print(f"  Recall: {result['recall']*100:.1f}%")
        print(f"  F1-Score: {result['f1']*100:.1f}%")
    
    # 保存结果
    output_file = PROJECT_ROOT / 'results' / 'logs' / 'traditional_baseline_results.json'
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print("\n" + "=" * 60)
    print("Results Summary")
    print("=" * 60)
    print(f"\nResults saved to: {output_file}")
    
    # 打印汇总表格
    print("\nPerformance Summary:")
    print("-" * 80)
    print(f"{'Method':<25} {'Accuracy':<12} {'Real Acc':<12} {'Fake Acc':<12}")
    print("-" * 80)
    for name, result in results.items():
        print(f"{name:<25} {result['accuracy']*100:>10.1f}%  {result['real_acc']*100:>10.1f}%  {result['fake_acc']*100:>10.1f}%")
    print("-" * 80)
    
    print("\n" + "=" * 60)
    print("Evaluation completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
