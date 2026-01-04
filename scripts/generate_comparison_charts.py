"""
生成项目报告所需的性能对比图表
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 创建输出目录
figures_dir = PROJECT_ROOT / "figures"
figures_dir.mkdir(exist_ok=True)


def generate_comprehensive_comparison():
    """生成综合性能对比图（图2）"""
    
    # 数据准备
    methods = [
        'Traditional\nLR',
        'Traditional\nSVM',
        'CLIP+\nSVM',
        'CLIP+\nLR',
        'CLIP+\nMLP',
        'ResNet50+\nSVM',
        'ResNet50+\nLR',
        'ResNet50+\nMLP',
        'FatFormer'
    ]
    
    accuracy = [62.2, 51.1, 76.6, 77.8, 84.3, 74.3, 75.3, 77.8, 89.1]
    real_acc = [74.4, 92.6, 93.9, 83.6, 91.0, 89.8, 79.2, 85.3, 97.6]
    fake_acc = [49.9, 9.3, 59.3, 71.8, 77.5, 58.8, 71.4, 70.2, 80.6]
    
    # 创建图表
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 子图1：整体准确率
    ax1 = axes[0]
    colors = ['#FF6B6B', '#FF6B6B', '#4ECDC4', '#4ECDC4', '#4ECDC4', 
              '#95E1D3', '#95E1D3', '#95E1D3', '#FFD93D']
    bars1 = ax1.bar(range(len(methods)), accuracy, color=colors, alpha=0.8, edgecolor='black')
    ax1.set_xlabel('Method', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Overall Accuracy Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(len(methods)))
    ax1.set_xticklabels(methods, rotation=45, ha='right', fontsize=9)
    ax1.set_ylim(0, 100)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 添加数值标签
    for bar, val in zip(bars1, accuracy):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 子图2：真实NFT识别率
    ax2 = axes[1]
    real_methods = [m for m, r in zip(methods, real_acc) if r is not None]
    real_values = [r for r in real_acc if r is not None]
    real_colors = ['#4ECDC4', '#4ECDC4', '#4ECDC4', '#95E1D3', '#95E1D3', '#95E1D3', '#FFD93D']
    bars2 = ax2.bar(range(len(real_methods)), real_values, color=real_colors, alpha=0.8, edgecolor='black')
    ax2.set_xlabel('Method', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Real NFT Recognition Rate (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Real NFT Recognition Rate Comparison', fontsize=14, fontweight='bold')
    ax2.set_xticks(range(len(real_methods)))
    ax2.set_xticklabels(real_methods, rotation=45, ha='right', fontsize=9)
    ax2.set_ylim(0, 100)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, val in zip(bars2, real_values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 子图3：伪造NFT识别率
    ax3 = axes[2]
    fake_methods = [m for m, f in zip(methods, fake_acc) if f is not None]
    fake_values = [f for f in fake_acc if f is not None]
    fake_colors = ['#FF6B6B', '#4ECDC4', '#4ECDC4', '#4ECDC4', 
                   '#95E1D3', '#95E1D3', '#95E1D3', '#FFD93D']
    bars3 = ax3.bar(range(len(fake_methods)), fake_values, color=fake_colors, alpha=0.8, edgecolor='black')
    ax3.set_xlabel('Method', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Fake NFT Recognition Rate (%)', fontsize=12, fontweight='bold')
    ax3.set_title('Fake NFT Recognition Rate Comparison', fontsize=14, fontweight='bold')
    ax3.set_xticks(range(len(fake_methods)))
    ax3.set_xticklabels(fake_methods, rotation=45, ha='right', fontsize=9)
    ax3.set_ylim(0, 100)
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, val in zip(bars3, fake_values):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#FF6B6B', edgecolor='black', label='Traditional ML'),
        Patch(facecolor='#4ECDC4', edgecolor='black', label='CLIP Baseline'),
        Patch(facecolor='#95E1D3', edgecolor='black', label='ResNet50 Baseline'),
        Patch(facecolor='#FFD93D', edgecolor='black', label='FatFormer')
    ]
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 0.98), 
               ncol=4, fontsize=11, frameon=True, fancybox=True, shadow=True)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    output_path = figures_dir / "figure2_performance_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def generate_deep_baseline_comparison():
    """生成深度学习基线详细对比图（图3）"""
    
    # 数据准备
    extractors = ['CLIP', 'ResNet50']
    classifiers = ['SVM', 'LR', 'MLP']
    
    # CLIP数据
    clip_acc = [76.6, 77.8, 84.3]
    clip_real = [93.9, 83.6, 91.0]
    clip_fake = [59.3, 71.8, 77.5]
    
    # ResNet50数据
    resnet_acc = [74.3, 75.3, 77.8]
    resnet_real = [89.8, 79.2, 85.3]
    resnet_fake = [58.8, 71.4, 70.2]
    
    # 创建图表
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    x = np.arange(len(classifiers))
    width = 0.35
    
    # 子图1：准确率对比
    ax1 = axes[0]
    bars1 = ax1.bar(x - width/2, clip_acc, width, label='CLIP (512-dim)', 
                    color='#4ECDC4', alpha=0.8, edgecolor='black')
    bars2 = ax1.bar(x + width/2, resnet_acc, width, label='ResNet50 (2048-dim)', 
                    color='#95E1D3', alpha=0.8, edgecolor='black')
    ax1.set_xlabel('Classifier', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Overall Accuracy by Feature Extractor', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(classifiers, fontsize=11)
    ax1.set_ylim(0, 100)
    ax1.legend(fontsize=10, loc='lower right')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 子图2：真实NFT识别率对比
    ax2 = axes[1]
    bars3 = ax2.bar(x - width/2, clip_real, width, label='CLIP', 
                    color='#4ECDC4', alpha=0.8, edgecolor='black')
    bars4 = ax2.bar(x + width/2, resnet_real, width, label='ResNet50', 
                    color='#95E1D3', alpha=0.8, edgecolor='black')
    ax2.set_xlabel('Classifier', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Real NFT Recognition Rate (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Real NFT Recognition by Feature Extractor', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(classifiers, fontsize=11)
    ax2.set_ylim(0, 100)
    ax2.legend(fontsize=10, loc='lower right')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bars in [bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 子图3：伪造NFT识别率对比
    ax3 = axes[2]
    bars5 = ax3.bar(x - width/2, clip_fake, width, label='CLIP', 
                    color='#4ECDC4', alpha=0.8, edgecolor='black')
    bars6 = ax3.bar(x + width/2, resnet_fake, width, label='ResNet50', 
                    color='#95E1D3', alpha=0.8, edgecolor='black')
    ax3.set_xlabel('Classifier', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Fake NFT Recognition Rate (%)', fontsize=12, fontweight='bold')
    ax3.set_title('Fake NFT Recognition by Feature Extractor', fontsize=14, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(classifiers, fontsize=11)
    ax3.set_ylim(0, 100)
    ax3.legend(fontsize=10, loc='lower right')
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bars in [bars5, bars6]:
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    
    output_path = figures_dir / "figure3_baseline_deep.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def generate_traditional_baseline_comparison():
    """生成传统机器学习基线对比图（补充）"""
    
    methods = ['Logistic Regression', 'SVM']
    accuracy = [62.2, 51.1]
    real_acc = [74.4, 92.6]
    fake_acc = [49.9, 9.3]
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 子图1：准确率
    ax1 = axes[0]
    bars1 = ax1.bar(methods, accuracy, color=['#FF6B6B', '#FF8787'], 
                    alpha=0.8, edgecolor='black', width=0.6)
    ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Traditional ML Baseline - Overall Accuracy', fontsize=14, fontweight='bold')
    ax1.set_ylim(0, 100)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, val in zip(bars1, accuracy):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 子图2：真实和伪造识别率
    ax2 = axes[1]
    x = np.arange(len(methods))
    width = 0.35
    bars2 = ax2.bar(x - width/2, real_acc, width, label='Real NFT', 
                    color='#4ECDC4', alpha=0.8, edgecolor='black')
    bars3 = ax2.bar(x + width/2, fake_acc, width, label='Fake NFT', 
                    color='#FF6B6B', alpha=0.8, edgecolor='black')
    ax2.set_ylabel('Recognition Rate (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Traditional ML Baseline - Recognition Rates', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, fontsize=11)
    ax2.set_ylim(0, 100)
    ax2.legend(fontsize=10)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bars in [bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 2,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    
    output_path = figures_dir / "figure3_baseline_traditional.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def main():
    print("=" * 60)
    print("Generating Performance Comparison Charts")
    print("=" * 60)
    
    print("\n1. Generating comprehensive comparison chart (Figure 2)...")
    generate_comprehensive_comparison()
    
    print("\n2. Generating deep learning baseline comparison (Figure 3)...")
    generate_deep_baseline_comparison()
    
    print("\n3. Generating traditional baseline comparison (Supplementary)...")
    generate_traditional_baseline_comparison()
    
    print("\n" + "=" * 60)
    print("All charts generated successfully!")
    print(f"Output directory: {figures_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
