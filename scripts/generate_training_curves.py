"""
生成训练过程曲线图
根据training.log生成准确率和损失曲线
"""

import matplotlib.pyplot as plt
import matplotlib
import numpy as np

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# 训练数据（从training.log提取）
epochs = list(range(1, 16))
train_acc = [61.36, 71.34, 77.89, 79.93, 82.26, 83.14, 83.76, 84.56, 85.06, 85.70, 85.57, 86.23, 86.53, 86.46, 86.57]
val_acc = [67.60, 78.21, 80.96, 82.97, 85.44, 86.01, 86.61, 86.91, 87.78, 87.99, 87.55, 88.12, 87.95, 88.39, 88.45]

# 创建图表
fig, ax = plt.subplots(1, 1, figsize=(10, 6))

# 绘制准确率曲线
ax.plot(epochs, train_acc, 'o-', color='#2E86DE', linewidth=2.5, 
        markersize=8, label='Training Accuracy', markerfacecolor='white', 
        markeredgewidth=2, markeredgecolor='#2E86DE')
ax.plot(epochs, val_acc, 's-', color='#EE5A6F', linewidth=2.5, 
        markersize=8, label='Validation Accuracy', markerfacecolor='white',
        markeredgewidth=2, markeredgecolor='#EE5A6F')

# 设置标题和标签
ax.set_xlabel('Epoch', fontsize=14, fontweight='bold')
ax.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
ax.set_title('FatFormer Training Progress', fontsize=16, fontweight='bold', pad=20)

# 设置网格
ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
ax.set_axisbelow(True)

# 设置坐标轴范围
ax.set_xlim(0.5, 15.5)
ax.set_ylim(55, 92)

# 设置刻度
ax.set_xticks(epochs)
ax.set_yticks(range(55, 95, 5))

# 图例
ax.legend(loc='lower right', fontsize=12, framealpha=0.9, 
         edgecolor='black', fancybox=True)

# 标注关键点
# 第1轮
ax.annotate('Epoch 1\n61.36%', xy=(1, train_acc[0]), xytext=(1.5, 58),
           fontsize=9, ha='left',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='#2E86DE', alpha=0.2),
           arrowprops=dict(arrowstyle='->', color='#2E86DE', lw=1.5))

# 第5轮（快速收敛期结束）
ax.annotate('Epoch 5\n85.44%', xy=(5, val_acc[4]), xytext=(6, 83),
           fontsize=9, ha='left',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='#EE5A6F', alpha=0.2),
           arrowprops=dict(arrowstyle='->', color='#EE5A6F', lw=1.5))

# 第15轮（最佳性能）
ax.annotate('Best: 88.45%', xy=(15, val_acc[14]), xytext=(13, 90),
           fontsize=10, ha='center', fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.4', facecolor='#EE5A6F', alpha=0.3),
           arrowprops=dict(arrowstyle='->', color='#EE5A6F', lw=2))

# 调整布局
plt.tight_layout()

# 保存图片
output_path = 'results/figures/figure1_training_curve.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✓ Training curve saved to {output_path}")

# 显示图表
plt.show()

# 打印统计信息
print("\n" + "="*60)
print("Training Statistics Summary")
print("="*60)
print(f"Initial Performance (Epoch 1):")
print(f"  Train Acc: {train_acc[0]:.2f}%")
print(f"  Val Acc: {val_acc[0]:.2f}%")
print(f"\nFinal Performance (Epoch 15):")
print(f"  Train Acc: {train_acc[-1]:.2f}%")
print(f"  Val Acc: {val_acc[-1]:.2f}%")
print(f"\nImprovement:")
print(f"  Train Acc: +{train_acc[-1] - train_acc[0]:.2f}%")
print(f"  Val Acc: +{val_acc[-1] - val_acc[0]:.2f}%")
print(f"\nBest Validation Accuracy: {max(val_acc):.2f}% (Epoch {val_acc.index(max(val_acc)) + 1})")
print(f"Overfitting Gap: {train_acc[-1] - val_acc[-1]:.2f}%")
print("="*60)
