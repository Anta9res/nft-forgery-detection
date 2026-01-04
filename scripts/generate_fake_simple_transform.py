"""
简单变换伪造生成脚本（方案D - 阶段4）

核心思路：对图像进行简单的几何变换
- T1：水平翻转
- T2：轻微旋转（90度整数倍）
- T3：局部区域翻转（选择一个小区域进行翻转）

约束：
- 保持24x24尺寸
- 保持调色板不变
"""

import sys
from pathlib import Path
import json
import numpy as np
from PIL import Image
from tqdm import tqdm
import random

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))


def generate_fake_t1(img_array):
    """
    策略T1：水平翻转
    """
    result = np.fliplr(img_array)
    return result, {'strategy': 'T1', 'transform': 'horizontal_flip'}


def generate_fake_t2(img_array):
    """
    策略T2：90度旋转
    """
    # 随机选择旋转角度（90, 180, 270）
    k = random.choice([1, 2, 3])
    result = np.rot90(img_array, k=k)
    return result, {'strategy': 'T2', 'rotation': k * 90}


def generate_fake_t3(img_array):
    """
    策略T3：局部区域翻转
    选择一个8x8的区域进行水平或垂直翻转
    """
    result = img_array.copy()
    h, w, _ = result.shape
    
    # 随机选择区域起点
    region_size = 8
    max_i = h - region_size
    max_j = w - region_size
    
    if max_i <= 0 or max_j <= 0:
        return None, None
    
    ri = random.randint(0, max_i)
    rj = random.randint(0, max_j)
    
    # 随机选择翻转类型
    flip_type = random.choice(['horizontal', 'vertical'])
    
    region = result[ri:ri+region_size, rj:rj+region_size].copy()
    
    if flip_type == 'horizontal':
        result[ri:ri+region_size, rj:rj+region_size] = np.fliplr(region)
    else:
        result[ri:ri+region_size, rj:rj+region_size] = np.flipud(region)
    
    return result, {'strategy': 'T3', 'region': (ri, rj), 'flip': flip_type}


def main():
    print("=" * 60)
    print("简单变换伪造生成（方案D - 阶段4）")
    print("=" * 60)
    
    # 配置
    random.seed(45)
    np.random.seed(45)
    
    # 目标数量
    TARGET_T1 = 500   # 水平翻转
    TARGET_T2 = 500   # 旋转
    TARGET_T3 = 500   # 局部翻转
    TARGET_TOTAL = TARGET_T1 + TARGET_T2 + TARGET_T3  # 1500
    
    # 源目录和输出目录
    real_dir = PROJECT_ROOT / "data" / "raw" / "real"
    output_dir = PROJECT_ROOT / "data" / "raw" / "fake_simple_transform"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 获取所有Real图像
    real_images = list(real_dir.glob("*.png"))
    print(f"Real图像数量: {len(real_images)}")
    
    # 准备图像池
    image_pool = real_images.copy()
    random.shuffle(image_pool)
    image_pool = image_pool[:TARGET_TOTAL]
    
    # 分配策略
    strategies = ['T1'] * TARGET_T1 + ['T2'] * TARGET_T2 + ['T3'] * TARGET_T3
    random.shuffle(strategies)
    
    # 统计
    stats = {'total': 0, 'T1': 0, 'T2': 0, 'T3': 0, 'failed': 0}
    
    print(f"\n开始生成 {TARGET_TOTAL} 张简单变换图像...")
    print(f"  - T1(水平翻转): {TARGET_T1}")
    print(f"  - T2(旋转): {TARGET_T2}")
    print(f"  - T3(局部翻转): {TARGET_T3}")
    
    for idx, (img_path, strategy) in enumerate(tqdm(zip(image_pool, strategies), 
                                                     total=len(image_pool),
                                                     desc="生成简单变换图像")):
        try:
            img = Image.open(img_path)
            img_array = np.array(img)
            
            if strategy == 'T1':
                result, info = generate_fake_t1(img_array)
            elif strategy == 'T2':
                result, info = generate_fake_t2(img_array)
            else:
                result, info = generate_fake_t3(img_array)
            
            if result is None:
                result, info = generate_fake_t1(img_array)
            
            # 保存
            output_name = f"fake_transform_{idx:05d}.png"
            Image.fromarray(result.astype(np.uint8)).save(output_dir / output_name)
            
            actual_strategy = info['strategy']
            stats['total'] += 1
            stats[actual_strategy] += 1
            
        except Exception as e:
            stats['failed'] += 1
    
    # 打印结果
    print("\n" + "=" * 60)
    print("生成结果")
    print("=" * 60)
    print(f"✅ 成功生成: {stats['total']} 张")
    print(f"   - T1(水平翻转): {stats['T1']}")
    print(f"   - T2(旋转): {stats['T2']}")
    print(f"   - T3(局部翻转): {stats['T3']}")
    print(f"❌ 失败: {stats['failed']}")
    print(f"\n输出目录: {output_dir}")


if __name__ == "__main__":
    main()
