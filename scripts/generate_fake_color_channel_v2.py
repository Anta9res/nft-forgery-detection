"""
颜色通道操作伪造生成脚本 V2（方案D - 阶段5.1）

新增3,070张A4数据，使A4总数达到5,000张
使用新随机种子(seed=46)避免重复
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


def load_palette():
    """加载Real调色板"""
    with open(PROJECT_ROOT / 'data' / 'real_palette.json') as f:
        data = json.load(f)
    return [tuple(c) for c in data['palette']]


def quantize_to_palette(img_array, palette):
    """将图像量化到调色板"""
    h, w, _ = img_array.shape
    result = np.zeros_like(img_array)
    palette_array = np.array(palette)
    
    for i in range(h):
        for j in range(w):
            pixel = img_array[i, j]
            if tuple(pixel) in [(255, 255, 255), (0, 0, 0)]:
                result[i, j] = pixel
            else:
                dists = np.sum((palette_array - pixel) ** 2, axis=1)
                result[i, j] = palette_array[np.argmin(dists)]
    return result


def generate_fake_c1(img_array, palette):
    """策略C1：通道轻微偏移"""
    result = img_array.copy().astype(np.int32)
    channel = random.randint(0, 2)
    offset = random.choice([-25, -20, -15, 15, 20, 25])  # 增大偏移量
    
    for i in range(result.shape[0]):
        for j in range(result.shape[1]):
            if tuple(img_array[i, j]) not in [(255, 255, 255), (0, 0, 0)]:
                result[i, j, channel] = np.clip(result[i, j, channel] + offset, 0, 255)
    
    result = quantize_to_palette(result.astype(np.uint8), palette)
    if np.array_equal(result, img_array):
        return None, None
    return result, {'strategy': 'C1', 'channel': channel, 'offset': offset}


def generate_fake_c2(img_array, palette):
    """策略C2：通道交换"""
    result = img_array.copy()
    h, w, _ = result.shape
    swap_pair = random.choice([(0, 1), (0, 2), (1, 2)])
    
    changes = 0
    for i in range(h):
        for j in range(w):
            if tuple(img_array[i, j]) not in [(255, 255, 255), (0, 0, 0)]:
                if random.random() < 0.4:  # 提高交换概率
                    c1, c2 = swap_pair
                    result[i, j, c1], result[i, j, c2] = result[i, j, c2], result[i, j, c1]
                    changes += 1
    
    if changes == 0:
        return None, None
    result = quantize_to_palette(result, palette)
    return result, {'strategy': 'C2', 'swap_pair': swap_pair, 'changes': changes}


def generate_fake_c3(img_array, palette):
    """策略C3：双通道偏移（新增）"""
    result = img_array.copy().astype(np.int32)
    channels = random.sample([0, 1, 2], 2)
    offsets = [random.choice([-20, -15, 15, 20]) for _ in range(2)]
    
    for i in range(result.shape[0]):
        for j in range(result.shape[1]):
            if tuple(img_array[i, j]) not in [(255, 255, 255), (0, 0, 0)]:
                for ch, off in zip(channels, offsets):
                    result[i, j, ch] = np.clip(result[i, j, ch] + off, 0, 255)
    
    result = quantize_to_palette(result.astype(np.uint8), palette)
    if np.array_equal(result, img_array):
        return None, None
    return result, {'strategy': 'C3', 'channels': channels, 'offsets': offsets}


def main():
    print("=" * 60)
    print("颜色通道操作伪造生成 V2（新增3,070张）")
    print("=" * 60)
    
    # 使用新随机种子
    random.seed(46)
    np.random.seed(46)
    
    TARGET_TOTAL = 3070
    TARGET_C1 = 1200
    TARGET_C2 = 1000
    TARGET_C3 = 870
    
    palette = load_palette()
    print(f"调色板颜色数: {len(palette)}")
    
    real_dir = PROJECT_ROOT / "data" / "raw" / "real"
    output_dir = PROJECT_ROOT / "data" / "raw" / "fake_color_channel_v2"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    real_images = list(real_dir.glob("*.png"))
    print(f"Real图像数量: {len(real_images)}")
    
    # 准备图像池（打乱顺序，避免与v1重复）
    image_pool = real_images.copy()
    random.shuffle(image_pool)
    image_pool = image_pool[:TARGET_TOTAL]
    
    strategies = ['C1'] * TARGET_C1 + ['C2'] * TARGET_C2 + ['C3'] * TARGET_C3
    random.shuffle(strategies)
    
    stats = {'total': 0, 'C1': 0, 'C2': 0, 'C3': 0, 'failed': 0}
    
    print(f"\n开始生成 {TARGET_TOTAL} 张颜色通道操作图像...")
    print(f"  - C1(单通道偏移): {TARGET_C1}")
    print(f"  - C2(通道交换): {TARGET_C2}")
    print(f"  - C3(双通道偏移): {TARGET_C3}")
    
    for idx, (img_path, strategy) in enumerate(tqdm(zip(image_pool, strategies), 
                                                     total=len(image_pool),
                                                     desc="生成A4数据")):
        try:
            img = Image.open(img_path)
            img_array = np.array(img)
            
            if strategy == 'C1':
                result, info = generate_fake_c1(img_array, palette)
            elif strategy == 'C2':
                result, info = generate_fake_c2(img_array, palette)
            else:
                result, info = generate_fake_c3(img_array, palette)
            
            if result is None:
                result, info = generate_fake_c1(img_array, palette)
            
            if result is None:
                stats['failed'] += 1
                continue
            
            output_name = f"fake_channel_v2_{idx:05d}.png"
            Image.fromarray(result.astype(np.uint8)).save(output_dir / output_name)
            
            stats['total'] += 1
            stats[info['strategy']] += 1
            
        except Exception as e:
            stats['failed'] += 1
    
    print("\n" + "=" * 60)
    print("生成结果")
    print("=" * 60)
    print(f"✅ 成功生成: {stats['total']} 张")
    print(f"   - C1(单通道偏移): {stats['C1']}")
    print(f"   - C2(通道交换): {stats['C2']}")
    print(f"   - C3(双通道偏移): {stats['C3']}")
    print(f"❌ 失败: {stats['failed']}")
    print(f"\n输出目录: {output_dir}")


if __name__ == "__main__":
    main()
