"""
局部像素扰动伪造生成脚本（方案D - 阶段2）

核心思路：在图像局部区域添加微小扰动
- P1：边界模糊（在颜色边界处添加过渡像素）
- P2：单像素噪点（随机改变1-3个像素）
- P3：局部区域扰动（3x3区域内轻微颜色偏移）

约束：
- 所有新颜色必须来自Real调色板
- 背景色和纯黑保持不变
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


def find_boundary_pixels(img_array):
    """找到颜色边界像素"""
    h, w, _ = img_array.shape
    boundaries = []
    
    for i in range(h):
        for j in range(w):
            current = tuple(img_array[i, j])
            # 跳过背景和纯黑
            if current in [(255, 255, 255), (0, 0, 0)]:
                continue
            
            # 检查四邻域
            neighbors = []
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < h and 0 <= nj < w:
                    neighbors.append(tuple(img_array[ni, nj]))
            
            # 如果有不同颜色的邻居，这是边界
            if any(n != current and n not in [(255, 255, 255), (0, 0, 0)] for n in neighbors):
                boundaries.append((i, j))
    
    return boundaries


def find_nearest_palette_color(color, palette):
    """找到调色板中最近的颜色"""
    color = np.array(color)
    min_dist = float('inf')
    nearest = palette[0]
    
    for p in palette:
        dist = np.sum((np.array(p) - color) ** 2)
        if dist < min_dist:
            min_dist = dist
            nearest = p
    
    return nearest


def generate_fake_p1(img_array, palette):
    """
    策略P1：边界模糊
    在颜色边界处添加过渡像素
    """
    result = img_array.copy()
    boundaries = find_boundary_pixels(img_array)
    
    if len(boundaries) < 2:
        return None, None
    
    # 随机选择1-3个边界像素进行模糊
    n_perturb = min(random.randint(1, 3), len(boundaries))
    selected = random.sample(boundaries, n_perturb)
    
    changes = []
    for i, j in selected:
        current = tuple(img_array[i, j])
        
        # 获取非背景邻居颜色
        h, w, _ = img_array.shape
        neighbor_colors = []
        for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ni, nj = i + di, j + dj
            if 0 <= ni < h and 0 <= nj < w:
                nc = tuple(img_array[ni, nj])
                if nc not in [(255, 255, 255), (0, 0, 0)] and nc != current:
                    neighbor_colors.append(nc)
        
        if neighbor_colors:
            # 混合当前颜色和邻居颜色
            neighbor = random.choice(neighbor_colors)
            mixed = tuple((np.array(current) + np.array(neighbor)) // 2)
            # 量化到调色板
            new_color = find_nearest_palette_color(mixed, palette)
            
            if new_color != current:
                result[i, j] = new_color
                changes.append(((i, j), current, new_color))
    
    if not changes:
        return None, None
    
    return result, {'strategy': 'P1', 'changes': len(changes)}


def generate_fake_p2(img_array, palette):
    """
    策略P2：单像素噪点
    随机改变1-3个非背景像素
    """
    result = img_array.copy()
    h, w, _ = img_array.shape
    
    # 找到所有非背景、非纯黑像素
    candidates = []
    for i in range(h):
        for j in range(w):
            c = tuple(img_array[i, j])
            if c not in [(255, 255, 255), (0, 0, 0)]:
                candidates.append((i, j))
    
    if len(candidates) < 1:
        return None, None
    
    # 随机选择1-3个像素
    n_perturb = min(random.randint(1, 3), len(candidates))
    selected = random.sample(candidates, n_perturb)
    
    # 可选的替换颜色（排除黑白）
    available_colors = [c for c in palette if c not in [(255, 255, 255), (0, 0, 0)]]
    
    changes = []
    for i, j in selected:
        current = tuple(img_array[i, j])
        # 选择一个不同的颜色
        new_color = random.choice(available_colors)
        while new_color == current and len(available_colors) > 1:
            new_color = random.choice(available_colors)
        
        if new_color != current:
            result[i, j] = new_color
            changes.append(((i, j), current, new_color))
    
    if not changes:
        return None, None
    
    return result, {'strategy': 'P2', 'changes': len(changes)}


def generate_fake_p3(img_array, palette):
    """
    策略P3：局部区域扰动
    在2x2或3x3区域内进行轻微颜色偏移
    """
    result = img_array.copy()
    h, w, _ = img_array.shape
    
    # 找到可以扰动的区域（非背景区域）
    valid_regions = []
    for i in range(h - 2):
        for j in range(w - 2):
            # 检查2x2区域是否有非背景像素
            region = img_array[i:i+2, j:j+2]
            non_bg = sum(1 for p in region.reshape(-1, 3) 
                        if tuple(p) not in [(255, 255, 255), (0, 0, 0)])
            if non_bg >= 2:
                valid_regions.append((i, j))
    
    if not valid_regions:
        return None, None
    
    # 随机选择1个区域
    ri, rj = random.choice(valid_regions)
    
    # 对区域内的非背景像素进行颜色偏移
    available_colors = [c for c in palette if c not in [(255, 255, 255), (0, 0, 0)]]
    
    changes = []
    for di in range(2):
        for dj in range(2):
            i, j = ri + di, rj + dj
            current = tuple(img_array[i, j])
            if current in [(255, 255, 255), (0, 0, 0)]:
                continue
            
            # 50%概率改变这个像素
            if random.random() < 0.5:
                # 选择相近的颜色
                current_arr = np.array(current)
                # 找到距离较近的颜色
                near_colors = []
                for c in available_colors:
                    dist = np.sum((np.array(c) - current_arr) ** 2)
                    if 0 < dist < 10000:  # 不太远
                        near_colors.append(c)
                
                if near_colors:
                    new_color = random.choice(near_colors)
                    result[i, j] = new_color
                    changes.append(((i, j), current, new_color))
    
    if not changes:
        return None, None
    
    return result, {'strategy': 'P3', 'changes': len(changes)}


def main():
    print("=" * 60)
    print("局部像素扰动伪造生成（方案D - 阶段2）")
    print("=" * 60)
    
    # 配置
    random.seed(43)
    np.random.seed(43)
    
    # 目标数量
    TARGET_P1 = 1000  # 边界模糊
    TARGET_P2 = 1000  # 单像素噪点
    TARGET_P3 = 500   # 局部区域扰动
    TARGET_TOTAL = TARGET_P1 + TARGET_P2 + TARGET_P3  # 2500
    
    # 加载调色板
    palette = load_palette()
    print(f"调色板颜色数: {len(palette)}")
    
    # 源目录和输出目录
    real_dir = PROJECT_ROOT / "data" / "raw" / "real"
    output_dir = PROJECT_ROOT / "data" / "raw" / "fake_pixel_perturb"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 获取所有Real图像
    real_images = list(real_dir.glob("*.png"))
    print(f"Real图像数量: {len(real_images)}")
    
    # 准备图像池
    image_pool = real_images.copy()
    random.shuffle(image_pool)
    if len(image_pool) < TARGET_TOTAL:
        while len(image_pool) < TARGET_TOTAL:
            image_pool.extend(real_images)
        random.shuffle(image_pool)
    image_pool = image_pool[:TARGET_TOTAL]
    
    # 分配策略
    strategies = ['P1'] * TARGET_P1 + ['P2'] * TARGET_P2 + ['P3'] * TARGET_P3
    random.shuffle(strategies)
    
    # 统计
    stats = {'total': 0, 'P1': 0, 'P2': 0, 'P3': 0, 'failed': 0}
    
    print(f"\n开始生成 {TARGET_TOTAL} 张像素扰动图像...")
    print(f"  - P1(边界模糊): {TARGET_P1}")
    print(f"  - P2(单像素噪点): {TARGET_P2}")
    print(f"  - P3(局部扰动): {TARGET_P3}")
    
    for idx, (img_path, strategy) in enumerate(tqdm(zip(image_pool, strategies), 
                                                     total=len(image_pool),
                                                     desc="生成像素扰动图像")):
        try:
            img = Image.open(img_path)
            img_array = np.array(img)
            
            if strategy == 'P1':
                result, info = generate_fake_p1(img_array, palette)
            elif strategy == 'P2':
                result, info = generate_fake_p2(img_array, palette)
            else:
                result, info = generate_fake_p3(img_array, palette)
            
            # 如果失败，尝试P2
            if result is None:
                result, info = generate_fake_p2(img_array, palette)
            
            if result is None:
                stats['failed'] += 1
                continue
            
            # 保存
            output_name = f"fake_perturb_{idx:05d}.png"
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
    print(f"   - P1(边界模糊): {stats['P1']}")
    print(f"   - P2(单像素噪点): {stats['P2']}")
    print(f"   - P3(局部扰动): {stats['P3']}")
    print(f"❌ 失败: {stats['failed']}")
    print(f"\n输出目录: {output_dir}")


if __name__ == "__main__":
    main()
