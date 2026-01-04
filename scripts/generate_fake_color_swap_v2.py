"""
颜色替换伪造生成脚本 V2（方案D - 阶段5.1）

增强版A1：增加跨类颜色替换
- 70%：同类替换（原策略）
- 30%：跨类替换（新策略，更易检测）

总计生成2,500张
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


def load_color_semantic_groups():
    """加载颜色语义分组"""
    groups_path = PROJECT_ROOT / "data" / "color_semantic_groups.json"
    with open(groups_path, 'r') as f:
        data = json.load(f)
    
    swap_rules = {}
    for category, colors in data['swap_rules'].items():
        swap_rules[category] = [tuple(c) for c in colors]
    return swap_rules


def get_image_colors(img_array):
    """获取图像中的所有颜色"""
    h, w, c = img_array.shape
    colors = {}
    for i in range(h):
        for j in range(w):
            color = tuple(img_array[i, j])
            if color not in colors:
                colors[color] = []
            colors[color].append((i, j))
    return colors


def find_color_category(color, swap_rules):
    """找到颜色所属的类别"""
    for category, colors in swap_rules.items():
        if color in colors:
            return category
    return None


def swap_colors(img_array, swap_map):
    """执行颜色替换"""
    result = img_array.copy()
    for old_color, new_color in swap_map.items():
        mask = np.all(result == old_color, axis=2)
        result[mask] = new_color
    return result


def generate_fake_same_category(img_array, swap_rules):
    """同类颜色替换（原策略）"""
    image_colors = get_image_colors(img_array)
    
    replaceable = []
    for color in image_colors.keys():
        if color in [(0, 0, 0), (255, 255, 255)]:
            continue
        category = find_color_category(color, swap_rules)
        if category and len(swap_rules[category]) > 1:
            replaceable.append((color, category))
    
    if not replaceable:
        return None, None
    
    # 替换2-4种颜色
    n_swaps = min(random.randint(2, 4), len(replaceable))
    selected = random.sample(replaceable, n_swaps)
    
    swap_map = {}
    used_colors = set()
    
    for original, category in selected:
        available = [c for c in swap_rules[category] if c != original and c not in used_colors]
        if available:
            new_color = random.choice(available)
            swap_map[original] = new_color
            used_colors.add(new_color)
    
    if not swap_map:
        return None, None
    
    result = swap_colors(img_array, swap_map)
    return result, {'strategy': 'same_category', 'swaps': len(swap_map)}


def generate_fake_cross_category(img_array, swap_rules):
    """跨类颜色替换（新策略，更易检测）"""
    image_colors = get_image_colors(img_array)
    
    replaceable = []
    for color in image_colors.keys():
        if color in [(0, 0, 0), (255, 255, 255)]:
            continue
        category = find_color_category(color, swap_rules)
        if category:
            replaceable.append((color, category))
    
    if len(replaceable) < 2:
        return None, None
    
    # 获取所有可用颜色（排除黑白）
    all_colors = []
    for category, colors in swap_rules.items():
        all_colors.extend(colors)
    
    # 替换3-6种颜色，允许跨类
    n_swaps = min(random.randint(3, 6), len(replaceable))
    selected = random.sample(replaceable, n_swaps)
    
    swap_map = {}
    used_colors = set()
    
    for original, orig_category in selected:
        # 50%概率跨类，50%概率同类
        if random.random() < 0.5:
            # 跨类：选择其他类别的颜色
            other_categories = [c for c in swap_rules.keys() if c != orig_category]
            if other_categories:
                target_category = random.choice(other_categories)
                available = [c for c in swap_rules[target_category] if c not in used_colors]
                if available:
                    new_color = random.choice(available)
                    swap_map[original] = new_color
                    used_colors.add(new_color)
        else:
            # 同类
            available = [c for c in swap_rules[orig_category] if c != original and c not in used_colors]
            if available:
                new_color = random.choice(available)
                swap_map[original] = new_color
                used_colors.add(new_color)
    
    if len(swap_map) < 2:
        return None, None
    
    result = swap_colors(img_array, swap_map)
    return result, {'strategy': 'cross_category', 'swaps': len(swap_map)}


def generate_fake_aggressive(img_array, swap_rules):
    """激进颜色替换（替换更多颜色）"""
    image_colors = get_image_colors(img_array)
    
    replaceable = []
    for color in image_colors.keys():
        if color in [(0, 0, 0), (255, 255, 255)]:
            continue
        category = find_color_category(color, swap_rules)
        if category:
            replaceable.append((color, category))
    
    if len(replaceable) < 3:
        return generate_fake_cross_category(img_array, swap_rules)
    
    # 替换所有可替换颜色的70%
    n_swaps = max(3, int(len(replaceable) * 0.7))
    selected = random.sample(replaceable, min(n_swaps, len(replaceable)))
    
    all_colors = []
    for colors in swap_rules.values():
        all_colors.extend(colors)
    
    swap_map = {}
    used_colors = set()
    
    for original, _ in selected:
        available = [c for c in all_colors if c != original and c not in used_colors]
        if available:
            new_color = random.choice(available)
            swap_map[original] = new_color
            used_colors.add(new_color)
    
    if len(swap_map) < 2:
        return None, None
    
    result = swap_colors(img_array, swap_map)
    return result, {'strategy': 'aggressive', 'swaps': len(swap_map)}


def main():
    print("=" * 60)
    print("颜色替换伪造生成 V2（增强版跨类替换）")
    print("=" * 60)
    
    random.seed(47)
    np.random.seed(47)
    
    # 目标：2,500张
    TARGET_SAME = 1000      # 同类替换（40%）
    TARGET_CROSS = 1000     # 跨类替换（40%）
    TARGET_AGGRESSIVE = 500 # 激进替换（20%）
    TARGET_TOTAL = TARGET_SAME + TARGET_CROSS + TARGET_AGGRESSIVE
    
    swap_rules = load_color_semantic_groups()
    print(f"加载颜色语义分组:")
    for category, colors in swap_rules.items():
        print(f"  - {category}: {len(colors)}种颜色")
    
    real_dir = PROJECT_ROOT / "data" / "raw" / "real"
    output_dir = PROJECT_ROOT / "data" / "raw" / "fake_color_swap_v2"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    real_images = list(real_dir.glob("*.png"))
    print(f"\nReal图像数量: {len(real_images)}")
    
    image_pool = real_images.copy()
    random.shuffle(image_pool)
    image_pool = image_pool[:TARGET_TOTAL]
    
    strategies = (['same'] * TARGET_SAME + 
                  ['cross'] * TARGET_CROSS + 
                  ['aggressive'] * TARGET_AGGRESSIVE)
    random.shuffle(strategies)
    
    stats = {'total': 0, 'same_category': 0, 'cross_category': 0, 'aggressive': 0, 'failed': 0}
    
    print(f"\n开始生成 {TARGET_TOTAL} 张颜色替换图像...")
    print(f"  - 同类替换: {TARGET_SAME}")
    print(f"  - 跨类替换: {TARGET_CROSS}")
    print(f"  - 激进替换: {TARGET_AGGRESSIVE}")
    
    for idx, (img_path, strategy) in enumerate(tqdm(zip(image_pool, strategies), 
                                                     total=len(image_pool),
                                                     desc="生成A1 V2数据")):
        try:
            img = Image.open(img_path)
            img_array = np.array(img)
            
            if strategy == 'same':
                result, info = generate_fake_same_category(img_array, swap_rules)
            elif strategy == 'cross':
                result, info = generate_fake_cross_category(img_array, swap_rules)
            else:
                result, info = generate_fake_aggressive(img_array, swap_rules)
            
            if result is None:
                result, info = generate_fake_same_category(img_array, swap_rules)
            
            if result is None:
                stats['failed'] += 1
                continue
            
            output_name = f"fake_swap_v2_{idx:05d}.png"
            Image.fromarray(result.astype(np.uint8)).save(output_dir / output_name)
            
            stats['total'] += 1
            stats[info['strategy']] += 1
            
        except Exception as e:
            stats['failed'] += 1
    
    print("\n" + "=" * 60)
    print("生成结果")
    print("=" * 60)
    print(f"✅ 成功生成: {stats['total']} 张")
    print(f"   - 同类替换: {stats['same_category']}")
    print(f"   - 跨类替换: {stats['cross_category']}")
    print(f"   - 激进替换: {stats['aggressive']}")
    print(f"❌ 失败: {stats['failed']}")
    print(f"\n输出目录: {output_dir}")


if __name__ == "__main__":
    main()
