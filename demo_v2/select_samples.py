"""
选择代表性的测试样本用于Demo展示
"""
import os
import shutil
import random
from pathlib import Path
import json

# 设置随机种子
random.seed(42)

# 路径配置
test_real_dir = Path(r"c:\Users\LENOVO\Desktop\CV\Project\gpu_workplace\data\processed\test\real")
test_fake_dir = Path(r"c:\Users\LENOVO\Desktop\CV\Project\gpu_workplace\data\processed\test\fake")
sample_dir = Path(r"c:\Users\LENOVO\Desktop\CV\Project\demo_v2\sample_images")

# 创建输出目录
sample_dir.mkdir(parents=True, exist_ok=True)

# 获取所有图片
real_images = sorted(list(test_real_dir.glob("*.png")))
fake_images = sorted(list(test_fake_dir.glob("*.png")))

print(f"找到 {len(real_images)} 张真实图片")
print(f"找到 {len(fake_images)} 张伪造图片")

# 选择样本
# 2张真实NFT
selected_real = random.sample(real_images, 2)

# 4张伪造NFT（从不同类型中选择）
# 由于我们不知道具体的伪造类型标签，随机选择4张
selected_fake = random.sample(fake_images, 4)

# 复制文件并重命名
labels = {}

for i, img_path in enumerate(selected_real):
    dst_name = f"real_{i+1:03d}.png"
    dst_path = sample_dir / dst_name
    shutil.copy2(img_path, dst_path)
    labels[dst_name] = {"label": "real", "source": img_path.name}
    print(f"复制: {img_path.name} -> {dst_name}")

for i, img_path in enumerate(selected_fake):
    dst_name = f"fake_{i+1:03d}.png"
    dst_path = sample_dir / dst_name
    shutil.copy2(img_path, dst_path)
    labels[dst_name] = {"label": "fake", "source": img_path.name}
    print(f"复制: {img_path.name} -> {dst_name}")

# 保存标签信息
labels_file = sample_dir / "labels.json"
with open(labels_file, 'w', encoding='utf-8') as f:
    json.dump(labels, f, indent=2, ensure_ascii=False)

print(f"\n标签信息已保存到: {labels_file}")
print(f"总共选择了 {len(labels)} 张样本图片")
