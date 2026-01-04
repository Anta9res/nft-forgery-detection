# NFT伪造图像检测项目

## 项目简介

本项目研究基于深度学习的NFT数字艺术品伪造检测方法。采用**FatFormer (CVPR 2024)** 作为主要检测模型，结合频域分析和空间域特征提取技术，实现对伪造NFT的自动识别。

**主要成果：**
- 测试准确率：**89.10%**
- 真实NFT识别率：**97.59%**
- 伪造NFT识别率：**80.60%**
- 相比传统基线提升：**26.9个百分点**

## 数据集说明

### 真实NFT数据集

**基本信息：**
- **来源**：CryptoPunks官方图像集
- **总数量**：10,000张
- **图像规格**：24×24像素，RGB格式
- **色彩特征**：219种离散调色板颜色（像素艺术风格）
- **文件格式**：PNG
- **下载链接**：[Kaggle CryptoPunks Dataset](https://www.kaggle.com/datasets/tunguz/cryptopunks)

**数据集特点：**
- CryptoPunks是以太坊区块链上最早的NFT项目之一（2017年发布）
- 每个Punk都是独一无二的24×24像素艺术品
- 包含人类、僵尸、猿猴、外星人等不同类型角色
- 具有帽子、眼镜、胡须等各种配饰属性
- 色彩使用严格的调色板，具有明显的像素艺术风格

**数据质量：**
- 官方原始图像，无压缩损失
- 色彩分布符合像素艺术规范
- 无重复图像，每张都独特

### 伪造NFT数据集

**生成策略：**

本项目采用**基于真实图像变换**的伪造数据生成方法，而非使用GAN生成。这一设计基于以下考虑：
1. 避免GAN生成图像的固有可检测性（如频谱特征异常）
2. 模拟真实场景中的伪造手段（如色彩篡改、局部修改）
3. 确保伪造数据与真实数据在统计分布上更接近

**总数量**：9,961张

**四种伪造类型详解：**

#### 1. 颜色通道操作（4,961张）
- **方法**：对RGB三个颜色通道进行独立操作
- **具体操作**：
  - 通道重排列（R↔G, R↔B, G↔B）
  - 通道值缩放（0.8-1.2倍）
  - 通道偏移（±10-30）
- **伪造特征**：色彩偏移，但保持整体结构
- **检测难度**：中等

#### 2. 跨类颜色替换（2,500张）
- **方法**：将特定颜色替换为同类型的其他颜色
- **具体操作**：
  - 识别图像中的主要颜色类别（肤色、头发、背景等）
  - 从同类颜色中随机选择替换色
  - 保持颜色边界和结构不变
- **伪造特征**：不符合CryptoPunks原始调色板
- **检测难度**：较高

#### 3. 局部像素扰动（1,000张）
- **方法**：对局部区域进行像素级扰动
- **具体操作**：
  - 随机选择1-3个局部区域（2×2到4×4像素）
  - 对选定区域添加高斯噪声或随机颜色
  - 扰动强度：5-15%
- **伪造特征**：局部细节异常
- **检测难度**：高

#### 4. 简单几何变换（1,500张）
- **方法**：应用轻微的几何变换
- **具体操作**：
  - 微小旋转（±1-3度）
  - 轻微缩放（0.95-1.05倍）
  - 平移（±1-2像素）
  - 最近邻插值保持像素风格
- **伪造特征**：边缘模糊、像素对齐异常
- **检测难度**：中等

**伪造数据质量控制：**
- 所有伪造图像保持24×24像素规格
- 保持RGB格式和PNG编码
- 确保视觉上与真实NFT相似度高（肉眼难以区分）
- 避免过度明显的伪造痕迹

**与GAN生成的对比：**
| 特征 | 本项目方法 | GAN生成 |
|------|----------|---------|
| 频谱特征 | 接近真实图像 | 存在固有异常 |
| 色彩分布 | 符合原始调色板 | 可能偏离 |
| 像素结构 | 保持像素艺术风格 | 可能模糊 |
| 检测难度 | 更具挑战性 | 相对容易 |

### 数据集划分

**划分策略：**
- **训练集**：13,944张（70%）
  - 真实：6,972张
  - 伪造：6,972张（四种类型均衡分布）
- **验证集**：2,988张（15%）
  - 真实：1,494张
  - 伪造：1,494张
- **测试集**：2,990张（15%）
  - 真实：1,495张
  - 伪造：1,495张

**划分原则：**
- 随机分层采样，确保类别平衡
- 训练/验证/测试集无重叠
- 每个子集中四种伪造类型比例一致
- 使用固定随机种子（42）保证可复现性

**数据集统计：**
```
总计：19,961张图像
├── 真实NFT：10,000张（50.1%）
└── 伪造NFT：9,961张（49.9%）
    ├── 颜色通道操作：4,961张（49.8%）
    ├── 跨类颜色替换：2,500张（25.1%）
    ├── 局部像素扰动：1,000张（10.0%）
    └── 简单几何变换：1,500张（15.1%）
```

**数据存储结构：**
```
data/raw/
├── real/                          # 10,000张真实NFT
│   ├── real_0001.png
│   ├── real_0002.png
│   └── ...
├── fake_color_channel_v2/         # 4,961张颜色通道伪造
├── fake_color_swap_v2/            # 2,500张颜色替换伪造
├── fake_pixel_perturb/            # 1,000张像素扰动伪造
└── fake_simple_transform/         # 1,500张几何变换伪造
```

## 项目结构

```
Project/
├── config/                 # 配置文件
├── data/                   # 数据集目录
│   ├── raw/               # 原始数据
│   └── features/          # 提取的特征向量
├── models/                 # 模型定义
│   ├── fatformer/         # FatFormer模型
│   ├── baselines/         # CLIP和ResNet50特征提取器
│   └── classifiers/       # 分类器（SVM, LR, MLP）
├── utils/                  # 工具函数
├── results/                # 实验结果
│   ├── figures/           # 性能对比图表
│   └── logs/              # 训练日志
├── scripts/                # 训练和评估脚本
├── demo/                   # Demo演示程序
├── 项目报告.md             # 完整项目报告
├── requirements.txt        # Python依赖
└── README.md
```

## 环境配置

### 系统要求
- Python 3.10+
- PyTorch 2.1.2+
- CUDA 12.8（GPU训练，可选）

### 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖：
- torch>=2.1.2
- torchvision>=0.16.2
- clip-by-openai
- timm
- pytorch-wavelets
- scikit-learn
- matplotlib
- Pillow

## 使用方法

### 1. 数据准备

下载CryptoPunks数据集并放置在 `data/raw/real/` 目录。

### 2. 生成伪造数据

```bash
# 颜色替换伪造
python scripts/generate_fake_color_swap_v2.py

# 颜色通道操作
python scripts/generate_fake_color_channel_v2.py

# 像素扰动
python scripts/generate_fake_pixel_perturb.py

# 几何变换
python scripts/generate_fake_simple_transform.py
```

### 3. 数据预处理

```bash
python scripts/01_prepare_data.py
```

### 4. 训练模型

**FatFormer训练（需要GPU）：**
```bash
python scripts/02_train_fatformer.py
```

**基线模型训练：**
```bash
# 提取深度特征
python scripts/03_extract_features.py

# 训练深度学习基线
python scripts/04_train_baselines.py

# 训练传统基线
python scripts/evaluate_traditional_baselines.py
```

### 5. 生成性能对比图表

```bash
python scripts/generate_comparison_charts.py
```

### 6. 运行Demo

```bash
cd demo
python demo.py
```

详细使用说明见 `demo/README.md`。

## 实验结果

### 模型性能对比

| 方法类别 | 模型 | 准确率 | 真实识别率 | 伪造识别率 |
|---------|------|--------|-----------|----------|
| 传统机器学习 | 逻辑回归 | 62.2% | 74.4% | 49.9% |
| 传统机器学习 | SVM | 51.1% | 92.6% | 9.3% |
| 深度学习基线 | CLIP + SVM | 76.6% | 93.9% | 59.3% |
| 深度学习基线 | CLIP + LR | 77.8% | 83.6% | 71.8% |
| 深度学习基线 | CLIP + MLP | 84.3% | 91.0% | 77.5% |
| 深度学习基线 | ResNet50 + MLP | 77.8% | 85.3% | 70.2% |
| **本研究方法** | **FatFormer** | **89.1%** | **97.6%** | **80.6%** |

### 关键发现

1. **FatFormer性能卓越**：在所有指标上均达到最优，验证了频域特征融合的有效性
2. **真实NFT保护**：97.6%的识别率极大降低了误判真实NFT为伪造的风险
3. **深度特征优势**：深度学习基线显著优于传统手工特征
4. **训练高效**：仅需73分钟完成15轮训练，GPU资源利用合理

### 可视化结果

性能对比图表见 `results/figures/` 目录：
- `figure1_training_curve.png` - 训练过程曲线
- `figure2_performance_comparison.png` - 综合性能对比
- `figure3_baseline_deep.png` - 深度学习基线对比
- `figure3_baseline_traditional.png` - 传统基线对比

## 核心脚本说明

| 脚本 | 功能 |
|------|------|
| `01_prepare_data.py` | 数据预处理和划分 |
| `02_train_fatformer.py` | FatFormer模型训练 |
| `03_extract_features.py` | CLIP和ResNet50特征提取 |
| `04_train_baselines.py` | 深度学习基线训练 |
| `evaluate_traditional_baselines.py` | 传统基线评估 |
| `generate_comparison_charts.py` | 生成性能对比图表 |
| `generate_fake_*.py` | 伪造数据生成脚本 |

## 项目文档

- **完整项目报告**：`项目报告.md`
- **实验结果汇总**：`results/深度学习基线实验结果汇总.txt`
- **Demo使用说明**：`demo/README.md`

## 技术特点

1. **创新的伪造数据生成方法**：基于真实图像变换，避免GAN固有可检测性
2. **频域+空间域融合**：小波变换捕捉频域伪造痕迹
3. **参数高效训练**：仅训练18.9%参数，避免过拟合
4. **完整的基线对比**：传统ML + 深度学习多种方法对比

## 参考文献

[1] Liu Y, Zhu X, Chen X, et al. Forgery-aware Adaptive Transformer for Generalizable Synthetic Image Detection. CVPR 2024.

[2] Radford A, Kim J W, Hallacy C, et al. Learning Transferable Visual Models From Natural Language Supervision. ICML 2021.

[3] He K, Zhang X, Ren S, et al. Deep Residual Learning for Image Recognition. CVPR 2016.

[4] Wang S Y, Wang O, Zhang R, et al. CNN-Generated Images Are Surprisingly Easy to Spot... for Now. CVPR 2020.

[5] Dosovitskiy A, Beyer L, Kolesnikov A, et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR 2021.

[6] Ojha U, Li Y, Lee Y J. Towards Universal Fake Image Detectors that Generalize Across Generative Models. CVPR 2023.

