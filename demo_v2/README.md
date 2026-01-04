# NFT Forgery Detection Demo - Model Comparison

This demo compares three models for NFT forgery detection:
1. **Logistic Regression** (Traditional ML baseline)
2. **CLIP + MLP** (Deep learning baseline)
3. **FatFormer** (Our proposed method)

## Features

- Multi-model prediction comparison
- Visual comparison of model predictions
- Performance metrics visualization
- Batch processing support

## Directory Structure

```
demo_v2/
├── demo_comparison.py          # Main demo script
├── models/
│   ├── baseline_models.py      # Baseline model wrappers
│   └── fatformer_model.py      # FatFormer model wrapper
├── utils/
│   ├── predictor.py            # Multi-model predictor
│   └── visualizer.py           # Visualization tools
├── sample_images/              # Test samples
│   ├── real_001.png
│   ├── real_002.png
│   ├── fake_001.png
│   ├── fake_002.png
│   ├── fake_003.png
│   ├── fake_004.png
│   └── labels.json
├── saved_models/               # Pre-trained models
│   ├── lr_model.pkl            # Logistic Regression
│   ├── clip_mlp_model.pth      # CLIP+MLP
│   └── fatformer_best.pth      # FatFormer (705MB)
├── results/                    # Output visualizations
├── README.md
└── requirements.txt
```

## Requirements

- Python 3.8+
- PyTorch 1.10+
- CUDA (optional, for GPU acceleration)

See `requirements.txt` for full dependencies.

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure models are in `saved_models/` directory:
   - `lr_model.pkl` (Logistic Regression)
   - `clip_mlp_model.pth` (CLIP+MLP)
   - `fatformer_best.pth` (FatFormer)

## Usage

### Basic Usage

Run the demo with default settings (GPU):
```bash
D:\anaconda3\python.exe demo_comparison.py
```

### CPU Mode

Run on CPU:
```bash
D:\anaconda3\python.exe demo_comparison.py --device cpu
```

### Without Saving Results

Run without saving visualizations:
```bash
D:\anaconda3\python.exe demo_comparison.py --no-save
```

## Output

The demo generates the following visualizations in `results/`:

1. **Single Image Comparisons** (`comparison_*.png`)
   - Input image with true label
   - Predictions from all three models
   - Confidence scores and correctness indicators

2. **Performance Comparison** (`performance_comparison.png`)
   - Overall accuracy comparison
   - Real NFT recognition rate
   - Fake NFT recognition rate

3. **Batch Results Grid** (`batch_results.png`)
   - All test images in a grid
   - Predictions from all models
   - Quick overview of model performance

## Model Performance

Based on test set evaluation:

| Model | Accuracy | Real Recognition | Fake Recognition |
|-------|----------|------------------|------------------|
| Logistic Regression | 62.2% | 74.4% | 49.9% |
| CLIP + MLP | 84.3% | 91.0% | 77.5% |
| **FatFormer** | **89.1%** | **97.6%** | **80.6%** |

## Sample Images

The demo includes 6 sample images:
- 2 real NFTs from CryptoPunks
- 4 fake NFTs (generated using various forgery methods)

## Notes

- First run may take longer due to model loading
- GPU is recommended for faster inference
- FatFormer model is ~705MB in size
- Results are saved to `results/` directory by default

## Troubleshooting

### CUDA Out of Memory
If you encounter CUDA OOM errors, try:
```bash
D:\anaconda3\python.exe demo_comparison.py --device cpu
```

### Missing Dependencies
Install all required packages:
```bash
pip install torch torchvision pillow matplotlib numpy scikit-learn joblib ftfy regex tqdm pytorch_wavelets
```

### Model Loading Errors
Ensure all model files are present in `saved_models/` directory and are not corrupted.

## Citation

If you use this demo or the FatFormer model, please cite:

```bibtex
@inproceedings{liu2024fatformer,
  title={Forgery-aware Adaptive Transformer for Generalizable Synthetic Image Detection},
  author={Liu, Yongwei and Zhu, Xiaoyu and Chen, Xiaoming},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2024}
}
```
