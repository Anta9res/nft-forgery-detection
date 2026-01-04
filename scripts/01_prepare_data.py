"""
01_prepare_data.py
Download CryptoPunks dataset and generate fake images using DGGAN

Real NFT: CryptoPunks from Kaggle
Fake NFT: Generated using pre-trained DGGAN generator
"""

import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import numpy as np
from tqdm import tqdm
import shutil
import random

from config.config import (
    REAL_DATA_DIR, FAKE_DATA_DIR,
    TRAIN_DIR, VAL_DIR, TEST_DIR,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
    RANDOM_SEED
)


# ============ DGGAN Generator Definition ============
class Generator(nn.Module):
    """DGGAN Generator for CryptoPunks (from notebook)"""
    def __init__(self, z_dim=100, im_chan=3, hidden_dim=64):
        super(Generator, self).__init__()
        self.z_dim = z_dim
        self.im_chan = im_chan
        self.hidden_dim = hidden_dim
        
        self.generator_cnn = nn.Sequential(
            self._make_gen_block(z_dim, hidden_dim*8, stride=1, padding=0),
            self._make_gen_block(hidden_dim*8, hidden_dim*4),
            self._make_gen_block(hidden_dim*4, hidden_dim*2),
            self._make_gen_block(hidden_dim*2, hidden_dim),
            self._make_gen_block(hidden_dim, im_chan, final_layer=True)
        )
    
    def _make_gen_block(self, in_chan, out_chan, kernel_size=4, stride=2, 
                        padding=1, final_layer=False):
        layers = []
        layers.append(nn.ConvTranspose2d(in_chan, out_chan, kernel_size, 
                                         stride, padding, bias=False))
        if not final_layer:
            layers.append(nn.BatchNorm2d(out_chan))
            layers.append(nn.LeakyReLU(0.2))
        else:
            layers.append(nn.Tanh())
        return nn.Sequential(*layers)
    
    def forward(self, noise):
        x = noise.view(-1, self.z_dim, 1, 1)
        return self.generator_cnn(x)
    
    @staticmethod
    def get_noise(n_samples, z_dim, device='cpu'):
        return torch.randn(n_samples, z_dim, device=device)


def download_cryptopunks():
    """Download CryptoPunks dataset using kagglehub"""
    print("=" * 50)
    print("Downloading CryptoPunks dataset from Kaggle...")
    print("=" * 50)
    
    try:
        import kagglehub
        path = kagglehub.dataset_download("tunguz/cryptopunks")
        print(f"Dataset downloaded to: {path}")
        return path
    except ImportError:
        print("ERROR: kagglehub not installed. Please install with:")
        print("  pip install kagglehub")
        return None
    except Exception as e:
        print(f"ERROR downloading dataset: {e}")
        print("Please download manually from:")
        print("  https://www.kaggle.com/datasets/tunguz/cryptopunks")
        return None


def copy_real_images(source_path, target_dir):
    """Copy real CryptoPunks images to data/raw/real/"""
    print("\n" + "=" * 50)
    print("Copying real CryptoPunks images...")
    print("=" * 50)
    
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    
    # Find images directory
    source_path = Path(source_path)
    imgs_dir = None
    
    # Search for imgs directory
    for candidate in [source_path / "imgs" / "imgs", 
                      source_path / "imgs",
                      source_path]:
        if candidate.exists() and any(candidate.glob("*.png")):
            imgs_dir = candidate
            break
    
    if imgs_dir is None:
        print(f"ERROR: Cannot find images in {source_path}")
        print("Please manually copy images to:", target_dir)
        return 0
    
    # Copy images
    png_files = list(imgs_dir.glob("*.png"))
    print(f"Found {len(png_files)} images in {imgs_dir}")
    
    copied = 0
    for img_path in tqdm(png_files, desc="Copying real images"):
        dst = target_dir / img_path.name
        if not dst.exists():
            shutil.copy2(img_path, dst)
        copied += 1
    
    print(f"Copied {copied} real images to {target_dir}")
    return copied


def generate_fake_images(generator_path, output_dir, num_images=10000):
    """Generate fake CryptoPunks using pre-trained DGGAN generator"""
    print("\n" + "=" * 50)
    print("Generating fake CryptoPunks with DGGAN...")
    print("=" * 50)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    generator_path = Path(generator_path)
    if not generator_path.exists():
        print(f"ERROR: Generator weights not found at {generator_path}")
        print("Please ensure cryptopunks_generator.pth is available")
        return 0
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load generator
    z_dim = 100
    generator = Generator(z_dim=z_dim, im_chan=3, hidden_dim=64).to(device)
    
    # Load weights
    state_dict = torch.load(generator_path, map_location=device)
    generator.load_state_dict(state_dict)
    generator.eval()
    print("Generator loaded successfully")
    
    # Generate images
    batch_size = 64
    generated = 0
    
    with torch.no_grad():
        for batch_idx in tqdm(range(0, num_images, batch_size), desc="Generating fake images"):
            current_batch_size = min(batch_size, num_images - batch_idx)
            
            # Generate noise and images
            noise = Generator.get_noise(current_batch_size, z_dim, device)
            fake_images = generator(noise)
            
            # Denormalize: from [-1, 1] to [0, 1]
            fake_images = (fake_images + 1) / 2
            
            # Save individual images
            for i in range(current_batch_size):
                img_idx = batch_idx + i
                save_path = output_dir / f"fake_{img_idx:05d}.png"
                save_image(fake_images[i], save_path)
                generated += 1
    
    print(f"Generated {generated} fake images to {output_dir}")
    return generated


def split_dataset(real_dir, fake_dir, train_dir, val_dir, test_dir,
                  train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """Split real and fake images into train/val/test sets"""
    print("\n" + "=" * 50)
    print("Splitting dataset into train/val/test...")
    print("=" * 50)
    
    random.seed(seed)
    np.random.seed(seed)
    
    def split_and_copy(source_dir, label, train_dst, val_dst, test_dst):
        source_dir = Path(source_dir)
        images = list(source_dir.glob("*.png"))
        
        if len(images) == 0:
            print(f"WARNING: No images found in {source_dir}")
            return 0, 0, 0
        
        random.shuffle(images)
        
        n_total = len(images)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train + n_val]
        test_imgs = images[n_train + n_val:]
        
        # Create directories
        for dst in [train_dst, val_dst, test_dst]:
            Path(dst).mkdir(parents=True, exist_ok=True)
        
        # Copy files
        for img in tqdm(train_imgs, desc=f"Copying {label} train"):
            shutil.copy2(img, Path(train_dst) / img.name)
        for img in tqdm(val_imgs, desc=f"Copying {label} val"):
            shutil.copy2(img, Path(val_dst) / img.name)
        for img in tqdm(test_imgs, desc=f"Copying {label} test"):
            shutil.copy2(img, Path(test_dst) / img.name)
        
        return len(train_imgs), len(val_imgs), len(test_imgs)
    
    # Split real images
    print("\nProcessing real images...")
    real_train, real_val, real_test = split_and_copy(
        real_dir, "real",
        Path(train_dir) / "real",
        Path(val_dir) / "real", 
        Path(test_dir) / "real"
    )
    
    # Split fake images
    print("\nProcessing fake images...")
    fake_train, fake_val, fake_test = split_and_copy(
        fake_dir, "fake",
        Path(train_dir) / "fake",
        Path(val_dir) / "fake",
        Path(test_dir) / "fake"
    )
    
    # Print summary
    print("\n" + "=" * 50)
    print("Dataset Split Summary")
    print("=" * 50)
    print(f"{'Set':<10} {'Real':<10} {'Fake':<10} {'Total':<10}")
    print("-" * 40)
    print(f"{'Train':<10} {real_train:<10} {fake_train:<10} {real_train + fake_train:<10}")
    print(f"{'Val':<10} {real_val:<10} {fake_val:<10} {real_val + fake_val:<10}")
    print(f"{'Test':<10} {real_test:<10} {fake_test:<10} {real_test + fake_test:<10}")
    print("-" * 40)
    total_real = real_train + real_val + real_test
    total_fake = fake_train + fake_val + fake_test
    print(f"{'Total':<10} {total_real:<10} {total_fake:<10} {total_real + total_fake:<10}")
    
    return {
        'train': {'real': real_train, 'fake': fake_train},
        'val': {'real': real_val, 'fake': fake_val},
        'test': {'real': real_test, 'fake': fake_test}
    }


def main():
    print("=" * 60)
    print("NFT Forgery Detection - Data Preparation Script")
    print("=" * 60)
    
    # Step 1: Download CryptoPunks (real images)
    kaggle_path = download_cryptopunks()
    
    # Step 2: Copy real images to data/raw/real/
    if kaggle_path:
        copy_real_images(kaggle_path, REAL_DATA_DIR)
    else:
        print(f"\nPlease manually copy real CryptoPunks images to:")
        print(f"  {REAL_DATA_DIR}")
    
    # Step 3: Generate fake images using DGGAN
    generator_path = PROJECT_ROOT / "cryptopunks_generator.pth"
    
    # Check how many real images we have to match
    real_count = len(list(REAL_DATA_DIR.glob("*.png"))) if REAL_DATA_DIR.exists() else 10000
    
    generate_fake_images(
        generator_path=generator_path,
        output_dir=FAKE_DATA_DIR,
        num_images=real_count  # Match real image count for balance
    )
    
    # Step 4: Split into train/val/test
    split_dataset(
        real_dir=REAL_DATA_DIR,
        fake_dir=FAKE_DATA_DIR,
        train_dir=TRAIN_DIR,
        val_dir=VAL_DIR,
        test_dir=TEST_DIR,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        test_ratio=TEST_RATIO,
        seed=RANDOM_SEED
    )
    
    print("\n" + "=" * 60)
    print("Data preparation completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
