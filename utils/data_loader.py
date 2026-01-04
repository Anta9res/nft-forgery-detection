"""
data_loader.py
Data loading utilities for NFT Forgery Detection

Supports PyTorch Dataset and DataLoader formats
"""

import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import Optional, Tuple, List, Dict

from config.config import (
    TRAIN_DIR, VAL_DIR, TEST_DIR,
    IMAGE_SIZE, NUM_WORKERS,
    IMAGENET_MEAN, IMAGENET_STD,
    CLIP_MEAN, CLIP_STD
)


class NFTDataset(Dataset):
    """
    PyTorch Dataset for NFT Forgery Detection
    
    Args:
        root_dir: Path to directory containing 'real' and 'fake' subdirectories
        transform: Optional transform to apply to images
        return_path: If True, also return image path
    """
    
    def __init__(self, root_dir: str, transform=None, return_path: bool = False):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.return_path = return_path
        
        # Collect all images
        self.samples = []
        self.class_to_idx = {'real': 0, 'fake': 1}
        
        for class_name, label in self.class_to_idx.items():
            class_dir = self.root_dir / class_name
            if class_dir.exists():
                for img_path in class_dir.glob("*.png"):
                    self.samples.append((str(img_path), label))
                # Also check for jpg images
                for img_path in class_dir.glob("*.jpg"):
                    self.samples.append((str(img_path), label))
        
        if len(self.samples) == 0:
            print(f"WARNING: No images found in {root_dir}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        if self.return_path:
            return image, label, img_path
        return image, label
    
    def get_class_counts(self) -> Dict[str, int]:
        """Return count of samples per class"""
        counts = {'real': 0, 'fake': 0}
        for _, label in self.samples:
            if label == 0:
                counts['real'] += 1
            else:
                counts['fake'] += 1
        return counts


def get_transforms(mode: str = 'train', 
                   model_type: str = 'clip',
                   image_size: int = IMAGE_SIZE,
                   augment: bool = True) -> transforms.Compose:
    """
    Get image transforms for different modes and model types
    
    Args:
        mode: 'train', 'val', or 'test'
        model_type: 'clip', 'resnet', or 'fatformer'
        image_size: Target image size
        augment: Whether to apply data augmentation (only for train)
    
    Returns:
        torchvision transforms.Compose object
    """
    # Select normalization based on model type
    # FatFormer uses ImageNet normalization (from reference code)
    if model_type == 'clip':
        mean = CLIP_MEAN
        std = CLIP_STD
    else:  # fatformer, resnet, or others use ImageNet
        mean = IMAGENET_MEAN
        std = IMAGENET_STD
    
    if mode == 'train' and augment:
        if model_type == 'fatformer':
            # FatFormer training transforms (from reference code)
            transform = transforms.Compose([
                transforms.Resize(256),
                transforms.RandomResizedCrop(image_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std)
            ])
        else:
            # Default training transforms with augmentation
            transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    hue=0.1
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std)
            ])
    else:
        if model_type == 'fatformer':
            # FatFormer validation/test transforms (from reference code)
            transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std)
            ])
        else:
            # Default validation/Test transforms (no augmentation)
            transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std)
            ])
    
    return transform


def get_dataloader(data_dir: str,
                   mode: str = 'train',
                   model_type: str = 'clip',
                   batch_size: int = 32,
                   image_size: int = IMAGE_SIZE,
                   num_workers: int = NUM_WORKERS,
                   shuffle: Optional[bool] = None,
                   augment: bool = True,
                   return_path: bool = False) -> DataLoader:
    """
    Create a DataLoader for NFT dataset
    
    Args:
        data_dir: Path to data directory with 'real' and 'fake' subdirs
        mode: 'train', 'val', or 'test'
        model_type: 'clip', 'resnet', or 'fatformer'
        batch_size: Batch size
        image_size: Target image size
        num_workers: Number of data loading workers
        shuffle: Whether to shuffle data (default: True for train)
        augment: Whether to apply augmentation (only for train)
        return_path: Whether to return image paths
    
    Returns:
        PyTorch DataLoader
    """
    if shuffle is None:
        shuffle = (mode == 'train')
    
    transform = get_transforms(mode, model_type, image_size, augment and mode == 'train')
    dataset = NFTDataset(data_dir, transform=transform, return_path=return_path)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(mode == 'train')
    )
    
    return dataloader


def get_train_val_test_loaders(model_type: str = 'clip',
                               batch_size: int = 32,
                               image_size: int = IMAGE_SIZE,
                               num_workers: int = NUM_WORKERS,
                               augment: bool = True) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Get train, validation, and test dataloaders
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_loader = get_dataloader(
        TRAIN_DIR, mode='train', model_type=model_type,
        batch_size=batch_size, image_size=image_size,
        num_workers=num_workers, augment=augment
    )
    
    val_loader = get_dataloader(
        VAL_DIR, mode='val', model_type=model_type,
        batch_size=batch_size, image_size=image_size,
        num_workers=num_workers, augment=False
    )
    
    test_loader = get_dataloader(
        TEST_DIR, mode='test', model_type=model_type,
        batch_size=batch_size, image_size=image_size,
        num_workers=num_workers, augment=False
    )
    
    return train_loader, val_loader, test_loader


def show_sample_images(dataloader: DataLoader, num_samples: int = 8, 
                       denormalize: bool = True, model_type: str = 'clip'):
    """
    Display sample images from a dataloader
    
    Args:
        dataloader: PyTorch DataLoader
        num_samples: Number of samples to display
        denormalize: Whether to denormalize images for display
        model_type: Model type for correct denormalization
    """
    import matplotlib.pyplot as plt
    
    # Get one batch
    images, labels = next(iter(dataloader))
    images = images[:num_samples]
    labels = labels[:num_samples]
    
    # Denormalize
    if denormalize:
        if model_type == 'clip':
            mean = torch.tensor(CLIP_MEAN).view(3, 1, 1)
            std = torch.tensor(CLIP_STD).view(3, 1, 1)
        else:
            mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
            std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        images = images * std + mean
    
    # Plot
    fig, axes = plt.subplots(1, num_samples, figsize=(2 * num_samples, 2))
    class_names = ['Real', 'Fake']
    
    for i, (img, label) in enumerate(zip(images, labels)):
        img = img.permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)
        
        axes[i].imshow(img)
        axes[i].set_title(class_names[label.item()])
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(PROJECT_ROOT / 'results' / 'figures' / 'sample_images.png', dpi=150)
    plt.show()
    print(f"Sample images saved to results/figures/sample_images.png")


if __name__ == "__main__":
    # Test data loading
    print("Testing data loader...")
    
    # Check if data exists
    if not TRAIN_DIR.exists() or not list((TRAIN_DIR / "real").glob("*.png")):
        print("WARNING: Training data not found. Run 01_prepare_data.py first.")
        print(f"Expected location: {TRAIN_DIR}")
    else:
        # Test loading
        train_loader, val_loader, test_loader = get_train_val_test_loaders(
            model_type='clip',
            batch_size=32
        )
        
        print(f"\nDataLoader Statistics:")
        print(f"  Train batches: {len(train_loader)}")
        print(f"  Val batches: {len(val_loader)}")
        print(f"  Test batches: {len(test_loader)}")
        
        # Get class counts
        train_dataset = train_loader.dataset
        counts = train_dataset.get_class_counts()
        print(f"\nTraining set class distribution:")
        print(f"  Real: {counts['real']}")
        print(f"  Fake: {counts['fake']}")
        
        # Test batch loading
        images, labels = next(iter(train_loader))
        print(f"\nBatch shape: {images.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Label values: {labels[:10].tolist()}")
        
        print("\nData loading test completed successfully!")
