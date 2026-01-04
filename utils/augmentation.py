"""
augmentation.py
Data augmentation utilities for NFT Forgery Detection

Implements various image transformations to simulate forgery scenarios:
- JPEG compression
- Gaussian blur
- Rotation
- Color perturbation
- Gaussian noise
"""

import torch
import numpy as np
from PIL import Image, ImageFilter
from torchvision import transforms
import io
from typing import Optional, Tuple, List
import random


class JPEGCompression:
    """Apply JPEG compression artifact"""
    
    def __init__(self, quality_range: Tuple[int, int] = (70, 95)):
        self.quality_range = quality_range
    
    def __call__(self, img: Image.Image) -> Image.Image:
        quality = random.randint(*self.quality_range)
        
        # Save to buffer with JPEG compression
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        
        # Reload compressed image
        compressed_img = Image.open(buffer).convert('RGB')
        return compressed_img
    
    def __repr__(self):
        return f"{self.__class__.__name__}(quality_range={self.quality_range})"


class GaussianBlur:
    """Apply Gaussian blur"""
    
    def __init__(self, radius_range: Tuple[float, float] = (0.5, 2.0)):
        self.radius_range = radius_range
    
    def __call__(self, img: Image.Image) -> Image.Image:
        radius = random.uniform(*self.radius_range)
        return img.filter(ImageFilter.GaussianBlur(radius=radius))
    
    def __repr__(self):
        return f"{self.__class__.__name__}(radius_range={self.radius_range})"


class GaussianNoise:
    """Add Gaussian noise to image tensor"""
    
    def __init__(self, std: float = 0.02):
        self.std = std
    
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(tensor) * self.std
        noisy_tensor = tensor + noise
        return torch.clamp(noisy_tensor, 0, 1)
    
    def __repr__(self):
        return f"{self.__class__.__name__}(std={self.std})"


class RandomResizedCropWithPadding:
    """Random crop with padding to maintain aspect ratio"""
    
    def __init__(self, size: int, scale: Tuple[float, float] = (0.8, 1.0)):
        self.size = size
        self.scale = scale
    
    def __call__(self, img: Image.Image) -> Image.Image:
        # Random scale
        scale = random.uniform(*self.scale)
        new_size = int(self.size * scale)
        
        # Resize and center crop
        img = transforms.functional.resize(img, new_size)
        img = transforms.functional.center_crop(img, self.size)
        
        return img
    
    def __repr__(self):
        return f"{self.__class__.__name__}(size={self.size}, scale={self.scale})"


class ColorPerturbation:
    """Apply color perturbations to simulate color manipulation"""
    
    def __init__(self, brightness: float = 0.2, contrast: float = 0.2,
                 saturation: float = 0.2, hue: float = 0.1):
        self.color_jitter = transforms.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue
        )
    
    def __call__(self, img: Image.Image) -> Image.Image:
        return self.color_jitter(img)
    
    def __repr__(self):
        return f"{self.__class__.__name__}()"


class RandomRotation:
    """Apply random rotation"""
    
    def __init__(self, degrees: float = 15):
        self.degrees = degrees
    
    def __call__(self, img: Image.Image) -> Image.Image:
        angle = random.uniform(-self.degrees, self.degrees)
        return img.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
    
    def __repr__(self):
        return f"{self.__class__.__name__}(degrees={self.degrees})"


class ForgerySimulator:
    """
    Simulate various forgery transformations
    Used to create diverse fake samples from real images
    """
    
    def __init__(self, p: float = 0.5):
        """
        Args:
            p: Probability of applying each transformation
        """
        self.p = p
        self.transforms = [
            ('jpeg', JPEGCompression(quality_range=(50, 85))),
            ('blur', GaussianBlur(radius_range=(0.5, 2.0))),
            ('rotation', RandomRotation(degrees=10)),
            ('color', ColorPerturbation()),
        ]
    
    def __call__(self, img: Image.Image) -> Tuple[Image.Image, List[str]]:
        """
        Apply random forgery transformations
        
        Returns:
            Tuple of (transformed image, list of applied transforms)
        """
        applied = []
        
        for name, transform in self.transforms:
            if random.random() < self.p:
                img = transform(img)
                applied.append(name)
        
        return img, applied
    
    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p})"


def get_train_augmentation(image_size: int = 224, 
                           mean: List[float] = [0.48145466, 0.4578275, 0.40821073],
                           std: List[float] = [0.26862954, 0.26130258, 0.27577711],
                           use_advanced: bool = False) -> transforms.Compose:
    """
    Get training augmentation pipeline
    
    Args:
        image_size: Target image size
        mean: Normalization mean
        std: Normalization std
        use_advanced: Whether to use advanced augmentations (JPEG, blur)
    """
    base_transforms = [
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),
    ]
    
    if use_advanced:
        # Add advanced transforms with low probability
        base_transforms.insert(1, transforms.RandomApply([JPEGCompression()], p=0.3))
        base_transforms.insert(2, transforms.RandomApply([GaussianBlur()], p=0.3))
    
    base_transforms.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    return transforms.Compose(base_transforms)


def get_test_augmentation(image_size: int = 224,
                          mean: List[float] = [0.48145466, 0.4578275, 0.40821073],
                          std: List[float] = [0.26862954, 0.26130258, 0.27577711]) -> transforms.Compose:
    """
    Get test/validation augmentation pipeline (no augmentation)
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])


def generate_augmented_variants(img: Image.Image, num_variants: int = 5,
                                output_size: int = 224) -> List[Image.Image]:
    """
    Generate multiple augmented variants of an image
    
    Args:
        img: Input PIL Image
        num_variants: Number of variants to generate
        output_size: Output image size
    
    Returns:
        List of augmented PIL Images
    """
    variants = []
    simulator = ForgerySimulator(p=0.7)
    
    for _ in range(num_variants):
        # Apply forgery simulation
        augmented, _ = simulator(img.copy())
        
        # Resize to output size
        augmented = augmented.resize((output_size, output_size), Image.BILINEAR)
        variants.append(augmented)
    
    return variants


if __name__ == "__main__":
    # Test augmentations
    import matplotlib.pyplot as plt
    from pathlib import Path
    
    print("Testing augmentation module...")
    
    # Create a test image
    test_img = Image.new('RGB', (64, 64), color=(100, 150, 200))
    
    # Test each transform
    print("\nTesting individual transforms:")
    
    transforms_to_test = [
        ("JPEG Compression", JPEGCompression()),
        ("Gaussian Blur", GaussianBlur()),
        ("Color Perturbation", ColorPerturbation()),
        ("Random Rotation", RandomRotation()),
    ]
    
    fig, axes = plt.subplots(1, len(transforms_to_test) + 1, figsize=(15, 3))
    axes[0].imshow(test_img)
    axes[0].set_title("Original")
    axes[0].axis('off')
    
    for i, (name, transform) in enumerate(transforms_to_test):
        augmented = transform(test_img.copy())
        axes[i + 1].imshow(augmented)
        axes[i + 1].set_title(name)
        axes[i + 1].axis('off')
        print(f"  {name}: OK")
    
    plt.tight_layout()
    
    # Save figure
    output_dir = Path(__file__).parent.parent / "results" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "augmentation_test.png", dpi=150)
    print(f"\nTest figure saved to: {output_dir / 'augmentation_test.png'}")
    
    # Test forgery simulator
    print("\nTesting ForgerySimulator:")
    simulator = ForgerySimulator(p=0.8)
    for i in range(3):
        _, applied = simulator(test_img.copy())
        print(f"  Run {i+1}: Applied transforms = {applied}")
    
    print("\nAugmentation test completed successfully!")
