"""
resnet_extractor.py
ResNet50 Feature Extractor for NFT Forgery Detection Baseline

Uses ImageNet-pretrained ResNet50, removes the final classification layer
to extract 2048-dimensional feature vectors.

Usage:
    from models.baselines import ResNet50FeatureExtractor
    extractor = ResNet50FeatureExtractor(device='cuda')
    features = extractor.extract(images)
"""

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, models
from tqdm import tqdm
import numpy as np


class ResNet50FeatureExtractor(nn.Module):
    """
    ResNet50 Feature Extractor
    
    Extracts 2048-dimensional feature vectors from images using 
    ImageNet-pretrained ResNet50 (without final FC layer).
    """
    
    def __init__(self, pretrained: bool = True, device: str = "cuda"):
        super().__init__()
        
        self.device = device
        
        # Load pretrained ResNet50
        print("Loading ResNet50...")
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        resnet = models.resnet50(weights=weights)
        
        # Remove the final FC layer (keep avgpool)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.backbone.eval()
        self.backbone.to(device)
        
        # Freeze all parameters
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Feature dimension (after global avg pool)
        self.feature_dim = 2048
        
        # ImageNet normalization
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        print(f"ResNet50 loaded. Feature dim: {self.feature_dim}")
    
    def get_preprocess(self, image_size: int = 224):
        """Return standard preprocessing transform for ResNet50"""
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            self.normalize,
        ])
    
    def get_train_transform(self, image_size: int = 224):
        """Return training transform with augmentation"""
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            self.normalize,
        ])
    
    @torch.no_grad()
    def extract(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract features from images
        
        Args:
            images: Tensor of shape (N, C, H, W)
        
        Returns:
            features: Tensor of shape (N, 2048)
        """
        images = images.to(self.device)
        features = self.backbone(images)
        features = features.view(features.size(0), -1)  # Flatten to (N, 2048)
        # L2 normalize
        features = features / features.norm(dim=-1, keepdim=True)
        return features.float()
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Forward pass (same as extract)"""
        return self.extract(images)
    
    @torch.no_grad()
    def extract_from_dataloader(self, dataloader: DataLoader, show_progress: bool = True) -> tuple:
        """
        Extract features from entire DataLoader
        
        Args:
            dataloader: PyTorch DataLoader
            show_progress: Whether to show progress bar
        
        Returns:
            features: numpy array of shape (N, 2048)
            labels: numpy array of shape (N,)
        """
        all_features = []
        all_labels = []
        
        iterator = tqdm(dataloader, desc="Extracting ResNet50 features") if show_progress else dataloader
        
        for batch in iterator:
            if len(batch) == 2:
                images, labels = batch
            else:
                images, labels, _ = batch
            
            features = self.extract(images)
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())
        
        features = np.concatenate(all_features, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        
        return features, labels


def extract_resnet_features(
    dataloader: DataLoader,
    device: str = "cuda",
    save_path: str = None
) -> tuple:
    """
    Convenience function to extract ResNet50 features
    
    Args:
        dataloader: DataLoader with images
        device: Device to use
        save_path: Optional path to save features
    
    Returns:
        features: numpy array
        labels: numpy array
    """
    extractor = ResNet50FeatureExtractor(device=device)
    features, labels = extractor.extract_from_dataloader(dataloader)
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_path, features=features, labels=labels)
        print(f"Features saved to {save_path}")
    
    return features, labels


if __name__ == "__main__":
    # Quick test
    print("Testing ResNet50 Feature Extractor...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # Create extractor
    extractor = ResNet50FeatureExtractor(device=device)
    
    # Test with random input
    dummy_input = torch.randn(4, 3, 224, 224)
    features = extractor.extract(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {features.shape}")
    print(f"Feature dim: {extractor.feature_dim}")
    print("ResNet50 Feature Extractor test passed!")
