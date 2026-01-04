"""
clip_extractor.py
CLIP ViT-B/32 Feature Extractor for NFT Forgery Detection Baseline

Uses transformers library for CLIP (easier to install than openai/CLIP).

Usage:
    from models.baselines import CLIPFeatureExtractor
    extractor = CLIPFeatureExtractor(device='cuda')
    features = extractor.extract(images)
"""

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import numpy as np

# Try to import transformers CLIP (preferred)
CLIP_SOURCE = None
try:
    from transformers import CLIPModel, CLIPProcessor
    CLIP_SOURCE = "transformers"
except ImportError:
    pass

# Fallback to openai clip
if CLIP_SOURCE is None:
    try:
        import clip
        CLIP_SOURCE = "openai"
    except ImportError:
        pass

if CLIP_SOURCE is None:
    print("Warning: CLIP not available. Install with: pip install transformers")


class CLIPFeatureExtractor(nn.Module):
    """
    CLIP ViT-B/32 Feature Extractor
    
    Extracts 512-dimensional feature vectors from images using CLIP's visual encoder.
    Supports both transformers and openai CLIP backends.
    """
    
    def __init__(self, model_name: str = "ViT-B/32", device: str = "cuda"):
        super().__init__()
        
        if CLIP_SOURCE is None:
            raise ImportError("CLIP is not installed. Install with: pip install transformers")
        
        self.model_name = model_name
        self.device = device
        self.clip_source = CLIP_SOURCE
        
        if CLIP_SOURCE == "transformers":
            self._init_transformers_clip(model_name, device)
        else:
            self._init_openai_clip(model_name, device)
    
    def _init_transformers_clip(self, model_name: str, device: str):
        """Initialize using transformers library"""
        # Map model names
        model_map = {
            "ViT-B/32": "openai/clip-vit-base-patch32",
            "ViT-B/16": "openai/clip-vit-base-patch16",
            "ViT-L/14": "openai/clip-vit-large-patch14",
        }
        hf_model_name = model_map.get(model_name, "openai/clip-vit-base-patch32")
        
        print(f"Loading CLIP {model_name} (transformers)...")
        self.model = CLIPModel.from_pretrained(hf_model_name)
        self.processor = CLIPProcessor.from_pretrained(hf_model_name)
        self.model.to(device)
        self.model.eval()
        
        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Feature dimension
        self.feature_dim = self.model.config.projection_dim  # 512
        
        # Preprocess transform (for consistency with dataloader)
        self.preprocess = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            )
        ])
        
        print(f"CLIP {model_name} loaded (transformers). Feature dim: {self.feature_dim}")
    
    def _init_openai_clip(self, model_name: str, device: str):
        """Initialize using openai CLIP"""
        print(f"Loading CLIP {model_name} (openai)...")
        self.model, self.preprocess = clip.load(model_name, device=device)
        self.model.eval()
        
        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Feature dimension
        self.feature_dim = self.model.visual.output_dim  # 512 for ViT-B/32
        
        print(f"CLIP {model_name} loaded (openai). Feature dim: {self.feature_dim}")
    
    def get_preprocess(self):
        """Return CLIP's preprocessing transform"""
        return self.preprocess
    
    @torch.no_grad()
    def extract(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract features from images
        
        Args:
            images: Tensor of shape (N, C, H, W), should be preprocessed
        
        Returns:
            features: Tensor of shape (N, feature_dim)
        """
        images = images.to(self.device)
        
        if self.clip_source == "transformers":
            # transformers CLIPModel API
            outputs = self.model.get_image_features(pixel_values=images)
            features = outputs
        else:
            # openai CLIP API
            features = self.model.encode_image(images)
        
        # Normalize features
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
            features: numpy array of shape (N, feature_dim)
            labels: numpy array of shape (N,)
        """
        all_features = []
        all_labels = []
        
        iterator = tqdm(dataloader, desc="Extracting CLIP features") if show_progress else dataloader
        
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


def extract_clip_features(
    dataloader: DataLoader,
    model_name: str = "ViT-B/32",
    device: str = "cuda",
    save_path: str = None
) -> tuple:
    """
    Convenience function to extract CLIP features
    
    Args:
        dataloader: DataLoader with images
        model_name: CLIP model name
        device: Device to use
        save_path: Optional path to save features
    
    Returns:
        features: numpy array
        labels: numpy array
    """
    extractor = CLIPFeatureExtractor(model_name=model_name, device=device)
    features, labels = extractor.extract_from_dataloader(dataloader)
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_path, features=features, labels=labels)
        print(f"Features saved to {save_path}")
    
    return features, labels


def get_clip_transform(model_name: str = "ViT-B/32"):
    """
    Get CLIP's preprocessing transform
    
    This is useful when you need to preprocess images before extraction.
    """
    if not CLIP_AVAILABLE:
        raise ImportError("CLIP is not installed")
    
    _, preprocess = clip.load(model_name, device="cpu")
    return preprocess


if __name__ == "__main__":
    # Quick test
    print("Testing CLIP Feature Extractor...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # Create extractor
    extractor = CLIPFeatureExtractor(device=device)
    
    # Test with random input
    dummy_input = torch.randn(4, 3, 224, 224)
    features = extractor.extract(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {features.shape}")
    print(f"Feature dim: {extractor.feature_dim}")
    print("CLIP Feature Extractor test passed!")
