"""
Baseline models for NFT Forgery Detection
"""

from .clip_extractor import CLIPFeatureExtractor, extract_clip_features
from .resnet_extractor import ResNet50FeatureExtractor, extract_resnet_features

__all__ = [
    'CLIPFeatureExtractor',
    'ResNet50FeatureExtractor',
    'extract_clip_features',
    'extract_resnet_features',
]
