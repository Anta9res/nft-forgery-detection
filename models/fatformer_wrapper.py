"""
fatformer_wrapper.py
FatFormer wrapper for NFT Forgery Detection project

Wraps the official FatFormer implementation for easy use in our pipeline
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
from typing import Optional, Dict, Any
from argparse import Namespace

# FatFormer directory path
FATFORMER_DIR = Path(__file__).parent / "fatformer"


class FatFormerConfig:
    """Configuration for FatFormer model"""
    
    def __init__(
        self,
        backbone: str = "CLIP:ViT-B/16",
        num_classes: int = 2,
        num_vit_adapter: int = 3,
        num_context_embedding: int = 8,
        init_context_embedding: str = "This_picture_seems_to_represent_something_that_is",
        hidden_dim: int = 768,
        clip_vision_width: int = 768,  # ViT-B/16: 768, ViT-L/14: 1024
        frequency_encoder_layer: int = 2,
        decoder_layer: int = 4,
        num_heads: int = 12,
    ):
        self.backbone = backbone
        self.num_classes = num_classes
        self.num_vit_adapter = num_vit_adapter
        self.num_context_embedding = num_context_embedding
        self.init_context_embedding = init_context_embedding
        self.hidden_dim = hidden_dim
        self.clip_vision_width = clip_vision_width
        self.frequency_encoder_layer = frequency_encoder_layer
        self.decoder_layer = decoder_layer
        self.num_heads = num_heads
    
    def to_args(self) -> Namespace:
        """Convert config to argparse.Namespace for FatFormer compatibility"""
        return Namespace(**vars(self))
    
    @classmethod
    def vit_b16(cls) -> "FatFormerConfig":
        """Config for ViT-B/16 backbone"""
        return cls(
            backbone="CLIP:ViT-B/16",
            clip_vision_width=768,
            num_vit_adapter=3,
        )
    
    @classmethod
    def vit_l14(cls) -> "FatFormerConfig":
        """Config for ViT-L/14 backbone"""
        return cls(
            backbone="CLIP:ViT-L/14",
            clip_vision_width=1024,
            num_vit_adapter=3,
        )


class FatFormerForNFT(nn.Module):
    """
    FatFormer wrapper for NFT Forgery Detection
    
    This wraps the official FatFormer implementation and provides:
    - Easy model construction
    - Checkpoint loading/saving
    - Training/evaluation mode handling
    """
    
    def __init__(self, config: Optional[FatFormerConfig] = None):
        super().__init__()
        
        if config is None:
            config = FatFormerConfig.vit_b16()
        
        self.config = config
        
        # Import and build FatFormer model using absolute path
        # Avoid conflict with project's models package
        self.model = self._build_fatformer_model(config.to_args())
        
        # Initialize training mode (freeze backbone)
        self._init_training_mode()
    
    def _build_fatformer_model(self, args):
        """Build FatFormer model from fatformer submodule using importlib"""
        import importlib.util
        
        # Path to FatFormer's models/__init__.py
        fatformer_models_init = FATFORMER_DIR / "models" / "__init__.py"
        
        if not fatformer_models_init.exists():
            raise FileNotFoundError(f"FatFormer models not found at {fatformer_models_init}")
        
        # Add FatFormer to sys.path for its internal imports
        fatformer_path = str(FATFORMER_DIR)
        original_path = sys.path.copy()
        
        try:
            # Insert at beginning to override project's models package
            if fatformer_path in sys.path:
                sys.path.remove(fatformer_path)
            sys.path.insert(0, fatformer_path)
            
            # Clear cached 'models' module if exists
            modules_to_remove = [k for k in sys.modules.keys() if k == 'models' or k.startswith('models.')]
            for mod in modules_to_remove:
                del sys.modules[mod]
            
            # Now import FatFormer's models package
            from models import build_model
            model = build_model(args)
            
        finally:
            # Restore sys.path
            sys.path = original_path
            
            # Clear FatFormer's models from cache to avoid conflicts later
            modules_to_remove = [k for k in sys.modules.keys() if k == 'models' or k.startswith('models.')]
            for mod in modules_to_remove:
                del sys.modules[mod]
        
        return model
    
    def _init_training_mode(self):
        """Initialize training mode - call after model creation"""
        self._freeze_backbone()
    
    def _freeze_backbone(self):
        """Freeze CLIP backbone, only train adapter and LGA"""
        # Freeze CLIP visual encoder except adapters
        for name, param in self.model.named_parameters():
            # Keep adapter parameters trainable
            if "forgery_aware_adapter" in name:
                param.requires_grad = True
            # Keep LGA parameters trainable
            elif "language_guided_alignment" in name:
                param.requires_grad = True
            # Keep text-guided interactor trainable
            elif "text_guided_interactor" in name:
                param.requires_grad = True
            elif "norm1" in name or "norm2" in name:
                param.requires_grad = True
            elif "linear1" in name or "linear2" in name:
                param.requires_grad = True
            # Keep context embedding trainable
            elif "ctx" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
    
    def get_trainable_params(self):
        """Get trainable parameters for optimizer"""
        return [p for p in self.parameters() if p.requires_grad]
    
    def get_num_trainable_params(self) -> int:
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_num_total_params(self) -> int:
        """Count total parameters"""
        return sum(p.numel() for p in self.parameters())
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            images: Batch of images [B, 3, H, W]
            
        Returns:
            logits: Classification logits [B, 2]
        """
        return self.model(images)
    
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        """
        Get predictions (probabilities)
        
        Args:
            images: Batch of images [B, 3, H, W]
            
        Returns:
            probs: Probability of fake class [B]
        """
        with torch.no_grad():
            logits = self.forward(images)
            probs = torch.softmax(logits, dim=1)[:, 1]  # Probability of fake
        return probs
    
    def save_checkpoint(self, path: str, optimizer=None, epoch: int = 0, 
                        best_acc: float = 0.0):
        """Save model checkpoint"""
        checkpoint = {
            'model': self.model.state_dict(),
            'config': vars(self.config),
            'epoch': epoch,
            'best_acc': best_acc,
        }
        if optimizer is not None:
            checkpoint['optimizer'] = optimizer.state_dict()
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str, load_optimizer: bool = False):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location='cpu')
        self.model.load_state_dict(checkpoint['model'], strict=False)
        print(f"Loaded checkpoint from {path}")
        
        if load_optimizer and 'optimizer' in checkpoint:
            return checkpoint.get('optimizer'), checkpoint.get('epoch', 0), checkpoint.get('best_acc', 0)
        return None, checkpoint.get('epoch', 0), checkpoint.get('best_acc', 0)


def create_fatformer(
    backbone: str = "ViT-B/16",
    pretrained_path: Optional[str] = None,
    device: str = "cuda"
) -> FatFormerForNFT:
    """
    Factory function to create FatFormer model
    
    Args:
        backbone: "ViT-B/16" or "ViT-L/14"
        pretrained_path: Path to pretrained checkpoint
        device: Device to load model on
    
    Returns:
        FatFormerForNFT model
    """
    if backbone == "ViT-B/16":
        config = FatFormerConfig.vit_b16()
    elif backbone == "ViT-L/14":
        config = FatFormerConfig.vit_l14()
    else:
        raise ValueError(f"Unknown backbone: {backbone}")
    
    model = FatFormerForNFT(config)
    
    if pretrained_path:
        model.load_checkpoint(pretrained_path)
    
    model = model.to(device)
    return model


if __name__ == "__main__":
    # Test FatFormer wrapper
    print("Testing FatFormer wrapper...")
    
    # Check if pytorch_wavelets is installed
    try:
        import pytorch_wavelets
        print("pytorch_wavelets installed: OK")
    except ImportError:
        print("ERROR: pytorch_wavelets not installed!")
        print("Please install with: pip install pytorch_wavelets")
        sys.exit(1)
    
    # Create model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    try:
        print("\nCreating FatFormer with ViT-B/16...")
        model = create_fatformer(backbone="ViT-B/16", device=device)
        
        print(f"Total parameters: {model.get_num_total_params():,}")
        print(f"Trainable parameters: {model.get_num_trainable_params():,}")
        
        # Test forward pass
        print("\nTesting forward pass...")
        dummy_input = torch.randn(2, 3, 224, 224).to(device)
        
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"Input shape: {dummy_input.shape}")
        print(f"Output shape: {output.shape}")
        print(f"Output logits: {output}")
        
        # Test prediction
        probs = model.predict(dummy_input)
        print(f"Fake probabilities: {probs}")
        
        print("\n✅ FatFormer wrapper test PASSED!")
        
    except Exception as e:
        print(f"\n❌ FatFormer wrapper test FAILED: {e}")
        import traceback
        traceback.print_exc()
