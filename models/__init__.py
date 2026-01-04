"""
Models package for NFT Forgery Detection
"""

from .fatformer_wrapper import (
    FatFormerConfig,
    FatFormerForNFT,
    create_fatformer
)

__all__ = [
    'FatFormerConfig',
    'FatFormerForNFT',
    'create_fatformer',
]
