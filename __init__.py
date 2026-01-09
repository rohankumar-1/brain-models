"""
Brain Models - A collection of neural network models for brain imaging analysis.

This package provides various architectures including:
- VAE models (basic, SE-Net, EfficientNet)
- Vision Transformers
- Temporal dynamics models
- Classification models
"""

from .senet import VAEWithClassifier as SEVAEClassifier, VAE as SEVAE
from .simplevae import VAEWithClassifier as SimpleVAEClassifier
from .temporal import LatentDynamicsModel
from .efficientnet import EfficientClassifier, EfficientNetVAE as EfficientVAE, EfficientNet
from .vit import (
    VisionTransformer3D as ViT,
    ViTClassifier,
    vit_small,
    vit_tiny,
    vit_base,
    vit_large,
)
from .utils import (
    show_side_by_side, 
    Scan3DDataset, 
    ScanNoteDataset, 
    load_from_checkpoint,
    setup_ddp,
    compute_auc,
    get_local_rank,
)
from .losses import ContrastiveLoss

__all__ = [
    'SEVAEClassifier',
    'SEVAE',
    'SimpleVAEClassifier',
    'LatentDynamicsModel',
    'EfficientClassifier',
    'EfficientVAE',
    'EfficientNet',
    'ViT',
    'VisionTransformer3D',
    'ViTClassifier',
    'vit_small',
    'vit_tiny',
    'vit_base',
    'vit_large',
    'show_side_by_side',
    'Scan3DDataset',
    'ScanNoteDataset',
    'ContrastiveLoss',
    'load_from_checkpoint',
    'setup_ddp',
    'compute_auc',
    'get_local_rank',
]

# Alias for backward compatibility
VisionTransformer3D = ViT
