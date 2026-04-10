"""
Utility functions and dataset classes for brain imaging models.
"""
import os
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
from typing import TypeVar
import random
from scipy.ndimage import rotate, zoom
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

T = TypeVar('T', bound=nn.Module)

FEATS = [
    "Sex",
    "Age",
    "INR_recent",
    "INR_weighted",
    "PT_recent",
    "PT_weighted",
    "aPTT_recent",
    "aPTT_weighted",
    "plat_recent",
    "plat_weighted",
    "antiXa_recent",
    "antiXa_weighted",
    "hemostasis_crystalloid",
    "vasopressor",
    "vasodilator",
    "statin",
    "beta_blocker",
    "sedative",
    "anticoag_any",
    "opioid",
    "loop_diuretic",
    "corticosteroid",
    "neuromuscular_blocker",
    "anti_seizure",
    "ace_inhibitor",
    "calcium_channel_blocker",
    "antiplatelet_cox",
    "antipyretic",
    "antiplatelet_any",
    "antifibrinolytic",
    "anticoag_reversal",
    "anticoag_heparin",
    "carbonic_anhydrase_inhibitor",
]


class VolumeAugmenter:
    """Handles data augmentation for 3D medical volumes."""
    
    AUGMENTATION_LEVELS = {
        'light': {'angle': 5, 'brightness': 0, 'contrast': 0, 'noise': 0.01, 'scale': False},
        'medium': {'angle': 15, 'brightness': 0.1, 'contrast': 0.1, 'noise': 0.02, 'scale': True},
        'heavy': {'angle': 15, 'brightness': 0.15, 'contrast': 0.15, 'noise': 0.03, 'scale': True}
    }
    
    def __init__(self, aug_level: str = 'medium'):
        """
        Args:
            aug_level: One of 'light', 'medium', or 'heavy'
        """
        if aug_level not in self.AUGMENTATION_LEVELS:
            raise ValueError(f"aug_level must be one of {list(self.AUGMENTATION_LEVELS.keys())}")
        self.params = self.AUGMENTATION_LEVELS[aug_level]
    
    def __call__(self, volume: np.ndarray) -> np.ndarray:
        """
        Apply augmentations to volume in [0,1] space.
        
        Args:
            volume: (D, H, W) array in [0, 1]
            
        Returns:
            Augmented volume in [0, 1]
        """
        # Geometric transforms
        for ax in (1, 2):
            if random.random() > 0.5:
                volume = np.flip(volume, axis=ax).copy()
        
        angle = np.random.uniform(-self.params['angle'], self.params['angle'])
        volume = rotate(volume, angle, axes=(1, 2), reshape=False, order=1, mode='nearest')
        
        # Scaling
        if self.params['scale'] and random.random() > 0.5:
            scale = np.random.uniform(0.9, 1.1)
            volume = zoom(volume, [1.0, scale, scale], order=1, mode='nearest')
            d, h, w = volume.shape
            if h != 256 or w != 256:
                start_h, start_w = max(0, (h-256)//2), max(0, (w-256)//2)
                volume = volume[:, start_h:start_h+256, start_w:start_w+256]
                if volume.shape[1] < 256 or volume.shape[2] < 256:
                    pad_h = (256 - volume.shape[1]) // 2
                    pad_w = (256 - volume.shape[2]) // 2
                    volume = np.pad(
                        volume, 
                        ((0, 0), (pad_h, 256-volume.shape[1]-pad_h), 
                         (pad_w, 256-volume.shape[2]-pad_w)), 
                        mode='edge'
                    )
        
        # Intensity transforms
        if self.params['brightness'] > 0 and random.random() > 0.5:
            volume = volume + np.random.uniform(-self.params['brightness'], self.params['brightness'])

        if self.params['contrast'] > 0 and random.random() > 0.5:
            contrast = np.random.uniform(1-self.params['contrast'], 1+self.params['contrast'])
            mean = volume.mean()
            volume = (volume - mean) * contrast + mean
        
        # Gamma correction (heavy augmentation only)
        if self.params['noise'] >= 0.03 and random.random() > 0.5:
            gamma = np.random.uniform(0.8, 1.2)
            vmin = volume.min()
            vmax = volume.max()
            if vmax > vmin:  # avoid divide-by-zero
                v = (volume - vmin) / (vmax - vmin)
                v = np.power(v, gamma)
                volume = v * (vmax - vmin) + vmin
            else:
                volume = np.zeros_like(volume)
            
        # Add noise
        volume = volume + np.random.normal(0, self.params['noise'], volume.shape)
        
        return np.clip(volume, 0, 1)


class ScanNoteDataset(Dataset):
    """Dataset for CT scans with clinical note embeddings."""
    
    def __init__(self, patient_ids, labels, impression_embeds, data_dir, augment = False, aug_level = 'medium'):
        self.patient_ids = patient_ids
        self.labels = labels
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.augmenter = VolumeAugmenter(aug_level) if augment else None
        
        self.impressions = torch.tensor(impression_embeds, dtype=torch.float32)

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx: int):
        patient_id = self.patient_ids[idx]
        label = self.labels[idx]
        impression = self.impressions[idx]
        scan_path = self.data_dir / f"{patient_id}.npz"
        
        # Load volume
        with np.load(scan_path, mmap_mode='r') as data:
            volume = data['volume'][:].astype(np.float32)
        
        # Step 1: Normalize to [0, 1]
        volume = volume / 255.0
        
        # Step 2: Apply augmentations (before z-score)
        if self.augment and self.augmenter is not None:
            volume = self.augmenter(volume)
        
        # Step 3: Z-score normalize for training stability
        volume = (volume - volume.mean()) / (volume.std() + 1e-8)
        
        return torch.from_numpy(volume).float(), impression, label


class Scan3DDataset(Dataset):
    """Dataset for 3D CT scans with tabular clinical data."""
    
    def __init__(self, patient_ids, labels, tabular, data_dir, augment = False, aug_level = 'medium'):
        self.patient_ids = patient_ids
        self.labels = labels
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.augmenter = VolumeAugmenter(aug_level) if augment else None

        # Handle both pandas DataFrame and numpy array
        if hasattr(tabular, 'values'):
            self.tabular = torch.tensor(tabular.values, dtype=torch.float32)
        else:
            self.tabular = torch.tensor(tabular, dtype=torch.float32)
    
    def __len__(self):
        return len(self.patient_ids)
    
    def __getitem__(self, idx: int): # type: ignore
        patient_id = self.patient_ids[idx]
        label = self.labels[idx]
        tabular = self.tabular[idx]
        scan_path = self.data_dir / f"{patient_id}.npz"
        
        # Load volume
        with np.load(scan_path, mmap_mode='r') as data:
            volume = data['volume'][:].astype(np.float32)
        
        # Step 1: Normalize to [0, 1]
        volume = volume / 255.0
        
        # Step 2: Apply augmentations (before z-score)
        if self.augment and self.augmenter is not None:
            volume = self.augmenter(volume)
        
        # Step 3: Z-score normalize for training stability
        volume = (volume - volume.mean()) / (volume.std() + 1e-8)
        
        return {'img': torch.from_numpy(volume).float(), 'tab': tabular}, label


def show_side_by_side(x, recon, diff_thresh: float = 0.2):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    if isinstance(recon, torch.Tensor):
        recon = recon.detach().cpu().numpy()
    
    # Ensure depth is dimension 0
    if x.ndim == 4:  # (C, D, H, W)
        x = x[0]
        recon = recon[0]

    D = x.shape[0]
    slices = [0, D // 2, D - 1]

    fig, axes = plt.subplots(3, 4, figsize=(7, 10))
    for i, s in enumerate(slices):
        axes[i, 0].imshow(x[s], cmap='gray')
        axes[i, 0].set_title(f"Original {s}")
        axes[i, 0].axis('off')

        axes[i, 1].imshow(recon[s], cmap='gray')
        axes[i, 1].set_title(f"Recon {s}")
        axes[i, 1].axis('off')

        axes[i, 2].imshow(x[s] - recon[s], cmap='gray')
        axes[i, 2].set_title(f"Diff {s}")
        axes[i, 2].axis('off')

        axes[i, 3].imshow((x[s] - recon[s]) >= diff_thresh, cmap='gray')
        axes[i, 3].set_title(f"Diff > {diff_thresh} {s}")
        axes[i, 3].axis('off')

    plt.tight_layout()
    plt.show()


def load_from_checkpoint(model_class, ckpt_path, device = "cuda:5", **model_kwargs):
    """Load a model from a checkpoint file."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
    
    # Load checkpoint
    checkpoint = torch.load(f=ckpt_path, map_location=device)
    
    # Handle both state_dict-only checkpoints and full checkpoints
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    # Instantiate model with provided kwargs
    model = model_class(**model_kwargs)
    model.load_state_dict(state_dict)
    return model.to(device)


# ============================================================================
# Training utilities
# ============================================================================

def setup_ddp():
    """Initialize distributed data parallel training."""
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    from torch.distributed import init_process_group
    init_process_group(backend="nccl")


def compute_auc(preds, labels):
    """
    Compute ROC-AUC score from predictions and labels.
    
    Args:
        preds: List of prediction tensors or single tensor
        labels: List of label tensors or single tensor
        
    Returns:
        AUC score (float) or NaN if only one class present
    """
    if isinstance(preds, list):
        all_preds = torch.cat(preds).squeeze(-1).numpy()
    else:
        all_preds = preds.squeeze(-1).numpy() if preds.dim() > 1 else preds.numpy()
    
    if isinstance(labels, list):
        all_labels = torch.cat(labels).numpy()
    else:
        all_labels = labels.numpy()
    
    try:
        return roc_auc_score(all_labels, all_preds)
    except ValueError:
        return float('nan')  # Only one class present


def get_local_rank():
    """Get the local rank for DDP training."""
    return int(os.environ.get("LOCAL_RANK", 0))
