import torch
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
import random
from scipy.ndimage import rotate,  zoom
import matplotlib.pyplot as plt
import random


class ScanNoteDataset(Dataset):
    def __init__(self, patient_ids, labels, impression_embeds, data_dir, augment=False, aug_level='medium'):
        self.patient_ids = patient_ids
        self.labels = labels
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.aug_level = aug_level

        self.impressions = torch.tensor(self.impression_embeds)
        
        # Pre-compute augmentation parameters
        self.aug_params = {
            'light': {'angle': 5, 'brightness': 0, 'contrast': 0, 'noise': 0.01, 'scale': False},
            'medium': {'angle': 15, 'brightness': 0.1, 'contrast': 0.1, 'noise': 0.02, 'scale': True},
            'heavy': {'angle': 15, 'brightness': 0.15, 'contrast': 0.15, 'noise': 0.03, 'scale': True}
        }[aug_level]

    def __len__(self):
        return len(self.patient_ids)

    def _augment(self, volume):
        """Apply augmentations in [0,1] space."""
        params = self.aug_params
        
        # Geometric transforms
        for ax in (1, 2):
            if random.random() > 0.5:
                volume = np.flip(volume, axis=ax).copy()
        
        angle = np.random.uniform(-params['angle'], params['angle'])
        volume = rotate(volume, angle, axes=(1, 2), reshape=False, order=1, mode='nearest')
        
        # Scaling
        if params['scale'] and random.random() > 0.5:
            scale = np.random.uniform(0.9, 1.1)
            volume = zoom(volume, [1.0, scale, scale], order=1, mode='nearest')
            d, h, w = volume.shape
            if h != 256 or w != 256:
                start_h, start_w = max(0, (h-256)//2), max(0, (w-256)//2)
                volume = volume[:, start_h:start_h+256, start_w:start_w+256]
                if volume.shape[1] < 256 or volume.shape[2] < 256:
                    pad_h = (256 - volume.shape[1]) // 2
                    pad_w = (256 - volume.shape[2]) // 2
                    volume = np.pad(volume, ((0,0), (pad_h, 256-volume.shape[1]-pad_h), 
                                            (pad_w, 256-volume.shape[2]-pad_w)), mode='edge')
        
        # Intensity transforms
        if params['brightness'] > 0 and random.random() > 0.5:
            volume = volume + np.random.uniform(-params['brightness'], params['brightness'])

        if params['contrast'] > 0 and random.random() > 0.5:
            contrast = np.random.uniform(1-params['contrast'], 1+params['contrast'])
            mean = volume.mean()
            volume = (volume - mean) * contrast + mean
        
        if self.aug_level == 'heavy' and random.random() > 0.5:
            gamma = np.random.uniform(0.8, 1.2)
            vmin = volume.min()
            vmax = volume.max()
            if vmax > vmin:  # avoid divide-by-zero
                v = (volume - vmin) / (vmax - vmin)
            else:
                v = np.zeros_like(volume)
        
            # gamma transform
            v = np.power(v, gamma)
        
            # shift back to original range
            volume = v * (vmax - vmin) + vmin
            # volume = np.power(volume, gamma)
            
        volume = volume + np.random.normal(0, params['noise'], volume.shape)
        
        return np.clip(volume, 0, 1)
    
    def __getitem__(self, idx):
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
        if self.augment:
            volume = self._augment(volume)
        
        # Step 3: Z-score normalize for training stability
        volume = (volume - volume.mean()) / (volume.std() + 1e-8)
        
        return torch.from_numpy(volume).float(), impression, label
        


class Scan3DDataset(Dataset):
    def __init__(self, patient_ids, labels, tabular, data_dir, augment=False, aug_level='medium'):
        self.patient_ids = patient_ids
        self.labels = labels
        self.tabular = tabular
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.aug_level = aug_level

        self.tabular = torch.tensor(self.tabular.values)
        
        # Pre-compute augmentation parameters
        self.aug_params = {
            'light': {'angle': 5, 'brightness': 0, 'contrast': 0, 'noise': 0.01, 'scale': False},
            'medium': {'angle': 15, 'brightness': 0.1, 'contrast': 0.1, 'noise': 0.02, 'scale': True},
            'heavy': {'angle': 15, 'brightness': 0.15, 'contrast': 0.15, 'noise': 0.03, 'scale': True}
        }[aug_level]
    
    def __len__(self):
        return len(self.patient_ids)
    
    def _augment(self, volume):
        """Apply augmentations in [0,1] space."""
        params = self.aug_params
        
        # Geometric transforms
        for ax in (1, 2):
            if random.random() > 0.5:
                volume = np.flip(volume, axis=ax).copy()
        
        angle = np.random.uniform(-params['angle'], params['angle'])
        volume = rotate(volume, angle, axes=(1, 2), reshape=False, order=1, mode='nearest')
        
        # Scaling
        if params['scale'] and random.random() > 0.5:
            scale = np.random.uniform(0.9, 1.1)
            volume = zoom(volume, [1.0, scale, scale], order=1, mode='nearest')
            d, h, w = volume.shape
            if h != 256 or w != 256:
                start_h, start_w = max(0, (h-256)//2), max(0, (w-256)//2)
                volume = volume[:, start_h:start_h+256, start_w:start_w+256]
                if volume.shape[1] < 256 or volume.shape[2] < 256:
                    pad_h = (256 - volume.shape[1]) // 2
                    pad_w = (256 - volume.shape[2]) // 2
                    volume = np.pad(volume, ((0,0), (pad_h, 256-volume.shape[1]-pad_h), 
                                            (pad_w, 256-volume.shape[2]-pad_w)), mode='edge')
        
        # Intensity transforms
        if params['brightness'] > 0 and random.random() > 0.5:
            volume = volume + np.random.uniform(-params['brightness'], params['brightness'])

        if params['contrast'] > 0 and random.random() > 0.5:
            contrast = np.random.uniform(1-params['contrast'], 1+params['contrast'])
            mean = volume.mean()
            volume = (volume - mean) * contrast + mean
        
        if self.aug_level == 'heavy' and random.random() > 0.5:
            gamma = np.random.uniform(0.8, 1.2)
            vmin = volume.min()
            vmax = volume.max()
            if vmax > vmin:  # avoid divide-by-zero
                v = (volume - vmin) / (vmax - vmin)
            else:
                v = np.zeros_like(volume)
        
            # gamma transform
            v = np.power(v, gamma)
        
            # shift back to original range
            volume = v * (vmax - vmin) + vmin
            # volume = np.power(volume, gamma)
            
        volume = volume + np.random.normal(0, params['noise'], volume.shape)
        
        return np.clip(volume, 0, 1)
    
    def __getitem__(self, idx):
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
        if self.augment:
            volume = self._augment(volume)
        
        # Step 3: Z-score normalize for training stability
        volume = (volume - volume.mean()) / (volume.std() + 1e-8)
        
        return torch.from_numpy(volume).float(), tabular, label



# def random_flip(volume, axes=(1, 2)):
#     """Randomly flip volume along specified axes."""
#     for ax in axes:
#         if random.random() > 0.5:
#             volume = np.flip(volume, axis=ax)
#     return volume

# def random_rotate(volume, max_angle=5):
#     """Randomly rotate volume by up to max_angle degrees."""
#     angle = np.random.uniform(-max_angle, max_angle)
#     return rotate(volume, angle, axes=(1, 2), reshape=False, order=1)

# def add_noise(volume, sigma=0.02):
#     """Add Gaussian noise, keep in [0, 1]."""
#     volume = volume + np.random.normal(0, sigma, size=volume.shape)
#     return np.clip(volume, 0, 1)

# def vae_transform(volume):
#     """Apply all augmentations in [0, 1] space."""
#     volume = random_flip(volume)
#     volume = random_rotate(volume)
#     volume = add_noise(volume, sigma=0.02)
#     return volume

# import numpy as np
# from scipy.ndimage import rotate, zoom
# import random

# def vae_transform_new(volume, level='medium'):
#     """
#     Apply augmentations to 3D CT volume in [0,1] space.
#     Args:
#         volume: (D, H, W) array in [0, 1]
#         level: 'light', 'medium', or 'heavy'
#     """
#     # Geometric transforms
#     for ax in (1, 2):
#         if random.random() > 0.5:
#             volume = np.flip(volume, axis=ax).copy()
    
#     max_angle = {'light': 5, 'medium': 10, 'heavy': 15}[level]
#     angle = np.random.uniform(-max_angle, max_angle)
#     volume = rotate(volume, angle, axes=(1, 2), reshape=False, order=1, mode='nearest')
    
#     # Scaling (medium/heavy only)
#     if level in ['medium', 'heavy'] and random.random() > 0.5:
#         scale = np.random.uniform(0.9, 1.1)
#         volume = zoom(volume, [1.0, scale, scale], order=1, mode='nearest')
#         d, h, w = volume.shape
#         if h != 256 or w != 256:
#             # Crop or pad to 256x256
#             start_h, start_w = max(0, (h-256)//2), max(0, (w-256)//2)
#             volume = volume[:, start_h:start_h+256, start_w:start_w+256]
#             if volume.shape[1] < 256 or volume.shape[2] < 256:
#                 pad_h = (256 - volume.shape[1]) // 2
#                 pad_w = (256 - volume.shape[2]) // 2
#                 volume = np.pad(volume, ((0,0), (pad_h, 256-volume.shape[1]-pad_h), 
#                                         (pad_w, 256-volume.shape[2]-pad_w)), mode='edge')
    
#     # Intensity transforms
#     brightness_range = {'light': 0, 'medium': 0.1, 'heavy': 0.15}[level]
#     contrast_range = {'light': 0, 'medium': 0.1, 'heavy': 0.15}[level]
#     noise_sigma = {'light': 0.01, 'medium': 0.02, 'heavy': 0.03}[level]
    
#     if brightness_range > 0 and random.random() > 0.5:
#         volume = volume + np.random.uniform(-brightness_range, brightness_range)
    
#     if contrast_range > 0 and random.random() > 0.5:
#         contrast = np.random.uniform(1-contrast_range, 1+contrast_range)
#         mean = volume.mean()
#         volume = (volume - mean) * contrast + mean
    
#     if level == 'heavy' and random.random() > 0.5:
#         gamma = np.random.uniform(0.8, 1.2)
#         volume = np.power(volume, gamma)
    
#     volume = volume + np.random.normal(0, noise_sigma, volume.shape)
    
#     return np.clip(volume, 0, 1)


    
# class Scan3DDataset(Dataset):
#     def __init__(self, patient_ids, labels, data_dir, transform=None, split='train'):
#         """
#         Args:
#             patient_ids: list of patient IDs
#             labels: list of hematoma labels (0 or 1)
#             data_dir: path to directory with .npz files
#             transform: whether to apply augmentations
#             split: 'train', 'val', or 'test'
#         """
#         self.patient_ids = patient_ids
#         self.data_dir = Path(data_dir)
#         self.labels = labels
#         self.split = split
#         self.transform = transform
    
#     def __len__(self):
#         return len(self.patient_ids)
    
#     def __getitem__(self, idx):
#         patient_id = self.patient_ids[idx]
#         label = self.labels[idx]
#         scan_path = self.data_dir / f"{patient_id}.npz"
        
#         # Load volume
#         with np.load(scan_path, mmap_mode='r') as data:
#             volume = data['volume'][:].astype(np.float32)
        
#         # Step 1: Normalize to [0, 1]
#         volume = volume / 255.0
        
#         # Step 2: Apply augmentations (before z-score)
#         if self.transform is not None:
#             volume = vae_transform_new(volume, level=self.transform)
        
#         # Step 3: Z-score normalize for training stability
#         volume = (volume - volume.mean()) / (volume.std() + 1e-8)
        
#         return torch.from_numpy(volume).float(), label


def show_side_by_side(x, recon, diff_thresh=0.2):
    """ given x, recon, show side by side of 1st slice, middle slice, last slice """
    
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    if isinstance(recon, torch.Tensor):
        recon = recon.detach().cpu().numpy()
    
    # x and recon shape: (C, D, H, W) or (D,H,W) -> make sure depth is dim 0
    if x.ndim == 4:  # (C,D,H,W)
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