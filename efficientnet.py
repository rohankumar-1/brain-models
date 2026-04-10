import torch
import torch.nn as nn
import torch.nn.functional as F

class InstanceNormAffine(nn.Module):
    """InstanceNorm with learnable affine parameters"""
    def __init__(self, num_channels, eps=1e-5):
        super().__init__()
        self.instance_norm = nn.InstanceNorm2d(num_channels, affine=True, eps=eps)
    
    def forward(self, x):
        return self.instance_norm(x)

class LayerNormConv2d(nn.Module):
    """LayerNorm for 2D convolutions: normalizes over channels"""
    def __init__(self, num_channels, eps=1e-5):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(num_channels, 1, 1))
    
    def forward(self, x):
        # x shape: (B, C, H, W)
        # Normalize over channel dimension
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / (var + self.eps).sqrt()
        x = x * self.gamma + self.beta
        return x


class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation block"""
    def __init__(self, channels, reduction=4):
        super().__init__()
        reduced_channels = max(1, channels // reduction)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced_channels, 1),
            nn.SiLU(),
            nn.Conv2d(reduced_channels, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return x * self.se(x)


class DepthwiseConv2_5D(nn.Module):
    """
    2.5D convolution: process spatial (H,W) with 2D conv, 
    then aggregate depth dimension with learned 1D convolutions.
    Better for sparse depth (15 slices) than full 3D.
    """
    def __init__(self, channels, kernel_size=3, padding=1):
        super().__init__()
        # Spatial convolution (per-slice)
        self.spatial_conv = nn.Conv2d(
            channels, channels, 
            kernel_size=kernel_size, 
            padding=padding, 
            groups=channels,  # depthwise
            bias=False
        )
        
        # Depth convolution: treat slices as a 1D sequence
        # Input shape for depth conv: (B, C, H, W) where we treat as (B*H*W, C, 1, 15)
        self.depth_conv = nn.Conv1d(
            channels, channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=False
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) where first 15 channels represent 15 slices
        """
        B, C, H, W = x.shape
        
        # Spatial processing
        x = self.spatial_conv(x)
        
        # Reshape for depth processing: (B, C, H, W) → (B, H, W, C) → (B*H*W, C, 15)
        # Treat each (h,w) location across all slices as a sequence
        x = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        x = x.reshape(B * H * W, C, 1)  # Prepare for 1D conv
        
        # Actually, better approach: reshape to treat slices as sequence
        # Assuming input channels = 15 (one per slice), we want to mix them
        x = x.squeeze(-1)  # (B*H*W, C)
        
        # Apply 1D convolution along "slice" dimension
        # Reshape to (B*H*W, C, 1) for Conv1d
        x = x.unsqueeze(-1)  # (B*H*W, C, 1)
        x = self.depth_conv(x)  # Still (B*H*W, C, 1)
        x = x.squeeze(-1)  # (B*H*W, C)
        
        # Reshape back
        x = x.reshape(B, H, W, C)
        x = x.permute(0, 3, 1, 2)  # (B, C, H, W)
        
        return x


class MBConvBlock(nn.Module):
    """Mobile Inverted Bottleneck with GroupNorm"""
    def __init__(self, in_channels, out_channels, expansion=6, stride=1, kernel_size=3, use_se=True, use_depth_conv=True):
        super().__init__()
        self.stride = stride
        self.use_residual = (stride == 1 and in_channels == out_channels)
        
        expanded_channels = in_channels * expansion
        
        layers = []
        
        # Expansion phase
        if expansion != 1:
            layers.extend([
                nn.Conv2d(in_channels, expanded_channels, 1, bias=False),
                InstanceNormAffine(expanded_channels),
                nn.SiLU()
            ])
        
        # Depthwise convolution
        layers.extend([
            nn.Conv2d(expanded_channels, expanded_channels, kernel_size,
                     stride=stride, padding=kernel_size//2, groups=expanded_channels, bias=False),
            InstanceNormAffine(expanded_channels),
            nn.SiLU()
        ])
        
        # Squeeze-and-Excitation
        if use_se:
            layers.append(SqueezeExcitation(expanded_channels))
        
        # Projection phase
        layers.extend([
            nn.Conv2d(expanded_channels, out_channels, 1, bias=False),
            InstanceNormAffine(out_channels),
        ])
        
        self.conv = nn.Sequential(*layers)
    
    def forward(self, x):
        out = self.conv(x)
        if self.use_residual:
            return x + out
        return out


class EfficientNetEncoder(nn.Module):
    """Improved EfficientNet Encoder: better stride schedule, GroupNorm, no SliceAttention"""
    def __init__(self, in_channels=15, latent_dim=512):
        super().__init__()
        
        # Stem: 256 → 128 (single stride=2)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1, bias=False),
            InstanceNormAffine(32),
            nn.SiLU()
        )
        
        # Stage 1: 128 (no downsampling, build features)
        self.stage1 = nn.Sequential(
            MBConvBlock(32, 32, expansion=1, stride=1),
            MBConvBlock(32, 32, expansion=1, stride=1),
            MBConvBlock(32, 32, expansion=1, stride=1)
        )
        
        # Stage 2: 128 → 64
        self.stage2 = nn.Sequential(
            MBConvBlock(32, 48, expansion=6, stride=2),
            MBConvBlock(48, 48, expansion=6, stride=1),
            MBConvBlock(48, 48, expansion=6, stride=1)
        )
        
        # Stage 3: 64 → 32
        self.stage3 = nn.Sequential(
            MBConvBlock(48, 64, expansion=6, stride=2),
            MBConvBlock(64, 64, expansion=6, stride=1),
            MBConvBlock(64, 64, expansion=6, stride=1)
        )
        
        # Stage 4: 32 (no downsampling, preserve spatial info)
        self.stage4 = nn.Sequential(
            MBConvBlock(64, 80, expansion=6, stride=1),
            MBConvBlock(80, 80, expansion=6, stride=1),
            MBConvBlock(80, 80, expansion=6, stride=1)
        )
        
        # Stage 5: 32 → 16
        self.stage5 = nn.Sequential(
            MBConvBlock(80, 112, expansion=6, stride=2),
            MBConvBlock(112, 112, expansion=6, stride=1),
            MBConvBlock(112, 112, expansion=6, stride=1)
        )
        
        # Stage 6: 16 (no downsampling)
        self.stage6 = nn.Sequential(
            MBConvBlock(112, 144, expansion=6, stride=1),
            MBConvBlock(144, 144, expansion=6, stride=1)
        )
        
        # Stage 7: 16 → 8
        self.stage7 = nn.Sequential(
            MBConvBlock(144, 192, expansion=6, stride=2),
            MBConvBlock(192, 192, expansion=6, stride=1)
        )
        
        # Bottleneck: 8 (compress to latent)
        self.bottleneck = nn.Sequential(
            MBConvBlock(192, 256, expansion=6, stride=1),
            MBConvBlock(256, 256, expansion=6, stride=1)
        )
        
        # Latent projection
        self.flatten_size = 256 * 8 * 8
        self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_size, latent_dim)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.stage7(x)
        x = self.bottleneck(x)
        
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        
        return mu, logvar


class EfficientNetDecoder(nn.Module):
    """Decoder: mirrors encoder structure"""
    def __init__(self, latent_dim=512, out_channels=15):
        super().__init__()
        
        # Projection from latent
        self.fc = nn.Linear(latent_dim, 256 * 8 * 8)
        
        # Bottleneck: 8
        self.bottleneck = nn.Sequential(
            MBConvBlock(256, 256, expansion=6, stride=1),
            MBConvBlock(256, 256, expansion=6, stride=1)
        )
        
        # Stage 7: 8 → 16
        self.upsample7 = nn.Sequential(
            nn.ConvTranspose2d(256, 192, kernel_size=4, stride=2, padding=1, bias=False),
            InstanceNormAffine(192),
            nn.SiLU()
        )
        self.stage7_up = nn.Sequential(
            MBConvBlock(192, 192, expansion=6, stride=1),
            MBConvBlock(192, 192, expansion=6, stride=1)
        )
        
        # Stage 6: 16 (no upsample)
        self.stage6_up = nn.Sequential(
            MBConvBlock(192, 144, expansion=6, stride=1),
            MBConvBlock(144, 144, expansion=6, stride=1)
        )
        
        # Stage 5: 16 → 32
        self.upsample5 = nn.Sequential(
            nn.ConvTranspose2d(144, 112, kernel_size=4, stride=2, padding=1, bias=False),
            InstanceNormAffine(112),
            nn.SiLU()
        )
        self.stage5_up = nn.Sequential(
            MBConvBlock(112, 112, expansion=6, stride=1),
            MBConvBlock(112, 112, expansion=6, stride=1),
            MBConvBlock(112, 112, expansion=6, stride=1)
        )
        
        # Stage 4: 32 (no upsample)
        self.stage4_up = nn.Sequential(
            MBConvBlock(112, 80, expansion=6, stride=1),
            MBConvBlock(80, 80, expansion=6, stride=1),
            MBConvBlock(80, 80, expansion=6, stride=1)
        )
        
        # Stage 3: 32 → 64
        self.upsample3 = nn.Sequential(
            nn.ConvTranspose2d(80, 64, kernel_size=4, stride=2, padding=1, bias=False),
            InstanceNormAffine(64),
            nn.SiLU()
        )
        self.stage3_up = nn.Sequential(
            MBConvBlock(64, 64, expansion=6, stride=1),
            MBConvBlock(64, 64, expansion=6, stride=1),
            MBConvBlock(64, 64, expansion=6, stride=1)
        )
        
        # Stage 2: 64 → 128
        self.upsample2 = nn.Sequential(
            nn.ConvTranspose2d(64, 48, kernel_size=4, stride=2, padding=1, bias=False),
            InstanceNormAffine(48),
            nn.SiLU()
        )
        self.stage2_up = nn.Sequential(
            MBConvBlock(48, 48, expansion=6, stride=1),
            MBConvBlock(48, 48, expansion=6, stride=1),
            MBConvBlock(48, 48, expansion=6, stride=1)
        )
        
        # Stage 1: 128 (no upsample)
        self.stage1_up = nn.Sequential(
            MBConvBlock(48, 32, expansion=1, stride=1),
            MBConvBlock(32, 32, expansion=1, stride=1),
            MBConvBlock(32, 32, expansion=1, stride=1)
        )
        
        # Final upsample: 128 → 256
        self.upsample_final = nn.Sequential(
            nn.ConvTranspose2d(32, 32, kernel_size=4, stride=2, padding=1, bias=False),
            InstanceNormAffine(32),
            nn.SiLU()
        )
        
        # Output head
        self.output_head = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, out_channels, 1)
        )
        
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.ConvTranspose2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
    
    def forward(self, z):
        x = self.fc(z)
        x = x.view(x.size(0), 256, 8, 8)
        
        x = self.bottleneck(x)
        x = self.upsample7(x)
        x = self.stage7_up(x)
        x = self.stage6_up(x)
        x = self.upsample5(x)
        x = self.stage5_up(x)
        x = self.stage4_up(x)
        x = self.upsample3(x)
        x = self.stage3_up(x)
        x = self.upsample2(x)
        x = self.stage2_up(x)
        x = self.stage1_up(x)
        x = self.upsample_final(x)
        x = self.output_head(x)
        
        return x

class EfficientClassifierMT(nn.Module):
    """VAE + Multi-Task Classification"""
    
    def __init__(self, in_channels=16, latent_dim=256, tab_dim=12, 
                 num_tasks=3, vae_weight=1.0, clf_weight=0.1, 
                 shared_hidden_dim=64, task_hidden_dim=32):
        super().__init__()
        self.num_tasks = num_tasks
        self.vae_weight = vae_weight
        self.clf_weight = clf_weight
        
        # VAE components
        self.encoder = EfficientNetEncoder(in_channels, latent_dim)
        self.decoder = EfficientNetDecoder(latent_dim, in_channels)
        
        # Shared classification backbone
        self.shared_l1 = nn.Linear(latent_dim, shared_hidden_dim)
        self.norm1 = nn.LayerNorm(shared_hidden_dim)
        self.shared_dropout = nn.Dropout(0.3)
        self.shared_l2 = nn.Linear(shared_hidden_dim + tab_dim, shared_hidden_dim)
        self.norm2 = nn.LayerNorm(shared_hidden_dim)
        self.shared_dropout2 = nn.Dropout(0.2)
        
        # Task-specific heads (one per task)
        self.task_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(shared_hidden_dim, task_hidden_dim),
                nn.LayerNorm(task_hidden_dim),
                nn.ReLU(),
                nn.Linear(task_hidden_dim, 1)
            )
            for _ in range(num_tasks)
        ])
        
        self.task_names = [f"task_{i}" for i in range(num_tasks)]
    
    def set_task_names(self, names):
        """Set readable names for tasks (e.g., ['hematoma', 'edema', 'atrophy'])"""
        assert len(names) == self.num_tasks, f"Expected {self.num_tasks} names, got {len(names)}"
        self.task_names = names
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x, tab):
        # VAE forward
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decoder(z)

        # shared backbone
        t = F.relu(self.shared_l1(mu))
        t = self.norm1(t)
        t = self.shared_dropout(t)
        t = torch.cat((t, tab), dim=1)
        t = self.shared_l2(t)
        t = F.relu(t)
        t = self.norm2(t)
        t = self.shared_dropout2(t)

        # Task-specific predictions
        task_logits = {}
        for i, head in enumerate(self.task_heads):
            task_logits[self.task_names[i]] = head(t)
        
        return recon_x, mu, logvar, z, task_logits
    
    def loss(self, x, recon_x, mu, logvar, task_logits, task_labels, beta=1.0, pos_weights=None):
        """
        Args:
            task_labels: dict with keys matching task_names, values are label tensors
            pos_weights: dict or list of pos_weights for each task (default: 1.0 for all)
        """
        # Reconstruction loss
        recon_loss = F.l1_loss(recon_x, x, reduction='mean')
        
        # KL loss with minimum threshold
        kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        kl_per_dim = torch.maximum(kl_per_dim, torch.tensor(0.05).to(kl_per_dim.device))
        kl_loss = kl_per_dim.sum(dim=1).mean()
        
        vae_loss = recon_loss + beta * kl_loss
        
        # Multi-task classification loss
        clf_loss = 0.0
        task_losses = {}
        
        if pos_weights is None:
            pos_weights = {name: 1.0 for name in self.task_names}
        elif isinstance(pos_weights, (list, tuple)):
            pos_weights = {name: w for name, w in zip(self.task_names, pos_weights)}
        
        for task_name, logit in task_logits.items():
            if task_name not in task_labels:
                continue
            
            label = task_labels[task_name].to(logit.device).float()
            pos_weight = pos_weights.get(task_name, 1.0)
            
            task_loss = F.binary_cross_entropy_with_logits(
                logit.squeeze(-1),
                label,
                pos_weight=torch.tensor(pos_weight).to(logit.device)
            )
            task_losses[task_name] = task_loss
            clf_loss += task_loss
        
        # Average classification loss across tasks
        clf_loss = clf_loss / self.num_tasks
        
        total_loss = self.vae_weight * vae_loss + self.clf_weight * clf_loss
        
        return total_loss, vae_loss, recon_loss, kl_loss, clf_loss, task_losses

class EfficientClassifier(nn.Module):
    """VAE + Classification"""
    
    def __init__(self, in_channels=16, latent_dim=256, tab_dim=12, vae_weight=1.0, clf_weight=0.1):
        super().__init__()
        self.encoder = EfficientNetEncoder(in_channels, latent_dim)
        self.decoder = EfficientNetDecoder(latent_dim, in_channels)
        
        self.l1 = nn.Linear(latent_dim, 64)
        self.dropout = nn.Dropout(0.3)
        self.l2 = nn.Linear(64 + tab_dim, 64)
        self.l3 = nn.Linear(64, 1)
        
        self.vae_weight = vae_weight
        self.clf_weight = clf_weight
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x, tab):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decoder(z)
        
        t = F.relu(self.l1(mu))
        t = self.dropout(t)
        t = self.l2(torch.cat((t, tab), dim=1))
        hematoma_logit = self.l3(F.relu(t))
        
        return recon_x, mu, logvar, z, hematoma_logit
    
    def loss(self, x, recon_x, mu, logvar, hematoma_logit, hematoma_label, beta=1.0, pos_weight=4.0):
        # Reconstruction
        recon_loss = F.l1_loss(recon_x, x, reduction='mean')
        
        # KL
        kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        kl_per_dim = torch.maximum(kl_per_dim, torch.tensor(0.05).to(kl_per_dim.device))
        kl_loss = kl_per_dim.sum(dim=1).mean()
        
        vae_loss = recon_loss + beta * kl_loss
        
        # Classification with pos_weight
        hematoma_label = hematoma_label.to(hematoma_logit.device).float()
        clf_loss = F.binary_cross_entropy_with_logits(
            hematoma_logit.squeeze(-1),
            hematoma_label,
            pos_weight=torch.tensor(pos_weight).to(hematoma_logit.device)
        )
        
        total_loss = self.vae_weight * vae_loss + self.clf_weight * clf_loss
        
        return total_loss, recon_loss, kl_loss, clf_loss




class EfficientNet(nn.Module):
    """Improved EfficientNet-based Classifier for VAE with better regularization and architecture"""
    def __init__(self, in_channels=15, latent_dim=512, tab_dim=14, use_slice_attn=True, dropout_rate=0.2):
        super().__init__()
        
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(32, affine=True),
            nn.SiLU()
        )
        
        # Add slice attention to stem if enabled
        self.stem_slice_attn = SliceAttention(num_slices=32) if use_slice_attn else None
        
        # Stage 1: 128x128
        self.stage1 = nn.Sequential(
            MBConvBlock(32, 16, expansion=1, stride=1, use_slice_attn=use_slice_attn, num_slices=16),
            MBConvBlock(16, 16, expansion=1, stride=1, use_slice_attn=use_slice_attn, num_slices=16)
        )
        
        # Stage 2: 64x64
        self.stage2 = nn.Sequential(
            MBConvBlock(16, 24, expansion=6, stride=2, use_slice_attn=use_slice_attn, num_slices=24),
            MBConvBlock(24, 24, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=24)
        )
        
        # Stage 3: 32x32
        self.stage3 = nn.Sequential(
            MBConvBlock(24, 40, expansion=6, stride=2, use_slice_attn=use_slice_attn, num_slices=40),
            MBConvBlock(40, 40, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=40)
        )
        
        # Stage 4: 16x16
        self.stage4 = nn.Sequential(
            MBConvBlock(40, 80, expansion=6, stride=2, use_slice_attn=use_slice_attn, num_slices=80),
            MBConvBlock(80, 80, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=80),
            MBConvBlock(80, 80, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=80)
        )
        
        # Stage 5: 16x16
        self.stage5 = nn.Sequential(
            MBConvBlock(80, 112, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=112),
            MBConvBlock(112, 112, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=112),
            MBConvBlock(112, 112, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=112)
        )
        
        # Stage 6: 8x8
        self.stage6 = nn.Sequential(
            MBConvBlock(112, 192, expansion=6, stride=2, use_slice_attn=use_slice_attn, num_slices=192),
            MBConvBlock(192, 192, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=192),
            MBConvBlock(192, 192, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=192),
            MBConvBlock(192, 192, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=192)
        )
        
        # Stage 7: 8x8 (bottleneck) - always use slice attention here
        self.stage7 = MBConvBlock(192, 320, expansion=6, stride=1, use_slice_attn=True, num_slices=320)
        
        # Global average pooling for better feature aggregation
        # self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # Improved head architecture
        self.dropout_rate = dropout_rate
        self.latent_proj = nn.Linear(320*8*8, latent_dim)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.image_fc = nn.Linear(latent_dim, 128)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # Fusion layer with better feature integration
        self.fusion = nn.Linear(128 + tab_dim, 128)
        self.dropout3 = nn.Dropout(dropout_rate)
        
        self.classifier = nn.Linear(128, 1)
        
        # Initialize weights with proper scaling
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x, tab):
        # Convolutional backbone
        x = self.stem(x)
        if self.stem_slice_attn is not None:
            x = self.stem_slice_attn(x)
        
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.stage7(x)
        
        # Global average pooling instead of flattening
        # x = self.global_avg_pool(x)  # [B, 320, 1, 1]
        x = x.view(x.size(0), -1)     # [B, 320]
        
        # Project to latent space
        x = F.relu(self.latent_proj(x))
        x = self.dropout1(x)
        
        # Image feature processing
        img_features = F.relu(self.image_fc(x))
        img_features = self.dropout2(img_features)
        
        # Fuse image and tabular features
        combined = torch.cat([img_features, tab], dim=1)
        x = F.relu(self.fusion(combined))
        x = self.dropout3(x)
        
        # Final classification
        logits = self.classifier(x)
        
        return logits

    def loss(self, logits, labels, class_weight=None):
        """Binary cross-entropy loss with optional class weighting"""
        labels = labels.to(logits.device).float()
        
        if class_weight is not None:
            # Helpful for imbalanced datasets
            pos_weight = torch.tensor(class_weight, device=logits.device)
            loss = F.binary_cross_entropy_with_logits(logits.squeeze(-1), labels, pos_weight=pos_weight)
        else:
            loss = F.binary_cross_entropy_with_logits(logits.squeeze(-1), labels)
        
        return loss

    def get_predictions(self, logits, threshold=0.5):
        """Get binary predictions from logits"""
        return (torch.sigmoid(logits) > threshold).float()

    @staticmethod
    def train_batch(model, x, tab, labels, optimizer, device, class_weight=None):
        x = x.to(device)
        tab = tab.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        logits = model(x, tab)
        loss = model.loss(logits, labels, class_weight=class_weight)
        loss.backward()
        optimizer.step()
        
        return float(loss.detach())

    @staticmethod
    @torch.no_grad()
    def validate_batch(model, x, tab, labels, device, class_weight=None):
        """Run a single validation batch for EfficientNet."""
        x = x.to(device)
        tab = tab.to(device)
        labels = labels.to(device)
        
        logits = model(x, tab)
        loss = model.loss(logits, labels, class_weight=class_weight)
        
        return float(loss.detach()), logits.detach().cpu(), labels.detach().cpu()

import torch
import torch.nn as nn
import torch.nn.functional as F

"""
SCALED-UP ARCHITECTURE FOR 16×256×256 CT SCANS + 1024 LATENT DIM

Key changes:
1. Increase bottleneck channels: 256 → 512 (2x)
2. Increase mid-stage channels: Scale all by 1.5-2x
3. Keep latent_dim at 1024 (good)
4. Add more residual/skip connection power
5. Keep spatial features longer (less aggressive early downsampling)
"""

class ScaledMBConvBlock(nn.Module):
    """Larger MBConv with more capacity"""
    def __init__(self, in_channels, out_channels, expansion=6, stride=1, kernel_size=3, use_se=True):
        super().__init__()
        self.stride = stride
        self.use_residual = (stride == 1 and in_channels == out_channels)
        
        expanded_channels = in_channels * expansion
        
        layers = []
        
        # Expansion
        if expansion != 1:
            layers.extend([
                nn.Conv2d(in_channels, expanded_channels, 1, bias=False),
                nn.GroupNorm(get_num_groups(expanded_channels), expanded_channels),  # Better than InstanceNorm
                nn.SiLU(inplace=True)
            ])
        
        # Depthwise
        layers.extend([
            nn.Conv2d(expanded_channels, expanded_channels, kernel_size,
                     stride=stride, padding=kernel_size//2, groups=expanded_channels, bias=False),
            nn.GroupNorm(get_num_groups(expanded_channels), expanded_channels),
            nn.SiLU(inplace=True)
        ])
        
        # SE
        if use_se:
            layers.append(SqueezeExcitation(expanded_channels))
        
        # Projection
        layers.extend([
            nn.Conv2d(expanded_channels, out_channels, 1, bias=False),
            nn.GroupNorm(get_num_groups(out_channels), out_channels)
        ])
        
        self.conv = nn.Sequential(*layers)
    
    def forward(self, x):
        out = self.conv(x)
        if self.use_residual:
            return x + out
        return out


class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(reduced, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return x * self.se(x)


def get_num_groups(channels, preferred_groups=32):
    for num_groups in range(preferred_groups, 0, -1):
        if channels % num_groups == 0:
            return num_groups
    return 1

class ScaledEfficientNetEncoder(nn.Module):
    """
    Scaled-up encoder:
    - Larger channel counts (especially at bottleneck)
    - 1024-dim latent preserves more information
    - Better capacity for medical imaging details
    """
    def __init__(self, in_channels=16, latent_dim=1024):
        super().__init__()
        
        # Stem: 256 → 128
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 48, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(48), 48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 128 (no downsampling, build features)
        self.stage1 = nn.Sequential(
            ScaledMBConvBlock(48, 48, expansion=1, stride=1),
            ScaledMBConvBlock(48, 48, expansion=1, stride=1),
            ScaledMBConvBlock(48, 48, expansion=1, stride=1)
        )
        
        # Stage 2: 128 → 64
        self.stage2 = nn.Sequential(
            ScaledMBConvBlock(48, 72, expansion=6, stride=2),
            ScaledMBConvBlock(72, 72, expansion=6, stride=1),
            ScaledMBConvBlock(72, 72, expansion=6, stride=1)
        )
        
        # Stage 3: 64 → 32
        self.stage3 = nn.Sequential(
            ScaledMBConvBlock(72, 96, expansion=6, stride=2),
            ScaledMBConvBlock(96, 96, expansion=6, stride=1),
            ScaledMBConvBlock(96, 96, expansion=6, stride=1)
        )
        
        # Stage 4: 32 (no downsampling)
        self.stage4 = nn.Sequential(
            ScaledMBConvBlock(96, 120, expansion=6, stride=1),
            ScaledMBConvBlock(120, 120, expansion=6, stride=1),
            ScaledMBConvBlock(120, 120, expansion=6, stride=1)
        )
        
        # Stage 5: 32 → 16
        self.stage5 = nn.Sequential(
            ScaledMBConvBlock(120, 168, expansion=6, stride=2),
            ScaledMBConvBlock(168, 168, expansion=6, stride=1),
            ScaledMBConvBlock(168, 168, expansion=6, stride=1)
        )
        
        # Stage 6: 16 (no downsampling)
        self.stage6 = nn.Sequential(
            ScaledMBConvBlock(168, 216, expansion=6, stride=1),
            ScaledMBConvBlock(216, 216, expansion=6, stride=1)
        )
        
        # Stage 7: 16 → 8 (INCREASED CHANNELS HERE)
        self.stage7 = nn.Sequential(
            ScaledMBConvBlock(216, 288, expansion=6, stride=2),
            ScaledMBConvBlock(288, 288, expansion=6, stride=1)
        )
        
        # Bottleneck: 8 (NOW 512 channels, was 256)
        self.bottleneck = nn.Sequential(
            ScaledMBConvBlock(288, 384, expansion=6, stride=1),
            ScaledMBConvBlock(384, 512, expansion=6, stride=1),  # 512 channels
            ScaledMBConvBlock(512, 512, expansion=6, stride=1)
        )
        
        # Latent projection
        self.flatten_size = 512 * 8 * 8  # 512 channels × 8×8
        self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_size, latent_dim)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.stage7(x)
        x = self.bottleneck(x)
        
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        
        return mu, logvar


class ScaledEfficientNetDecoder(nn.Module):
    """Mirrors the scaled encoder"""
    def __init__(self, latent_dim=1024, out_channels=16):
        super().__init__()
        
        # Project from latent
        self.fc = nn.Linear(latent_dim, 512 * 8 * 8)
        
        # Bottleneck: 8
        self.bottleneck = nn.Sequential(
            ScaledMBConvBlock(512, 512, expansion=6, stride=1),
            ScaledMBConvBlock(512, 384, expansion=6, stride=1),
            ScaledMBConvBlock(384, 288, expansion=6, stride=1)
        )
        
        # Stage 7: 8 → 16
        self.upsample7 = nn.Sequential(
            nn.ConvTranspose2d(288, 216, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(216), 216),
            nn.SiLU(inplace=True)
        )
        self.stage7_up = nn.Sequential(
            ScaledMBConvBlock(216, 288, expansion=6, stride=1),
            ScaledMBConvBlock(288, 288, expansion=6, stride=1)
        )
        
        # Stage 6: 16 (no upsample)
        self.stage6_up = nn.Sequential(
            ScaledMBConvBlock(288, 216, expansion=6, stride=1),
            ScaledMBConvBlock(216, 216, expansion=6, stride=1)
        )
        
        # Stage 5: 16 → 32
        self.upsample5 = nn.Sequential(
            nn.ConvTranspose2d(216, 168, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(168), 168),
            nn.SiLU(inplace=True)
        )
        self.stage5_up = nn.Sequential(
            ScaledMBConvBlock(168, 168, expansion=6, stride=1),
            ScaledMBConvBlock(168, 168, expansion=6, stride=1),
            ScaledMBConvBlock(168, 168, expansion=6, stride=1)
        )
        
        # Stage 4: 32 (no upsample)
        self.stage4_up = nn.Sequential(
            ScaledMBConvBlock(168, 120, expansion=6, stride=1),
            ScaledMBConvBlock(120, 120, expansion=6, stride=1),
            ScaledMBConvBlock(120, 120, expansion=6, stride=1)
        )
        
        # Stage 3: 32 → 64
        self.upsample3 = nn.Sequential(
            nn.ConvTranspose2d(120, 96, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(96), 96),
            nn.SiLU(inplace=True)
        )
        self.stage3_up = nn.Sequential(
            ScaledMBConvBlock(96, 96, expansion=6, stride=1),
            ScaledMBConvBlock(96, 96, expansion=6, stride=1),
            ScaledMBConvBlock(96, 96, expansion=6, stride=1)
        )
        
        # Stage 2: 64 → 128
        self.upsample2 = nn.Sequential(
            nn.ConvTranspose2d(96, 72, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(72), 72),
            nn.SiLU(inplace=True)
        )
        self.stage2_up = nn.Sequential(
            ScaledMBConvBlock(72, 72, expansion=6, stride=1),
            ScaledMBConvBlock(72, 72, expansion=6, stride=1),
            ScaledMBConvBlock(72, 72, expansion=6, stride=1)
        )
        
        # Stage 1: 128 (no upsample)
        self.stage1_up = nn.Sequential(
            ScaledMBConvBlock(72, 48, expansion=1, stride=1),
            ScaledMBConvBlock(48, 48, expansion=1, stride=1),
            ScaledMBConvBlock(48, 48, expansion=1, stride=1)
        )
        
        # Final upsample: 128 → 256
        self.upsample_final = nn.Sequential(
            nn.ConvTranspose2d(48, 48, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(48), 48),
            nn.SiLU(inplace=True)
        )
        
        # Output
        self.output_head = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, out_channels, 1)
        )
        
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.ConvTranspose2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
    
    def forward(self, z):
        x = self.fc(z)
        x = x.view(x.size(0), 512, 8, 8)
        
        x = self.bottleneck(x)
        x = self.upsample7(x)
        x = self.stage7_up(x)
        x = self.stage6_up(x)
        x = self.upsample5(x)
        x = self.stage5_up(x)
        x = self.stage4_up(x)
        x = self.upsample3(x)
        x = self.stage3_up(x)
        x = self.upsample2(x)
        x = self.stage2_up(x)
        x = self.stage1_up(x)
        x = self.upsample_final(x)
        x = self.output_head(x)
        
        return x


class ScaledEfficientClassifierMT(nn.Module):
    """Scaled supervised VAE with multi-task classification"""
    
    def __init__(self, in_channels=16, latent_dim=1024, tab_dim=12, 
                 num_tasks=3, vae_weight=1.0, clf_weight=0.5):
        super().__init__()
        self.num_tasks = num_tasks
        self.vae_weight = vae_weight
        self.clf_weight = clf_weight
        
        # Larger VAE
        self.encoder = ScaledEfficientNetEncoder(in_channels, latent_dim)
        self.decoder = ScaledEfficientNetDecoder(latent_dim, in_channels)
        
        # Shared classification backbone (also increased)
        self.shared_l1 = nn.Linear(latent_dim, 256)  # Was 64
        self.norm1 = nn.LayerNorm(256)
        self.shared_dropout = nn.Dropout(0.3)
        
        self.shared_l2 = nn.Linear(256 + tab_dim, 128)  # Was 64+tab_dim
        self.norm2 = nn.LayerNorm(128)
        self.shared_dropout2 = nn.Dropout(0.2)
        
        # Task-specific heads
        self.task_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(128, 64),  # Was 32
                nn.LayerNorm(64),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(64, 1)
            )
            for _ in range(num_tasks)
        ])
        
        self.task_names = [f"task_{i}" for i in range(num_tasks)]
    
    def set_task_names(self, names):
        assert len(names) == self.num_tasks
        self.task_names = names
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x, tab):
        """Returns a dict with keys: recon_x, mu, logvar, z, task_logits."""
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decoder(z)

        t = F.relu(self.shared_l1(z))
        t = self.norm1(t)
        t = self.shared_dropout(t)
        t = torch.cat((t, tab), dim=1)
        t = self.shared_l2(t)
        t = F.relu(t)
        t = self.norm2(t)
        t = self.shared_dropout2(t)

        task_logits = {}
        for i, head in enumerate(self.task_heads):
            task_logits[self.task_names[i]] = head(t)

        return {
            "recon_x": recon_x,
            "mu": mu,
            "logvar": logvar,
            "z": z,
            "task_logits": task_logits,
        }

    def loss(self, outputs, targets, beta=1.0, pos_weights=None):
        """
        Args:
            outputs: dict from ``forward`` (recon_x, mu, logvar, z, task_logits).
            targets: dict with ``x`` and ``task_labels``.
        Returns:
            dict with total_loss, vae_loss, recon_loss, kl_loss, clf_loss, task_losses.
        """
        x = targets["x"]
        task_labels = targets["task_labels"]
        recon_x = outputs["recon_x"]
        mu = outputs["mu"]
        logvar = outputs["logvar"]
        task_logits = outputs["task_logits"]

        recon_loss = F.l1_loss(recon_x, x, reduction="mean")

        kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_per_dim.sum(dim=1).mean()

        vae_loss = recon_loss + beta * kl_loss

        clf_loss = 0.0
        task_losses = {}

        if pos_weights is None:
            pos_weights = {name: 1.0 for name in self.task_names}
        elif isinstance(pos_weights, (list, tuple)):
            pos_weights = {name: w for name, w in zip(self.task_names, pos_weights)}

        for task_name, logit in task_logits.items():
            if task_name not in task_labels:
                continue

            label = task_labels[task_name].to(logit.device).float()
            pos_weight = pos_weights.get(task_name, 1.0)

            task_loss = F.binary_cross_entropy_with_logits(
                logit.squeeze(-1),
                label,
                pos_weight=torch.tensor(pos_weight).to(logit.device),
            )
            task_losses[task_name] = task_loss
            clf_loss += task_loss

        clf_loss = clf_loss / self.num_tasks

        total_loss = self.vae_weight * vae_loss + self.clf_weight * clf_loss
        return {
            "total_loss": total_loss,
            "vae_loss": vae_loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
            "clf_loss": clf_loss,
            "task_losses": task_losses,
        }


# Example usage
if __name__ == "__main__":
    # Create model
    model = EfficientNetVAE(in_channels=15, latent_dim=256)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, 15, 256, 256)
    
    recon, mu, logvar, z = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {recon.shape}")
    print(f"Latent mu shape: {mu.shape}")
    print(f"Latent logvar shape: {logvar.shape}")
    print(f"Latent: {z.shape}")
    
    # Test loss
    loss, recon_loss, kl_loss = model.loss(recon, x, mu, logvar, beta=0.0001)
    print(f"\nTotal loss: {loss.item():.4f}")
    print(f"Reconstruction loss: {recon_loss.item():.4f}")
    print(f"KL loss: {kl_loss.item():.4f}")
    
    # Test sampling
    samples = model.sample(num_samples=2, device='cpu')
    print(f"\nSampled output shape: {samples.shape}")