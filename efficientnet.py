import torch
import torch.nn as nn
import torch.nn.functional as F


class Swish(nn.Module):
    """Swish activation function (x * sigmoid(x))"""
    def forward(self, x):
        return x * torch.sigmoid(x)


class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation block"""
    def __init__(self, channels, reduction=4):
        super().__init__()
        reduced_channels = max(1, channels // reduction)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced_channels, 1),
            Swish(),
            nn.Conv2d(reduced_channels, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return x * self.se(x)



class SliceAttention(nn.Module):
    """
    Full transformer-style attention across slice dimension.
    Learns relationships between different CT slices (e.g., adjacent slices showing same hematoma).
    """
    def __init__(self, num_slices=15, embed_dim=32, num_heads=4):
        super().__init__()
        self.num_slices = num_slices
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        # Project pooled slice features to embedding space
        self.embed = nn.Linear(1, embed_dim)
        
        # Multi-head attention projections
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        
        # Output projection
        self.out_proj = nn.Linear(embed_dim, 1)
        
        # Learnable mixing parameter
        self.gamma = nn.Parameter(torch.zeros(1))
        
        # Layer norm for stability
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x):
        """
        Args:
            x: (B, num_slices, H, W) - treating slices as channels
        Returns:
            (B, num_slices, H, W) - slice-attended features
        """
        B, S, H, W = x.shape
        assert S == self.num_slices, f"Expected {self.num_slices} slices, got {S}"
        
        # Pool each slice to a single value
        slice_features = x.mean(dim=[2, 3])  # (B, S)
        
        # Embed each slice: (B, S) -> (B, S, embed_dim)
        embedded = self.embed(slice_features.unsqueeze(-1))  # (B, S, embed_dim)
        embedded = self.norm(embedded)
        
        # Multi-head attention
        # Reshape for multi-head: (B, S, embed_dim) -> (B, num_heads, S, head_dim)
        q = self.query(embedded).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(embedded).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(embedded).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        # (B, num_heads, S, head_dim) @ (B, num_heads, head_dim, S) -> (B, num_heads, S, S)
        scale = self.head_dim ** -0.5
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn_weights = torch.softmax(attn_scores, dim=-1)
        
        # Apply attention to values
        # (B, num_heads, S, S) @ (B, num_heads, S, head_dim) -> (B, num_heads, S, head_dim)
        attn_output = torch.matmul(attn_weights, v)
        
        # Concatenate heads: (B, num_heads, S, head_dim) -> (B, S, embed_dim)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, S, self.embed_dim)
        
        # Project back to slice weights
        slice_weights = self.out_proj(attn_output)  # (B, S, 1)
        slice_weights = torch.sigmoid(slice_weights)  # Scale to [0, 1]
        
        # Broadcast to spatial dimensions and apply
        slice_weights = slice_weights.view(B, S, 1, 1)  # (B, S, 1, 1)
        
        # Residual connection with learnable weight
        return x + self.gamma * (x * slice_weights)
        

class MBConvBlock(nn.Module):
    """Mobile Inverted Bottleneck Convolution Block"""
    def __init__(self, in_channels, out_channels, num_slices, expansion=6, stride=1, kernel_size=3, use_se=True, use_slice_attn=True):
        super().__init__()
        self.stride = stride
        self.use_residual = (stride == 1 and in_channels == out_channels)
        
        expanded_channels = in_channels * expansion
        
        layers = []
        
        # Expansion phase (if expansion > 1)
        if expansion != 1:
            layers.extend([
                nn.Conv2d(in_channels, expanded_channels, 1, bias=False),
                nn.InstanceNorm2d(expanded_channels, affine=True),
                nn.SiLU()
            ])
        
        # Depthwise convolution
        layers.extend([
            nn.Conv2d(expanded_channels, expanded_channels, kernel_size, 
                     stride=stride, padding=kernel_size//2, groups=expanded_channels, bias=False),
            nn.InstanceNorm2d(expanded_channels, affine=True),
            nn.SiLU()
        ])
        
        # Squeeze-and-Excitation
        if use_se:
            layers.append(SqueezeExcitation(expanded_channels))
        
        # Projection phase
        layers.extend([
            nn.Conv2d(expanded_channels, out_channels, 1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True),
        ])
        
        self.conv = nn.Sequential(*layers) 
        self.slice_attn = SliceAttention(num_slices=num_slices) if use_slice_attn else None
    
    
    def forward(self, x):
        out = self.conv(x)
        
        # Apply slice attention if enabled
        if self.slice_attn is not None:
            out = self.slice_attn(out)
        
        if self.use_residual:
            return x + out
        return out

class EfficientNetEncoder(nn.Module):
    """EfficientNet-based Encoder for VAE"""
    def __init__(self, in_channels=15, latent_dim=512, use_slice_attn=True):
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
        
        # Stage 7: 8x8 (bottleneck) - definitely use slice attention here
        self.stage7 = MBConvBlock(192, 320, expansion=6, stride=1, use_slice_attn=True, num_slices=320)
        
        # Latent space projection
        self.flatten_size = 320 * 8 * 8  # 20480
        self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_size, latent_dim)
        
        # Initialize weights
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
        if self.stem_slice_attn is not None:
            x = self.stem_slice_attn(x)
        
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.stage7(x)
        
        # Flatten and project to latent space
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        
        # Clamp logvar for stability
        logvar = torch.clamp(logvar, min=-10, max=10)
        
        return mu, logvar


class EfficientNetDecoder(nn.Module):
    """Fixed EfficientNet-based Decoder for VAE with proper upsampling"""
    def __init__(self, latent_dim=512, out_channels=15, use_slice_attn=True):
        super().__init__()
        
        # Projection from latent space
        self.fc = nn.Linear(latent_dim, 320 * 8 * 8)
        
        # Stage 1: 8x8 (no upsampling)
        self.stage1 = MBConvBlock(320, 192, expansion=6, stride=1, use_slice_attn=True, num_slices=192)
        
        # Upsample to 16x16
        self.upsample1 = nn.Sequential(
            nn.ConvTranspose2d(192, 192, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(192, affine=True),
            nn.SiLU()
        )
        
        # Stage 2: 16x16
        self.stage2 = nn.Sequential(
            MBConvBlock(192, 112, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=112),
            MBConvBlock(112, 112, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=112),
        )
        
        # Upsample to 32x32
        self.upsample2 = nn.Sequential(
            nn.ConvTranspose2d(112, 112, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(112, affine=True),
            nn.SiLU()
        )
        
        # Stage 3: 32x32
        self.stage3 = nn.Sequential(
            MBConvBlock(112, 80, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=80),
            MBConvBlock(80, 80, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=80),
        )
        
        # Upsample to 64x64
        self.upsample3 = nn.Sequential(
            nn.ConvTranspose2d(80, 80, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(80, affine=True),
            nn.SiLU()
        )
        
        # Stage 4: 64x64
        self.stage4 = nn.Sequential(
            MBConvBlock(80, 40, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=40),
            MBConvBlock(40, 40, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=40),
        )
        
        # Upsample to 128x128
        self.upsample4 = nn.Sequential(
            nn.ConvTranspose2d(40, 40, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(40, affine=True),
            nn.SiLU()
        )
        
        # Stage 5: 128x128
        self.stage5 = nn.Sequential(
            MBConvBlock(40, 24, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=24),
            MBConvBlock(24, 24, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=24),
        )
        
        # Upsample to 256x256
        self.upsample5 = nn.Sequential(
            nn.ConvTranspose2d(24, 24, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(24, affine=True),
            nn.SiLU()
        )
        
        # Stage 6: 256x256
        self.stage6 = nn.Sequential(
            MBConvBlock(24, 16, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=16),
            MBConvBlock(16, 16, expansion=6, stride=1, use_slice_attn=use_slice_attn, num_slices=16),
        )
        
        # Output head
        self.output_head = nn.Sequential(
            nn.Conv2d(16, out_channels, 3, padding=1),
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
        # Project and reshape
        x = self.fc(z)
        x = x.view(x.size(0), 320, 8, 8)
        
        # 8x8
        x = self.stage1(x)
        
        # 8x8 -> 16x16
        x = self.upsample1(x)
        x = self.stage2(x)
        
        # 16x16 -> 32x32
        x = self.upsample2(x)
        x = self.stage3(x)
        
        # 32x32 -> 64x64
        x = self.upsample3(x)
        x = self.stage4(x)
        
        # 64x64 -> 128x128
        x = self.upsample4(x)
        x = self.stage5(x)
        
        # 128x128 -> 256x256
        x = self.upsample5(x)
        x = self.stage6(x)
        
        # Output
        x = self.output_head(x)
        
        return x


class EfficientNetVAE(nn.Module):
    """Complete EfficientNet-based VAE"""
    def __init__(self, in_channels=15, latent_dim=512):
        super().__init__()
        self.encoder = EfficientNetEncoder(in_channels, latent_dim)
        self.decoder = EfficientNetDecoder(latent_dim, in_channels)
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar, z
    
    def encode(self, x):
        """Encode input to latent space"""
        mu, logvar = self.encoder(x)
        return mu, logvar
    
    def decode(self, z):
        """Decode latent vector to image"""
        return self.decoder(z)
    
    def sample(self, num_samples, device):
        """Sample from the latent space"""
        z = torch.randn(num_samples, self.decoder.fc.in_features).to(device)
        return self.decode(z)
    
    def loss(self, recon_x, x, mu, logvar, beta=1.0):
        """
        VAE loss function
        Args:
            recon_x: reconstructed input
            x: original input
            mu: mean of latent distribution
            logvar: log variance of latent distribution
            beta: weight for KL divergence term
        """
        batch_size = x.size(0)
        latent_dim = mu.size(1)
        
        # Reconstruction loss (MSE, averaged over batch)
        recon_loss = F.l1_loss(recon_x, x, reduction='mean')
        
        # KL divergence per dimension: -0.5 * (1 + logvar - mu^2 - exp(logvar))
        kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())  # (batch_size, latent_dim)
        
        # Apply free bits: max(kl_per_dim, free_bits) for each dimension
        kl_per_dim = torch.maximum(kl_per_dim, torch.tensor(0.05).to(kl_per_dim.device))
        
        # Sum over latent dimensions, average over batch
        kl_loss = kl_per_dim.sum(dim=1).mean()  # Average over batch
        
        # Total loss
        total_loss = recon_loss + beta * kl_loss
        return total_loss, recon_loss, kl_loss

class EfficientClassifier(nn.Module):
    """Fixed EfficientClassifier with proper loss function"""
    
    def __init__(self, in_channels=15, latent_dim=256, tab_dim=12, vae_weight=1.0, clf_weight=0.1):
        super().__init__()
        self.encoder = EfficientNetEncoder(in_channels, latent_dim)
        self.decoder = EfficientNetDecoder(latent_dim, in_channels)
        
        self.l1 = nn.Linear(latent_dim, 64)
        self.dropout = nn.Dropout(0.2)
        self.l2 = nn.Linear(64 + tab_dim, 64)
        self.l3 = nn.Linear(64, 1)
        
        self.vae_weight = vae_weight
        self.clf_weight = clf_weight

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, tab):
        # Encode
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        
        # Decode
        recon_x = self.decoder(z)
        
        # Classify
        t = F.relu(self.l1(z))
        t = self.dropout(t)
        t = self.l2(torch.cat((t, tab), dim=1))
        hematoma_logit = self.l3(F.relu(t))
        
        return recon_x, mu, logvar, z, hematoma_logit
    
    def loss(self, x, recon_x, mu, logvar, hematoma_logit, hematoma_label, beta=1.0):
        """Compute total loss: VAE + classification"""
        batch_size = x.size(0)
        
        # Reconstruction loss (L1 for medical images is better than L2)
        recon_loss = F.l1_loss(recon_x, x, reduction='mean')
        
        # KL divergence with free bits
        kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        kl_per_dim = torch.maximum(kl_per_dim, torch.tensor(0.05).to(kl_per_dim.device))
        kl_loss = kl_per_dim.sum(dim=1).mean()
        
        # VAE loss
        vae_loss = recon_loss + beta * kl_loss
        
        # Classification loss
        hematoma_label = hematoma_label.to(hematoma_logit.device).float()
        clf_loss = F.binary_cross_entropy_with_logits(hematoma_logit.squeeze(-1), hematoma_label)
        
        # Total loss: include both VAE and classification
        total_loss = self.vae_weight * vae_loss + self.clf_weight * clf_loss
        
        return total_loss, recon_loss, kl_loss, clf_loss

    @staticmethod
    def train_batch(model, x, tab, labels, optimizer, device, beta=1.0):
        x = x.to(device)
        tab = tab.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        recon_x, mu, logvar, z, logit = model(x, tab)
        loss, _, _, _ = model.loss(x, recon_x, mu, logvar, logit, labels, beta)
        loss.backward()
        optimizer.step()
        
        return float(loss.detach())

    @staticmethod
    @torch.no_grad()
    def validate_batch(model, x, tab, labels, device, beta=1.0):
        x = x.to(device)
        tab = tab.to(device)
        labels = labels.to(device)
        
        recon_x, mu, logvar, z, logit = model(x, tab)
        loss, recon_loss, kl_loss, clf_loss = model.loss(x, recon_x, mu, logvar, logit, labels, beta)
        
        return float(loss.detach()), recon_loss.detach().cpu(), kl_loss.detach().cpu(), clf_loss.detach().cpu(), logit.detach().cpu(), labels.detach().cpu()
        

import torch
import torch.nn as nn
import torch.nn.functional as F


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