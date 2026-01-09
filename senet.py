import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ms_ssim


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool3d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1, 1)
        return x * y.expand_as(x)


class ResNetBlock(nn.Module):
    """ResNet block with GroupNorm and optional SE attention"""
    def __init__(self, in_channels, out_channels, stride=1, use_se=True, num_groups=8):
        super().__init__()
        
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(num_groups, out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(num_groups, out_channels)
        
        self.se = SEBlock(out_channels) if use_se else None
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(num_groups, out_channels)
            )
    
    def forward(self, x):
        residual = x
        out = F.relu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        if self.se is not None:
            out = self.se(out)
        out += self.shortcut(residual)
        return F.relu(out)


class VAEEncoder(nn.Module):
    def __init__(self, latent_dim=128, input_channels=1, num_groups=8):
        super().__init__()
        # Input: (B, 1, 15, 256, 256)
        
        self.initial = nn.Sequential(
            nn.Conv3d(input_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(num_groups, 32),
            nn.ReLU(inplace=True)
        )
        
        # Preserve z-dimension better
        self.block1 = ResNetBlock(32, 64, stride=(1, 2, 2), num_groups=num_groups)      # (B,64,15,128,128)
        self.block2 = ResNetBlock(64, 128, stride=(1, 2, 2), num_groups=num_groups)     # (B,128,15,64,64)
        self.block3 = ResNetBlock(128, 256, stride=(1, 2, 2), num_groups=num_groups)    # (B,256,15,32,32)
        self.block4 = ResNetBlock(256, 256, stride=(2, 2, 2), num_groups=num_groups)    # (B,256,8,16,16)
        self.block5 = ResNetBlock(256, 256, stride=(1, 2, 2), num_groups=num_groups)    # (B,256,8,8,8)
        
        # Bottleneck: keep spatial structure
        self.fc_mu = nn.Linear(256 * 8 * 8 * 8, latent_dim)
        self.fc_logvar = nn.Linear(256 * 8 * 8 * 8, latent_dim)
        
    def forward(self, x):
        x = self.initial(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        
        return mu, logvar


class VAEDecoder(nn.Module):
    def __init__(self, latent_dim=128, output_channels=1, num_groups=8):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 8 * 8 * 8)
        
        # Mirror encoder structure
        self.block1 = nn.Sequential(
            nn.ConvTranspose3d(256, 256, kernel_size=4, stride=(1, 2, 2), padding=1, bias=False),
            nn.GroupNorm(num_groups, 256),
            nn.ReLU(inplace=True),
            ResNetBlock(256, 256, stride=1, num_groups=num_groups)
        )  # (B,256,8,16,16)
        
        self.block2 = nn.Sequential(
            nn.ConvTranspose3d(256, 256, kernel_size=4, stride=(2, 2, 2), padding=1, bias=False),
            nn.GroupNorm(num_groups, 256),
            nn.ReLU(inplace=True),
            ResNetBlock(256, 128, stride=1, num_groups=num_groups)
        )  # (B,128,16,32,32)
        
        self.block3 = nn.Sequential(
            nn.ConvTranspose3d(128, 128, kernel_size=4, stride=(1, 2, 2), padding=1, bias=False),
            nn.GroupNorm(num_groups, 128),
            nn.ReLU(inplace=True),
            ResNetBlock(128, 64, stride=1, num_groups=num_groups)
        )  # (B,64,16,64,64)
        
        self.block4 = nn.Sequential(
            nn.ConvTranspose3d(64, 64, kernel_size=4, stride=(1, 2, 2), padding=1, bias=False),
            nn.GroupNorm(num_groups, 64),
            nn.ReLU(inplace=True),
            ResNetBlock(64, 32, stride=1, num_groups=num_groups)
        )  # (B,32,16,128,128)
        
        self.block5 = nn.Sequential(
            nn.ConvTranspose3d(32, 32, kernel_size=4, stride=(1, 2, 2), padding=1, bias=False),
            nn.GroupNorm(num_groups, 32),
            nn.ReLU(inplace=True)
        )  # (B,32,16,256,256)
        
        self.final = nn.Conv3d(32, output_channels, kernel_size=3, padding=1)
    
    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 256, 8, 8, 8)
        
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.final(x)
        
        # Crop to 15 slices
        if x.shape[2] > 15:
            x = x[:, :, :15, :, :]
        
        return x


class VAE(nn.Module):
    def __init__(self, latent_dim=128, beta=1.0, input_channels=1, num_groups=8):
        super().__init__()
        self.encoder = VAEEncoder(latent_dim, input_channels, num_groups)
        self.decoder = VAEDecoder(latent_dim, input_channels, num_groups)
        self.beta = beta
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decoder(z)
        return recon_x, mu, logvar, z
    
    def encode(self, x):
        mu, _ = self.encoder(x)
        return mu

    def l1_loss(self, x, recon_x, mu, logvar, kl_weight=None):
        """L1 reconstruction loss + KL with free bits."""
        if kl_weight is None:
            kl_weight = self.beta
        
        # L1 only
        recon_loss = F.l1_loss(recon_x, x)
        
        # KL with free bits
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = torch.clamp(kl_loss, min=0.05)
        
        total_loss = recon_loss + kl_weight * kl_loss
        
        return total_loss, recon_loss, kl_loss
    
    def ms_ssim_l1_loss(self, x, recon_x, mu, logvar, alpha=0.85, kl_weight=None):
        """
        Combined MS-SSIM + L1 loss with free bits.
        
        Args:
            x: input
            recon_x: reconstruction
            mu: encoder mean
            logvar: encoder log variance
            alpha: weight for MS-SSIM vs L1
            kl_weight: KL weight (beta). If None, uses self.beta
        """
        if kl_weight is None:
            kl_weight = self.beta
        
        # Reconstruction loss: MS-SSIM + L1
        B, C, D, H, W = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(B*D, 1, H, W)
        recon2d = recon_x.permute(0, 2, 1, 3, 4).reshape(B*D, 1, H, W)
        
        ms = ms_ssim(recon2d, x2d, data_range=1.0, size_average=True)
        ms_loss = 1 - ms
        l1_loss = F.l1_loss(recon_x, x)
        
        recon_loss = alpha * ms_loss + (1 - alpha) * l1_loss
        
        # KL loss with free bits (prevent collapse)
        # kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        
        kl_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())  # [B, D]
    
        # apply free bits
        free_bits=0.1
        kl_dim = torch.clamp(kl_dim, min=free_bits)
        
        # sum over dimensions, mean over batch
        kl_loss = kl_dim.sum(dim=1).mean()
        
        
        total_loss = recon_loss + kl_weight * kl_loss
        
        return total_loss, recon_loss, kl_loss



class VAEWithClassifier(VAE):
    def __init__(self, latent_dim=128, beta=1.0, clf_weight=0.1, num_groups=8):
        super().__init__(latent_dim, beta, num_groups=num_groups)
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        self.clf_weight = clf_weight
    
    def forward(self, x):
        recon_x, mu, logvar, z = super().forward(x)
        hematoma_logit = self.classifier(z)
        return recon_x, mu, logvar, z, hematoma_logit
    
    def loss(self, x, recon_x, mu, logvar, hematoma_logit, hematoma_label, kl_weight):
        vae_loss, recon_loss, kl_loss = super().l1_loss(x, recon_x, mu, logvar, kl_weight)
        hematoma_label = hematoma_label.to(hematoma_logit.device).float()
        clf_loss = F.binary_cross_entropy_with_logits(hematoma_logit.squeeze(-1), hematoma_label)
        total_loss = vae_loss + self.clf_weight * clf_loss
        return total_loss, recon_loss, kl_loss, clf_loss

    @staticmethod
    def train_batch(model, x, labels, optimizer, device, kl_weight=None):
        x = x.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        recon_x, mu, logvar, z, logit = model(x)
        loss, _, _, _ = model.loss(x, recon_x, mu, logvar, logit, labels, kl_weight=kl_weight)
        loss.backward()
        optimizer.step()
        
        return float(loss.detach())

    @staticmethod
    @torch.no_grad()
    def validate_batch(model, x, labels, device, kl_weight=None):
        """Run a single validation batch for VAEWithClassifier (SE-Net)."""
        x = x.to(device)
        labels = labels.to(device)
        
        recon_x, mu, logvar, z, logit = model(x)
        loss, _, _, _ = model.loss(x, recon_x, mu, logvar, logit, labels, kl_weight=kl_weight)
        
        return float(loss.detach()), logit.detach().cpu(), labels.detach().cpu()
        
    def ms_ssim_l1_loss(self, x, recon_x, mu, logvar, hematoma_logit, hematoma_label, alpha=0.85):
        vae_loss, recon_loss, kl_loss = super().ms_ssim_l1_loss(x, recon_x, mu, logvar, alpha)
        hematoma_label = hematoma_label.to(hematoma_logit.device).float()
        clf_loss = F.binary_cross_entropy_with_logits(hematoma_logit.squeeze(-1), hematoma_label)
        total_loss = vae_loss + self.clf_weight * clf_loss
        return total_loss, recon_loss, kl_loss, clf_loss

    