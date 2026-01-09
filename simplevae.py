"""
Basic VAE models for 3D brain imaging.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class VAEEncoder(nn.Module):
    """Encoder for 3D VAE using 3D convolutions."""
    
    def __init__(self, latent_dim: int = 128, input_channels: int = 1):
        super().__init__()
        # Input: (B, 1, 15, 256, 256)
        self.conv1 = nn.Conv3d(input_channels, 32, kernel_size=3, stride=2, padding=1)   # (B,32,8,128,128)
        self.conv2 = nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1)               # (B,64,4,64,64)
        self.conv3 = nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1)              # (B,128,2,32,32)
        self.conv4 = nn.Conv3d(128, 256, kernel_size=3, stride=2, padding=1)             # (B,256,1,16,16)
        
        self.fc_mu = nn.Linear(256 * 1 * 16 * 16, latent_dim)
        self.fc_logvar = nn.Linear(256 * 1 * 16 * 16, latent_dim)
        
    def forward(self, x: torch.Tensor):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        
        return mu, logvar


class VAEDecoder(nn.Module):
    """Decoder for 3D VAE using 3D transposed convolutions."""
    
    def __init__(self, latent_dim: int = 128, output_channels: int = 1):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 1 * 16 * 16)
        
        self.deconv1 = nn.ConvTranspose3d(256, 128, kernel_size=4, stride=2, padding=1)  # (B,128,2,32,32)
        self.deconv2 = nn.ConvTranspose3d(128, 64, kernel_size=4, stride=2, padding=1)   # (B,64,4,64,64)
        self.deconv3 = nn.ConvTranspose3d(64, 32, kernel_size=4, stride=2, padding=1)    # (B,32,8,128,128)
        self.deconv4 = nn.ConvTranspose3d(32, output_channels, kernel_size=4, stride=2, padding=1)  # (B,1,15,256,256)
    
    def forward(self, z: torch.Tensor):
        x = self.fc(z)
        x = x.view(-1, 256, 1, 16, 16)
        
        x = F.relu(self.deconv1(x))
        x = F.relu(self.deconv2(x))
        x = F.relu(self.deconv3(x))
        x = self.deconv4(x)  # final activation can be added externally (sigmoid, etc.)
        
        # Crop if depth slightly mismatched (e.g., 16 → 15)
        if x.shape[2] > 15:
            x = x[:, :, :15, :, :]
        
        return x


class VAE(nn.Module):
    """Basic 3D Variational Autoencoder."""
    
    def __init__(self, latent_dim: int = 128, beta: float = 1.0, input_channels: int = 1):
        super().__init__()
        self.encoder = VAEEncoder(latent_dim, input_channels)
        self.decoder = VAEDecoder(latent_dim, input_channels)
        self.beta = beta
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decoder(z)
        return recon_x, mu, logvar, z
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encoder(x)
        return mu
    
    def loss(self, x, recon_x, mu, logvar): # type: ignore
        recon_loss = F.mse_loss(recon_x, x, reduction='mean')
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + self.beta * kl_loss, recon_loss, kl_loss


class VAEWithClassifier(VAE):
    """VAE with integrated classification head."""
    
    def __init__(self, latent_dim: int = 128, beta: float = 1.0, clf_weight: float = 0.1):
        super().__init__(latent_dim, beta)
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.clf_weight = clf_weight
    
    def forward(self, x: torch.Tensor):
        recon_x, mu, logvar, z = super().forward(x)
        hematoma_logit = self.classifier(z)  # raw logits
        return recon_x, mu, logvar, z, hematoma_logit
    
    def loss(self, x, recon_x, mu, logvar, hematoma_logit, hematoma_label): # type: ignore
        # VAE loss
        vae_loss, recon_loss, kl_loss = super().loss(x, recon_x, mu, logvar)

        clf_loss = F.binary_cross_entropy_with_logits(
            hematoma_logit.squeeze(-1), 
            hematoma_label.to(hematoma_logit.device).float()
        )
        
        total_loss = vae_loss + self.clf_weight * clf_loss
        return total_loss, recon_loss, kl_loss, clf_loss

    @staticmethod
    def train_batch(model, x, labels, optimizer, device):
        x = x.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        recon_x, mu, logvar, z, logit = model(x)
        loss, _, _, _ = model.loss(x, recon_x, mu, logvar, logit, labels)
        loss.backward()
        optimizer.step()
        
        return float(loss.detach())

    @staticmethod
    @torch.no_grad()
    def validate_batch(model, x, labels, device):
        """Run a single validation batch for VAEWithClassifier."""
        x = x.to(device)
        labels = labels.to(device)
        
        recon_x, mu, logvar, z, logit = model(x)
        loss, _, _, _ = model.loss(x, recon_x, mu, logvar, logit, labels)
        
        return float(loss.detach()), logit.detach().cpu(), labels.detach().cpu()

