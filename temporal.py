"""
Temporal dynamics models for predicting latent space evolution.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalityAttention(nn.Module):
    """Lightweight cross-attention between modalities."""
    
    def __init__(self, hidden_dim: int, num_heads: int = 2):
        """
        Args:
            hidden_dim: Hidden dimension size
            num_heads: Number of attention heads
        """
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1
        )
    
    def forward(
        self, 
        query: torch.Tensor, 
        key: torch.Tensor, 
        value: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            query: (B, 1, hidden_dim)
            key: (B, 1, hidden_dim)
            value: (B, 1, hidden_dim)
        Returns:
            attended: (B, 1, hidden_dim)
        """
        attn_out, _ = self.attention(query, key, value)
        return attn_out


class LatentDynamicsModel(nn.Module):
    """
    Predicts next latent representation from current latent + clinical context.
    
    Inputs:
        - z_t1: current latent, shape (B, latent_dim)
        - time_delta: scalar time between scans, shape (B, 1)
        - tabular: clinical features, shape (B, tabular_dim)
    
    Output:
        - z_t2_pred: predicted next latent, shape (B, latent_dim)
    """
    
    def __init__(
        self,
        latent_dim: int = 256,
        tabular_dim: int = 10,
        time_embed_dim: int = 8,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        use_attention: bool = True
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.tabular_dim = tabular_dim
        self.use_attention = use_attention
        
        # Time embedding
        self.time_embedding = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.ReLU(),
            nn.Linear(time_embed_dim, hidden_dim),
        )
        
        # Latent encoder
        self.latent_encoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # Tabular encoder
        self.tabular_encoder = nn.Sequential(
            nn.Linear(tabular_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # Cross-modality attention
        if use_attention:
            self.latent_time_attention = ModalityAttention(hidden_dim, num_heads=2)
            self.latent_tabular_attention = ModalityAttention(hidden_dim, num_heads=2)
        
        # Delta prediction head
        self.delta_predictor = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
    
    def forward(
        self, 
        z_t1: torch.Tensor, 
        time_delta: torch.Tensor, 
        tabular: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            z_t1: (B, latent_dim) current latent
            time_delta: (B, 1) or (B,) time between scans
            tabular: (B, tabular_dim) clinical features
        
        Returns:
            z_t2_pred: (B, latent_dim) predicted next latent
        """
        # Ensure time_delta is (B, 1)
        if time_delta.dim() == 1:
            time_delta = time_delta.unsqueeze(1)
        
        # Encode each modality
        latent_feat = self.latent_encoder(z_t1)      # (B, hidden_dim)
        time_feat = self.time_embedding(time_delta)  # (B, hidden_dim)
        tabular_feat = self.tabular_encoder(tabular) # (B, hidden_dim)
        
        # Apply cross-modality attention
        if self.use_attention:
            latent_feat_seq = latent_feat.unsqueeze(1)      # (B, 1, hidden_dim)
            time_feat_seq = time_feat.unsqueeze(1)
            tabular_feat_seq = tabular_feat.unsqueeze(1)
            
            # Latent attends to time and tabular
            latent_feat = self.latent_time_attention(
                latent_feat_seq, time_feat_seq, time_feat_seq
            ).squeeze(1)
            latent_feat = self.latent_tabular_attention(
                latent_feat.unsqueeze(1), tabular_feat_seq, tabular_feat_seq
            ).squeeze(1)
        
        # Fuse and predict delta
        combined = torch.cat([latent_feat, time_feat, tabular_feat], dim=1)
        delta_z = self.delta_predictor(combined)  # (B, latent_dim)
        
        # Predict next latent
        z_t2_pred = z_t1 + delta_z
        
        return z_t2_pred
    
    def save_checkpoint(self, path: str) -> None:
        """
        Save model checkpoint.
        
        Args:
            path: Path to save checkpoint
        """
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': {
                'latent_dim': self.latent_dim,
                'tabular_dim': self.tabular_dim,
                'use_attention': self.use_attention,
            }
        }, path)
        print(f"Checkpoint saved to {path}")
    
    @classmethod
    def load_checkpoint(cls, path: str, device: str = 'cuda') -> 'LatentDynamicsModel':
        """
        Load model from checkpoint.
        
        Args:
            path: Path to checkpoint file
            device: Device to load model on
            
        Returns:
            Loaded model instance
        """
        checkpoint = torch.load(path, map_location=device)
        config = checkpoint['config']
        
        model = cls(
            latent_dim=config['latent_dim'],
            tabular_dim=config['tabular_dim'],
            use_attention=config['use_attention']
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        
        print(f"Model loaded from {path}")
        return model


# Example usage
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize model
    model = LatentDynamicsModel(
        latent_dim=256,
        tabular_dim=10,
        hidden_dim=128,
        use_attention=True
    ).to(device)
    
    # Dummy inputs
    batch_size = 16
    z_t1 = torch.randn(batch_size, 256).to(device)
    time_delta = torch.randn(batch_size, 1).to(device)
    tabular = torch.randn(batch_size, 10).to(device)
    
    # Forward pass
    z_t2_pred = model(z_t1, time_delta, tabular)
    print(f"Output shape: {z_t2_pred.shape}")  # (16, 256)
    
    # Example: compute loss
    z_t2_actual = torch.randn(batch_size, 256).to(device)
    loss = F.mse_loss(z_t2_pred, z_t2_actual)
    print(f"Loss: {loss.item():.4f}")
    
    # Save checkpoint
    model.save_checkpoint("ldm_checkpoint.pt")
    
    # Load checkpoint
    loaded_model = LatentDynamicsModel.load_checkpoint("ldm_checkpoint.pt", device)
    z_t2_pred_loaded = loaded_model(z_t1, time_delta, tabular)
    print(f"Loaded model output shape: {z_t2_pred_loaded.shape}")