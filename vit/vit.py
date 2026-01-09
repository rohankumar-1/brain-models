import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class PatchEmbedding3D(nn.Module):
    """Convert 3D volume into patch embeddings"""
    def __init__(self, patch_size=16, in_channels=1, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            in_channels, embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
    
    def forward(self, x):
        """
        Args:
            x: [B, C, D, H, W] - 3D volume
        Returns:
            [B, num_patches, embed_dim]
        """
        x = self.proj(x)  # [B, embed_dim, D', H', W']
        x = rearrange(x, 'b e d h w -> b (d h w) e')
        return x


class MultiHeadAttention3D(nn.Module):
    """Multi-head self-attention"""
    def __init__(self, dim, num_heads=12, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
    
    def forward(self, x):
        """
        Args:
            x: [B, N, D] where N = num_patches, D = embed_dim
        Returns:
            [B, N, D]
        """
        B, N, D = x.shape
        
        # Project to Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = rearrange(qkv, 'b n three h d -> three b h n d')
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        # Combine heads
        x = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x


class MLP(nn.Module):
    """Feed-forward network"""
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.drop = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    """Single transformer block: attention + MLP with residuals"""
    def __init__(self, dim, num_heads, mlp_ratio=4.0, dropout=0.0, attn_drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention3D(dim, num_heads=num_heads, attn_drop=attn_drop, proj_drop=dropout)
        
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = MLP(dim, mlp_hidden, dim, dropout=dropout)
    
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer3D(nn.Module):
    """
    3D Vision Transformer for medical image encoding
    
    Suitable for volumes like CT scans:
    - Input: 3D volumes (D x H x W)
    - Output: Normalized embeddings for contrastive learning
    """
    def __init__(
        self,
        patch_size=16,
        in_channels=1,
        embed_dim=768,
        num_layers=12,
        num_heads=12,
        mlp_ratio=4.0,
        output_dim=512,
        dropout=0.1,
        attn_drop=0.0,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
        # Patch embedding
        self.patch_embed = PatchEmbedding3D(patch_size, in_channels, embed_dim)
        
        # Class token for aggregation
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Positional embeddings (learnable)
        # For a 128x128x128 volume with 16x16x16 patches: 8x8x8 = 512 patches + 1 cls token
        self.pos_embed = nn.Parameter(torch.zeros(1, 513, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                attn_drop=attn_drop,
            )
            for _ in range(num_layers)
        ])
        
        # Final layer norm
        self.norm = nn.LayerNorm(embed_dim)
        
        # Projection to output dimension (for contrastive learning)
        self.head = nn.Linear(embed_dim, output_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        # Initialize cls token and pos embeddings
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)
        
        # Initialize layer norms and linear layers
        for m in self.modules():
            if isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
    
    def forward(self, x):
        """
        Args:
            x: [B, C, D, H, W] - 3D volume (e.g., [8, 1, 128, 128, 128])
        Returns:
            [B, output_dim] - Normalized embedding
        """
        B = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)  # [B, num_patches, embed_dim]
        
        # Prepend class token
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=B)
        x = torch.cat((cls_tokens, x), dim=1)  # [B, num_patches+1, embed_dim]
        
        # Add positional embeddings
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Take class token
        x = x[:, 0]  # [B, embed_dim]
        x = self.norm(x)
        
        # Project to output dimension
        x = self.head(x)  # [B, output_dim]
        
        # Normalize for contrastive learning
        x = F.normalize(x, dim=-1)
        
        return x


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

def example_usage():
    """Example of how to use the ViT for contrastive learning"""
    
    # Initialize model
    vit = VisionTransformer3D(
        patch_size=16,
        in_channels=1,
        embed_dim=768,
        num_layers=12,
        num_heads=12,
        mlp_ratio=4.0,
        output_dim=512,  # Must match text encoder output dim
        dropout=0.1,
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in vit.parameters())
    print(f"Total parameters: {total_params:,}")  # ~86M for this config
    
    # Example input: batch of 8 CT scans, 1 channel, 128x128x128
    x = torch.randn(8, 1, 128, 128, 128)
    
    # Forward pass
    embeddings = vit(x)  # [8, 512], normalized
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {embeddings.shape}")
    print(f"Embedding norm: {embeddings.norm(dim=-1)}")  # Should be ~1.0
    
    return vit

class ViTClassifier(nn.Module):

    def __init__(self, ):

# ============================================================================
# CONFIGURATION PRESETS
# ============================================================================

def vit_tiny():
    """~22M parameters"""
    return VisionTransformer3D(
        patch_size=16,
        embed_dim=192,
        num_layers=12,
        num_heads=3,
        output_dim=512,
    )

def vit_small():
    """~48M parameters"""
    return VisionTransformer3D(
        patch_size=16,
        embed_dim=384,
        num_layers=12,
        num_heads=6,
        output_dim=512,
    )

def vit_base():
    """~86M parameters - recommended for your use case"""
    return VisionTransformer3D(
        patch_size=16,
        embed_dim=768,
        num_layers=12,
        num_heads=12,
        output_dim=512,
    )

def vit_large():
    """~304M parameters - only if you need it"""
    return VisionTransformer3D(
        patch_size=16,
        embed_dim=1024,
        num_layers=24,
        num_heads=16,
        output_dim=512,
    )