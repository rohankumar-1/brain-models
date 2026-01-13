import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

class PatchEmbedding2D(nn.Module):
    """Convert 2D image into patch embeddings (treats slices as channels)"""
    def __init__(self, patch_size=16, in_channels=1, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels, embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
    
    def forward(self, x):
        # x: [B, C, H, W] where C is the number of slices (channels)
        x = self.proj(x)  # [B, embed_dim, H', W']
        x = rearrange(x, 'b e h w -> b (h w) e')
        return x


class MultiHeadAttention(nn.Module):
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
        self.attn = MultiHeadAttention(dim, num_heads=num_heads, attn_drop=attn_drop, proj_drop=dropout)
        
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = MLP(dim, mlp_hidden, dim, dropout=dropout)
    
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer2D(nn.Module):
    """2D Vision Transformer for medical image encoding (treats slices as channels)"""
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
        max_num_patches=1024,  # Maximum number of patches to support
    ):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.max_num_patches = max_num_patches
        
        # Patch embedding (2D - treats slices as channels)
        self.patch_embed = PatchEmbedding2D(patch_size, in_channels, embed_dim)
        
        # Class token for aggregation
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Positional embeddings (learnable)
        # Use max_num_patches + 1 to support variable input sizes
        # Will interpolate/truncate as needed for different input sizes
        self.pos_embed = nn.Parameter(torch.zeros(1, max_num_patches + 1, embed_dim))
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
        B = x.shape[0]
        x = self.patch_embed(x)  # [B, num_patches, embed_dim]
        
        num_patches = x.shape[1]
        
        # Prepend class token
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=B)
        x = torch.cat((cls_tokens, x), dim=1)  # [B, num_patches+1, embed_dim]
        
        # Handle positional embeddings for variable input sizes
        # Interpolate or truncate positional embeddings to match actual number of patches
        if num_patches + 1 <= self.pos_embed.shape[1]:
            # Use subset of positional embeddings
            pos_embed = self.pos_embed[:, :num_patches + 1, :]
        else:
            # Interpolate positional embeddings if input is larger than max
            # This should rarely happen, but handle it gracefully
            pos_embed = F.interpolate(
                self.pos_embed.transpose(1, 2),  # [1, embed_dim, max_patches+1]
                size=num_patches + 1,
                mode='linear',
                align_corners=False
            ).transpose(1, 2)  # [1, num_patches+1, embed_dim]
        
        # Add positional embeddings
        x = x + pos_embed
        x = self.pos_drop(x)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Take class token
        x = x[:, 0]  # [B, embed_dim]
        x = self.norm(x)
        
        x = self.head(x)
        x = F.normalize(x, dim=-1)
        return x

    @staticmethod
    def contrastive_loss(image_embeddings: torch.Tensor, text_embeddings: torch.Tensor, temperature: float = 0.07):
        """Compute symmetric InfoNCE loss (CLIP-style contrastive loss)."""
        batch_size = image_embeddings.shape[0]
        device = image_embeddings.device
        
        # Compute similarity matrices
        # logits_per_image[i, j] = similarity between image i and text j
        logits_per_image = image_embeddings @ text_embeddings.T / temperature
        logits_per_text = text_embeddings @ image_embeddings.T / temperature
        
        # Labels are diagonal (each image matches its paired text)
        labels = torch.arange(batch_size, device=device)
        
        # Symmetric loss: average of image->text and text->image losses
        loss_img2txt = F.cross_entropy(logits_per_image, labels)
        loss_txt2img = F.cross_entropy(logits_per_text, labels)
        
        loss = (loss_img2txt + loss_txt2img) / 2
        return loss


class ViTClassifier(nn.Module):
    """Vision Transformer with classification head that outputs both embedding and logit."""
    
    def __init__(
        self,
        patch_size=16,
        in_channels=1,
        embed_dim=768,
        num_layers=12,
        num_heads=12,
        mlp_ratio=4.0,
        embedding_dim=512,
        dropout=0.1,
        attn_drop=0.0,
        classifier_dropout=0.2,
    ):
        super().__init__()
        
        # Vision Transformer backbone (2D - treats slices as channels)
        self.vit = VisionTransformer2D(
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            output_dim=embedding_dim,
            dropout=dropout,
            attn_drop=attn_drop,
            max_num_patches=1024,  # Support up to 1024 patches
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(classifier_dropout),
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(64, 1)
        )
    
    def forward(self, x):
        embedding = self.vit(x)  # Already normalized
        logit = self.classifier(embedding)
        return embedding, logit
    
    def get_embedding(self, x):
        return self.vit(x)
    
    @staticmethod
    def loss(
        embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
        logits: torch.Tensor,
        labels: torch.Tensor,
        temperature: float = 0.07,
        contrastive_weight: float = 1.0,
        classification_weight: float = 1.0,
        class_weight = None
    ):
        # Contrastive loss (symmetric InfoNCE)
        contrastive_loss = VisionTransformer2D.contrastive_loss(
            embeddings, text_embeddings, temperature
        )
        
        # Classification loss (binary cross-entropy)
        labels = labels.to(logits.device).float()
        if class_weight is not None:
            pos_weight = torch.tensor(class_weight, device=logits.device)
            clf_loss = F.binary_cross_entropy_with_logits(
                logits.squeeze(-1), labels, pos_weight=pos_weight
            )
        else:
            clf_loss = F.binary_cross_entropy_with_logits(logits.squeeze(-1), labels)
        
        # Combined loss
        total_loss = contrastive_weight * contrastive_loss + classification_weight * clf_loss
        
        return total_loss
    
    @staticmethod
    def train_batch(
        model, 
        x, 
        text_embeddings, 
        labels, 
        optimizer, 
        device, 
        temperature=0.07,
        contrastive_weight=1.0,
        classification_weight=1.0,
        class_weight=None
    ):
        """Run a single training batch for ViTClassifier."""
        x = x.to(device)
        text_embeddings = text_embeddings.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        embedding, logit = model(x)
        loss = ViTClassifier.loss(
            embedding, 
            text_embeddings, 
            logit, 
            labels,
            temperature=temperature,
            contrastive_weight=contrastive_weight,
            classification_weight=classification_weight,
            class_weight=class_weight
        )
        loss.backward()
        optimizer.step()
        
        return float(loss.detach())
    
    @staticmethod
    @torch.no_grad()
    def validate_batch(
        model, 
        x, 
        text_embeddings, 
        labels, 
        device,
        temperature=0.07,
        contrastive_weight=1.0,
        classification_weight=1.0,
        class_weight=None
    ):
        """Run a single validation batch for ViTClassifier."""
        x = x.to(device)
        text_embeddings = text_embeddings.to(device)
        labels = labels.to(device)
        
        embedding, logit = model(x)
        loss = ViTClassifier.loss(
            embedding,
            text_embeddings,
            logit,
            labels,
            temperature=temperature,
            contrastive_weight=contrastive_weight,
            classification_weight=classification_weight,
            class_weight=class_weight
        )
        
        return float(loss.detach()), logit.detach().cpu(), labels.detach().cpu()


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

def example_usage():
    """Example of how to use the 2D ViT for contrastive learning"""
    
    # Initialize model
    # Treats 15 slices as channels: input shape (B, 15, 256, 256)
    vit = VisionTransformer2D(
        patch_size=16,
        in_channels=15,  # 15 slices as channels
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
    
    # Example input: batch of 8 CT scans, 15 channels (slices), 256x256
    x = torch.randn(8, 15, 256, 256)
    
    # Forward pass
    embeddings = vit(x)  # [8, 512], normalized
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {embeddings.shape}")
    print(f"Embedding norm: {embeddings.norm(dim=-1)}")  # Should be ~1.0
    
    # Example: Compute contrastive loss with text embeddings
    # text_embeddings = text_encoder(texts)  # [8, 512], normalized
    # loss = VisionTransformer2D.contrastive_loss(embeddings, text_embeddings, temperature=0.07)
    # print(f"Contrastive loss: {loss.item():.4f}")
    
    return vit

# ============================================================================
# CONFIGURATION PRESETS
# ============================================================================

def vit_tiny():
    """~22M parameters"""
    return VisionTransformer2D(
        patch_size=16,
        embed_dim=192,
        num_layers=12,
        num_heads=3,
        output_dim=512,
    )

def vit_small():
    """~48M parameters"""
    return VisionTransformer2D(
        patch_size=16,
        embed_dim=384,
        num_layers=12,
        num_heads=6,
        output_dim=512,
    )

def vit_base():
    """~86M parameters - recommended for your use case"""
    return VisionTransformer2D(
        patch_size=16,
        embed_dim=768,
        num_layers=12,
        num_heads=12,
        output_dim=512,
    )

def vit_large():
    """~304M parameters - only if you need it"""
    return VisionTransformer2D(
        patch_size=16,
        embed_dim=1024,
        num_layers=24,
        num_heads=16,
        output_dim=512,
    )

# Alias for backward compatibility
VisionTransformer3D = VisionTransformer2D