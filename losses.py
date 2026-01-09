"""
Loss functions for brain models.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """Symmetric InfoNCE loss (CLIP-style)"""
    
    def __init__(self, temperature: float = 0.07, alpha: float = 0.1):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
    
    def forward(self, image_embeddings: torch.Tensor, text_embeddings: torch.Tensor, logits: torch.Tensor, labels: torch.Tensor):
        batch_size = image_embeddings.shape[0]
        logits_per_image = image_embeddings @ text_embeddings.T / self.temperature
        logits_per_text = text_embeddings @ image_embeddings.T / self.temperature
        
        contrastive_labels = torch.arange(batch_size, device=image_embeddings.device)
        
        loss_img2txt = F.cross_entropy(logits_per_image, contrastive_labels)
        loss_txt2img = F.cross_entropy(logits_per_text, contrastive_labels)
        
        bce_loss = F.binary_cross_entropy_with_logits(
            logits.squeeze(-1), 
            labels.float()
        )
        return self.alpha * bce_loss + (loss_img2txt + loss_txt2img) / 2


