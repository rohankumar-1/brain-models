from .senet import SEVAEClassifier as SEVAEClassifier
from .senet import SEVAE as SEVAE
from .basic_vae import SimpleVAEClassifier as SimpleVAEClassifier
from .temporal import LatentDynamicsModel as LatentDynamicsModel
from .efficientnet import EfficientClassifier as EfficientClassifier
from .efficientnet import EfficientVAE as EfficientVAE
from .efficientnet import EfficientNet as EfficientNet
from .vit import VisionTransformer3D as ViT
from .vit import vit_small, vit_tiny, vit_base, vit_large

from .utils import show_side_by_side, Scan3DDataset, ScanNoteDataset


class ContrastiveLoss(nn.Module):
    """Symmetric InfoNCE loss (CLIP-style)"""
    def __init__(self, temperature=0.07, alpha=0.1):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, image_embeddings, text_embeddings, logits, labels):
        """
        Args:
            image_embeddings: [B, D] normalized
            text_embeddings: [B, D] normalized
        """
        batch_size = image_embeddings.shape[0]
        
        # Compute similarity matrices
        logits_per_image = image_embeddings @ text_embeddings.T / self.temperature
        logits_per_text = text_embeddings @ image_embeddings.T / self.temperature
        
        # Labels are diagonal (each image matches its paired text)
        labels = torch.arange(batch_size, device=image_embeddings.device)
        
        # Symmetric loss
        loss_img2txt = F.cross_entropy(logits_per_image, labels)
        loss_txt2img = F.cross_entropy(logits_per_text, labels)

        total_loss = alpha*F.binary_cross_entropy_with_logits(logits.squeeze(-1), labels) + (loss_img2txt + loss_txt2img) / 2
        
        return total_loss


    