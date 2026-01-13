"""
Distributed Data Parallel (DDP) training script for ViTClassifier with contrastive learning.
"""
import os
import copy
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import destroy_process_group
import pandas as pd
from tqdm import tqdm

from brain_models import ViTClassifier, ScanNoteDataset
from brain_models.utils import setup_ddp, compute_auc, get_local_rank


class Trainer:
    """Trainer class for DDP training with ViTClassifier."""
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        optimizer,
        snapshot_path,
        max_epochs,
        early_stop_patience=20,
        warmup_epochs=10,
        temperature=0.07,
        contrastive_weight=1.0,
        classification_weight=1.0,
        class_weight=None
    ):
        self.gpu_id = get_local_rank()
        self.model = model.to(self.gpu_id)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.snapshot_path = snapshot_path
        self.max_epochs = max_epochs
        self.early_stop_patience = early_stop_patience
        self.warmup_epochs = warmup_epochs
        
        # Loss parameters
        self.temperature = temperature
        self.contrastive_weight = contrastive_weight
        self.classification_weight = classification_weight
        self.class_weight = class_weight

        self.epochs_run = 0

        # Load snapshot if exists
        if os.path.exists(snapshot_path):
            self._load_snapshot(snapshot_path)

        # Wrap in DDP
        self.model = DDP(self.model, device_ids=[self.gpu_id])

    def _load_snapshot(self, path):
        """Load training snapshot to resume training."""
        loc = f"cuda:{self.gpu_id}"
        snap = torch.load(path, map_location=loc)
        
        # Handle both state_dict-only and full checkpoint formats
        if isinstance(snap, dict) and 'model_state_dict' in snap:
            self.model.load_state_dict(snap['model_state_dict'])
            self.epochs_run = snap.get('epoch', 0)
        else:
            self.model.load_state_dict(snap)
            self.epochs_run = 0
        
        if self.gpu_id == 0:
            print(f"Resuming at epoch {self.epochs_run}")

    def _run_batch(self, x, text_emb, y):
        """Run a single training batch using ViTClassifier train_batch."""
        # Input is (B, D, H, W) where D=15 slices
        # For 2D ViT, we treat slices as channels: (B, D, H, W) -> (B, D, H, W) is already correct
        # No need to add channel dimension - slices are already channels
        
        # Get the underlying model if wrapped in DDP
        model = self.model.module if hasattr(self.model, 'module') else self.model
        
        # ViTClassifier.train_batch requires text_embeddings
        return model.train_batch(
            self.model,
            x,
            text_emb,
            y,
            self.optimizer,
            self.gpu_id,
            temperature=self.temperature,
            contrastive_weight=self.contrastive_weight,
            classification_weight=self.classification_weight,
            class_weight=self.class_weight
        )

    @torch.no_grad()
    def _validate(self):
        """Run validation loop using ViTClassifier validate_batch."""
        if self.gpu_id != 0:
            return float('inf')

        self.model.eval()
        
        # Get the underlying model if wrapped in DDP
        model = self.model.module if hasattr(self.model, 'module') else self.model
        
        total_loss = 0
        preds = []
        labels = []
        
        for batch in self.val_loader:
            x, text_emb, y = batch
            
            # Input is (B, D, H, W) where D=15 slices
            # For 2D ViT, slices are treated as channels - no reshaping needed
            
            loss, logits, labels_batch = model.validate_batch(
                self.model,
                x,
                text_emb,
                y,
                self.gpu_id,
                temperature=self.temperature,
                contrastive_weight=self.contrastive_weight,
                classification_weight=self.classification_weight,
                class_weight=self.class_weight
            )
            
            total_loss += loss
            preds.append(logits)
            labels.append(labels_batch)

        # Compute metrics on rank 0
        if self.gpu_id == 0:
            auc = compute_auc(preds, labels)
            print(f"[Rank 0] Validation AUC: {auc:.4f}")

        avg_loss = total_loss / len(self.val_loader)
        return avg_loss

    def train(self):
        """Main training loop."""
        best_val_loss = float('inf')
        no_improve_counter = 0

        for epoch in range(self.epochs_run, self.max_epochs):
            self.train_loader.sampler.set_epoch(epoch)
            self.model.train()

            total_train_loss = 0
            for x, text_emb, y in tqdm(self.train_loader, desc=f"Epoch {epoch}", disable=self.gpu_id != 0):
                total_train_loss += self._run_batch(x, text_emb, y)

            mean_train_loss = total_train_loss / len(self.train_loader)
            val_loss = self._validate()

            # Rank 0 prints and saves checkpoints
            if self.gpu_id == 0:
                print(f"Epoch {epoch} | Train: {mean_train_loss:.4f} | Val: {val_loss:.4f}")

                # Save best model after warmup
                if epoch > self.warmup_epochs and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_wts = copy.deepcopy(self.model.module.state_dict())
                    torch.save({
                        'model_state_dict': best_model_wts,
                        'epoch': epoch,
                        'val_loss': val_loss,
                        'temperature': self.temperature,
                        'contrastive_weight': self.contrastive_weight,
                        'classification_weight': self.classification_weight,
                    }, self.snapshot_path)
                    no_improve_counter = 0
                    print(f"[Rank 0] New best model saved at epoch {epoch} | Val loss: {val_loss:.4f}")
                elif epoch <= self.warmup_epochs:
                    no_improve_counter = 0
                else:
                    no_improve_counter += 1
                    if no_improve_counter >= self.early_stop_patience:
                        print(f"[Rank 0] No improvement for {self.early_stop_patience} epochs. Early stopping.")
                        break


def main():
    """Main training function."""
    setup_ddp()
    
    # Load data
    train_scans = pd.read_csv("data/train_w_tab.csv", index_col=0)
    val_scans = pd.read_csv("data/val_w_tab.csv", index_col=0)
    print(f"Train: {train_scans.shape[0]} | Val: {val_scans.shape[0]}")

    # Load impression embeddings
    train_embeds = torch.load("data/train_impressions.pth")
    val_embeds = torch.load("data/val_impressions.pth")
    
    # Get embedding dimension from loaded data
    if isinstance(train_embeds, torch.Tensor):
        if train_embeds.dim() == 1:
            embedding_dim = train_embeds.shape[0]
        else:
            embedding_dim = train_embeds.shape[1]
    else:
        # Handle numpy array
        if len(train_embeds.shape) == 1:
            embedding_dim = train_embeds.shape[0]
        else:
            embedding_dim = train_embeds.shape[1]
    
    print(f"Impression embedding dimension: {embedding_dim}")

    # Create datasets
    train_set = ScanNoteDataset(
        patient_ids=train_scans['AccessionNumber'].astype(str).tolist(), 
        labels=train_scans['Targets'].astype(int).tolist(),
        impression_embeds=train_embeds,
        data_dir='./processed_scans_noskull2/', 
        augment=True,
        aug_level='heavy'
    )

    val_set = ScanNoteDataset(
        patient_ids=val_scans['AccessionNumber'].astype(str).tolist(), 
        labels=val_scans['Targets'].astype(int).tolist(),
        impression_embeds=val_embeds,
        data_dir='./processed_scans_noskull2/', 
        augment=False,
    )

    # Create data loaders with shuffle for training
    train_loader = DataLoader(
        train_set,
        batch_size=16,
        sampler=DistributedSampler(train_set, shuffle=True),
        num_workers=16,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=16,
        sampler=DistributedSampler(val_set, shuffle=False),
        num_workers=4,
        pin_memory=True,
    )

    # Initialize ViTClassifier model (2D - treats slices as channels)
    # Input volumes from dataset are (D, H, W) = (15, 256, 256)
    # Model expects (C, H, W) where C=15 slices are treated as channels
    model = ViTClassifier(
        patch_size=16,
        in_channels=15,  # 15 slices treated as channels
        embed_dim=768,
        num_layers=12,
        num_heads=12,
        embedding_dim=embedding_dim,  # Match impression embedding dimension
        dropout=0.1,
        classifier_dropout=0.2,
    )
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    # Create trainer with loss weights
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        snapshot_path="models/vit_classifier/ddp_vit_classifier.pt",
        max_epochs=200,
        early_stop_patience=20,
        warmup_epochs=10,
        temperature=0.07,
        contrastive_weight=0.9,
        classification_weight=0.1,
        class_weight=None,  # Can set for imbalanced datasets
    )

    trainer.train()
    destroy_process_group()


if __name__ == "__main__":
    main()
