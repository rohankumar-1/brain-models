# Training Code Review - Issues Found

## Critical Issues

### 1. **Dimension Mismatch: Tabular Features vs Impression Embeddings**
**Location**: `main()` function, lines 185-226

**Problem**: 
- Model is initialized with `tab_dim=len(FEATS)` where `FEATS` comes from CSV columns (tabular clinical features)
- Dataset uses `impression_embeds` which are text embeddings (likely from a language model)
- These have completely different dimensions!

**Example**:
```python
FEATS = [c for c in train_scans if c not in ['Targets', 'AccessionNumber', 'DurableKey']]
# FEATS might be: ['Age', 'Gender', 'BloodPressure', ...] = maybe 10-20 features

model = EfficientNet(latent_dim=1024, tab_dim=len(FEATS))  # tab_dim = 10-20

# But dataset uses:
train_embeds = torch.load("data/train_impressions.pth")  # Likely shape: [N, 512] or [N, 768]
```

**Fix**: Either:
- Use `Scan3DDataset` with actual tabular features from CSV
- OR change model initialization to use impression embedding dimension:
  ```python
  train_embeds = torch.load("data/train_impressions.pth")
  tab_dim = train_embeds.shape[1]  # Get dimension from embeddings
  model = EfficientNet(latent_dim=1024, tab_dim=tab_dim)
  ```

### 2. **Snapshot Loading Bug - Epoch Tracking**
**Location**: `_load_snapshot()` method, line 56

**Problem**: 
- `epochs_run` is always reset to 0, so training won't resume from the correct epoch
- Snapshot should contain epoch information

**Fix**:
```python
def _load_snapshot(self, path):
    loc = f"cuda:{self.gpu_id}"
    snap = torch.load(path, map_location=loc)
    
    # Handle both state_dict-only and full checkpoint formats
    if isinstance(snap, dict) and 'model_state_dict' in snap:
        self.model.load_state_dict(snap['model_state_dict'])
        self.epochs_run = snap.get('epoch', 0)
    else:
        self.model.load_state_dict(snap)
        self.epochs_run = 0  # Unknown epoch if not saved
    
    if self.gpu_id == 0:
        print(f"Resuming at epoch {self.epochs_run}")
```

And update saving:
```python
torch.save({
    'model_state_dict': best_model_wts,
    'epoch': epoch,
    'val_loss': val_loss
}, self.snapshot_path)
```

## Moderate Issues

### 3. **Missing Shuffle in DistributedSampler**
**Location**: `main()` function, line 213

**Problem**: Training sampler doesn't shuffle data

**Fix**:
```python
train_loader = DataLoader(
    train_set,
    batch_size=16,
    sampler=DistributedSampler(train_set, shuffle=True),  # Add shuffle=True
    num_workers=16,
    pin_memory=True,
)
```

### 4. **Hardcoded Validation Loss Parameter**
**Location**: Previously in `_validate()`, but now fixed with `validate_batch`

**Status**: ✅ Fixed - now uses model-specific `validate_batch` methods

## Minor Issues / Suggestions

### 5. **No Gradient Clipping**
Consider adding gradient clipping for stability:
```python
torch.nn.utils.clip_grad_norm_(self.model.module.parameters(), max_norm=1.0)
```

### 6. **Learning Rate Scheduling**
No learning rate scheduling - consider adding:
```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5
)
# Then in training loop:
scheduler.step(val_loss)
```

### 7. **Mixed Precision Training**
Consider using AMP for faster training:
```python
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
# In train_batch:
with autocast():
    loss = ...
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### 8. **DataLoader Drop Last**
Consider `drop_last=True` for consistent batch sizes:
```python
DataLoader(..., drop_last=True)
```

## Summary

**Must Fix**:
1. Dimension mismatch between tabular features and impression embeddings
2. Snapshot loading epoch tracking

**Should Fix**:
3. Add shuffle to DistributedSampler

**Nice to Have**:
4. Gradient clipping
5. Learning rate scheduling
6. Mixed precision training

