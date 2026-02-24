"""
Utility functions for MSTT (Multi-Scale Temporal Transformer)
=============================================================
Contains common utilities, data loading, and evaluation functions.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, 
    accuracy_score, precision_score, recall_score
)
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt



DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_FEATURES = 17
NUM_TIMESTEPS = 15
NUM_CLASSES = 3
CROP_CLASSES = ['Gram', 'Mustard', 'Wheat']

# Feature column names
FEATURE_COLS = [
    'B2', 'B3', 'B4', 'B5', 'B8', 'B11',  # Spectral bands
    'NDVI', 'NDRE', 'EVI2', 'SAVI', 'LSWI', 'RVI', 'DpRVI',  # Vegetation indices
    'VH', 'VV', 'VH_VV_ratio', 'VV_VH_ratio'  # SAR features
]

def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============================================================================
# DATA LOADING
# ============================================================================

def get_dataloaders(
    data_path: str,
    batch_size: int = 64,
    num_workers: int = 0,
    force_resplit: bool = False,
    verify_split: bool = True
) -> Dict[str, DataLoader]:
    """
    Load and prepare data from CSV file.
    
    Args:
        data_path: Path to CSV file
        batch_size: Batch size for dataloaders
        num_workers: Number of workers for data loading
        force_resplit: If True, ignore existing splits
        verify_split: If True, print split statistics
        
    Returns:
        Dictionary with 'train', 'val', 'test' DataLoaders
    """
    print(f"Loading data from {data_path}...")
    
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df):,} rows, {df['seq_no'].nunique():,} sequences")
    
    # Identify feature columns
    meta_cols = ['seq_no', 'cropname', 'date', 'time_step', 'split']
    feature_cols = [c for c in df.columns if c not in meta_cols and df[c].dtype in ['float64', 'int64', 'float32', 'int32']]
    
    # Limit to 17 features if more
    if len(feature_cols) > NUM_FEATURES:
        feature_cols = feature_cols[:NUM_FEATURES]
    
    print(f"Using {len(feature_cols)} features")
    
    # Map crop names to indices
    crop_to_idx = {'Gram': 0, 'Mustard': 1, 'Wheat': 2}
    
    def process_split(split_df):
        sequences = []
        labels = []
        
        for seq_no, group in split_df.groupby('seq_no'):
            group = group.sort_values('time_step') if 'time_step' in group.columns else group
            features = group[feature_cols].values[:NUM_TIMESTEPS]
            
            if len(features) < NUM_TIMESTEPS:
                pad = np.zeros((NUM_TIMESTEPS - len(features), len(feature_cols)))
                features = np.vstack([features, pad])
            
            sequences.append(features)
            labels.append(crop_to_idx.get(group['cropname'].iloc[0], 0))
        
        return np.array(sequences, dtype=np.float32), np.array(labels, dtype=np.int64)
    
    # Check for pre-defined splits
    if 'split' in df.columns and not force_resplit:
        print("Using pre-defined splits from 'split' column")
        X_train, y_train = process_split(df[df['split'] == 'train'])
        X_val, y_val = process_split(df[df['split'] == 'val'])
        X_test, y_test = process_split(df[df['split'] == 'test'])
    else:
        # Create splits manually
        grouped = df.groupby('seq_no')
        sequences = []
        labels = []
        
        for seq_no, group in grouped:
            group = group.sort_values('time_step') if 'time_step' in group.columns else group
            features = group[feature_cols].values[:NUM_TIMESTEPS]
            
            if len(features) < NUM_TIMESTEPS:
                pad = np.zeros((NUM_TIMESTEPS - len(features), len(feature_cols)))
                features = np.vstack([features, pad])
            
            sequences.append(features)
            labels.append(crop_to_idx.get(group['cropname'].iloc[0], 0))
        
        X = np.array(sequences, dtype=np.float32)
        y = np.array(labels, dtype=np.int64)
        
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
    
    # Normalize data
    n_train, n_timesteps, n_features = X_train.shape
    
    X_train_2d = X_train.reshape(-1, n_features)
    X_val_2d = X_val.reshape(-1, n_features)
    X_test_2d = X_test.reshape(-1, n_features)
    
    scaler = StandardScaler()
    X_train_2d = scaler.fit_transform(X_train_2d)
    X_val_2d = scaler.transform(X_val_2d)
    X_test_2d = scaler.transform(X_test_2d)
    
    X_train = X_train_2d.reshape(n_train, n_timesteps, n_features).astype(np.float32)
    X_val = X_val_2d.reshape(len(X_val), n_timesteps, n_features).astype(np.float32)
    X_test = X_test_2d.reshape(len(X_test), n_timesteps, n_features).astype(np.float32)
    
    # Create DataLoaders
    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    val_ds = TensorDataset(torch.tensor(X_val), torch.tensor(y_val))
    test_ds = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))
    
    dataloaders = {
        'train': DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        'val': DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        'test': DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    }
    
    if verify_split:
        print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        for split_name, y_split in [('Train', y_train), ('Val', y_val), ('Test', y_test)]:
            print(f"  {split_name}: ", end="")
            for i, cls in enumerate(CROP_CLASSES):
                count = (y_split == i).sum()
                print(f"{cls}={count} ", end="")
            print()
    
    return dataloaders


# ============================================================================
# TRAINING UTILITIES
# ============================================================================

class EarlyStopping:
    """Early stopping to stop training when validation score stops improving."""
    
    def __init__(self, patience: int = 10, mode: str = 'max', min_delta: float = 0.0):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self._best_weights = None
    
    def __call__(self, score: float, model: nn.Module) -> bool:
        if self.best_score is None:
            self.best_score = score
            self._best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return False
        
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self._best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        
        return False
    
    def restore_best_weights(self, model: nn.Module):
        if self._best_weights is not None:
            model.load_state_dict(self._best_weights)


class CosineWarmupScheduler:
    """Cosine annealing with warmup."""
    
    def __init__(self, optimizer, warmup_steps: int, total_steps: int):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.current_step = 0
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]
    
    def step(self):
        self.current_step += 1
        
        if self.current_step < self.warmup_steps:
            lr_mult = self.current_step / self.warmup_steps
        else:
            progress = (self.current_step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            lr_mult = 0.5 * (1 + np.cos(np.pi * progress))
        
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg['lr'] = base_lr * lr_mult
    
    def get_lr(self) -> float:
        """Get the current learning rate."""
        return self.optimizer.param_groups[0]['lr']


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross entropy with label smoothing."""
    
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        n_classes = pred.size(-1)
        log_preds = F.log_softmax(pred, dim=-1)
        
        loss = -log_preds.sum(dim=-1).mean()
        nll = F.nll_loss(log_preds, target)
        
        return (1 - self.smoothing) * nll + self.smoothing * loss / n_classes


# ============================================================================
# MIXUP AUGMENTATION
# ============================================================================

def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0) -> Tuple:
    """Mixup data augmentation."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred: torch.Tensor, y_a: torch.Tensor, y_b: torch.Tensor, lam: float) -> torch.Tensor:
    """Compute mixup loss."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def temporal_mask(x: torch.Tensor, mask_ratio: float = 0.2, max_masks: int = 3) -> torch.Tensor:
    """
    Temporal masking augmentation: randomly zero out timesteps.
    
    Args:
        x: [B, T, F] - Input tensor
        mask_ratio: Probability of masking each timestep
        max_masks: Maximum number of timesteps to mask
        
    Returns:
        x_masked: [B, T, F] - Masked tensor
    """
    B, T, F = x.shape
    x_masked = x.clone()
    
    # For each sample in batch, randomly select timesteps to mask
    for i in range(B):
        # Determine number of timesteps to mask (1 to max_masks)
        num_masks = np.random.randint(1, min(max_masks + 1, T))
        # Randomly select which timesteps to mask
        mask_indices = np.random.choice(T, size=num_masks, replace=False)
        # Zero out selected timesteps
        x_masked[i, mask_indices, :] = 0.0
    
    return x_masked

# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device = DEVICE
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate model on a dataloader.
    
    Returns:
        metrics: Dictionary of metrics
        y_true: True labels
        y_pred: Predicted labels
        y_probs: Predicted probabilities
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            logits = model(x)
            probs = F.softmax(logits, dim=-1)
            
            all_preds.extend(logits.argmax(dim=-1).cpu().numpy())
            all_labels.extend(y.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_probs = np.array(all_probs)
    
    # Compute metrics
    metrics = compute_metrics(y_true, y_pred, y_probs)
    
    return metrics, y_true, y_pred, y_probs


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_probs: np.ndarray = None) -> Dict[str, float]:
    """Compute classification metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'precision': precision_score(y_true, y_pred, average='macro'),
        'recall': recall_score(y_true, y_pred, average='macro')
    }
    
    # Per-class F1
    f1_per_class = f1_score(y_true, y_pred, average=None)
    for i, cls in enumerate(CROP_CLASSES):
        if i < len(f1_per_class):
            metrics[f'f1_{cls}'] = f1_per_class[i]
    
    return metrics


def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray):
    """Print sklearn classification report."""
    print(classification_report(y_true, y_pred, target_names=CROP_CLASSES))


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def save_checkpoint(model: nn.Module, path: str, optimizer=None, epoch: int = 0):
    """Save model checkpoint."""
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'epoch': epoch
    }
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    torch.save(checkpoint, path)

# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, save_path: str):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=CROP_CLASSES, yticklabels=CROP_CLASSES,
           title='Confusion Matrix',
           ylabel='True label',
           xlabel='Predicted label')
    
    # Rotate tick labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    fig.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrix to {save_path}")


def plot_training_curves(history: Dict[str, List[float]], save_path: str):
    """Plot and save training curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(history['train_loss'], label='Train Loss', color='blue')
    if 'val_loss' in history:
        axes[0].plot(history['val_loss'], label='Val Loss', color='orange')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[1].plot(history['train_acc'], label='Train Acc', color='blue')
    if 'val_acc' in history:
        axes[1].plot(history['val_acc'], label='Val Acc', color='orange')
    if 'val_f1' in history:
        axes[1].plot(history['val_f1'], label='Val F1', color='green', linestyle='--')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Score')
    axes[1].set_title('Training and Validation Metrics')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved training curves to {save_path}")
