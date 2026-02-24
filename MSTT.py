import os
import argparse
import json
import math
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.swa_utils import AveragedModel, SWALR

from utils import (
    DEVICE, NUM_FEATURES, NUM_TIMESTEPS, NUM_CLASSES, CROP_CLASSES, FEATURE_COLS,
    set_seed, get_dataloaders,
    EarlyStopping, CosineWarmupScheduler, LabelSmoothingCrossEntropy,
    mixup_data, mixup_criterion, temporal_mask,
    evaluate_model, compute_metrics,
    plot_confusion_matrix, plot_training_curves,
    print_classification_report, count_parameters, save_checkpoint
)

# Feature indices for splitting
OPTICAL_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]  # B2-B11 + 7 vegetation indices
SAR_INDICES = [13, 14, 15, 16]  # VH, VV, VH_VV_ratio, VV_VH_ratio

assert len(OPTICAL_INDICES) == 13, "Optical should have 13 features"
assert len(SAR_INDICES) == 4, "SAR should have 4 features"
assert len(OPTICAL_INDICES) + len(SAR_INDICES) == NUM_FEATURES, "Total features mismatch"


# ============================================================================
# STEP 1: Multi-Scale Input Embedding
# ============================================================================

class MultiScaleEmbedding(nn.Module):
    """
    Multi-Scale Input Embedding using parallel 1D convolutions with different kernel sizes.
    
    Captures temporal patterns at multiple scales:
    - Scale 1 (Immediate): Kernel=1 → Instantaneous spectral value
    - Scale 2 (Local):     Kernel=3 → 3-step short-term trend
    - Scale 3 (Regional):  Kernel=5 → 5-step seasonal trend
    
    Output is a rich "Multi-Scale Token" for every time step.
    """
    
    def __init__(self, input_dim: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        
        # Calculate per-scale dimension (divide d_model by 3 scales)
        self.scale_dim = d_model // 3
        self.d_model = d_model
        
        # Scale 1: Immediate (kernel=1) - Instantaneous spectral value
        self.conv_scale1 = nn.Sequential(
            nn.Conv1d(input_dim, self.scale_dim, kernel_size=1),
            nn.BatchNorm1d(self.scale_dim),
            nn.GELU()
        )
        
        # Scale 2: Local (kernel=3) - 3-step short-term trend
        self.conv_scale2 = nn.Sequential(
            nn.Conv1d(input_dim, self.scale_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(self.scale_dim),
            nn.GELU()
        )
        
        # Scale 3: Regional (kernel=5) - 5-step seasonal trend
        self.conv_scale3 = nn.Sequential(
            nn.Conv1d(input_dim, self.scale_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(self.scale_dim),
            nn.GELU()
        )
        
        # Final projection to ensure exact d_model dimension
        concat_dim = self.scale_dim * 3
        self.output_proj = nn.Sequential(
            nn.Linear(concat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, input_dim] - Input tensor
            
        Returns:
            [B, T, d_model] - Multi-scale embedded tokens
        """
        # Permute for Conv1d: [B, T, C] -> [B, C, T]
        x = x.permute(0, 2, 1)
        
        # Apply parallel convolutions
        s1 = self.conv_scale1(x)  # [B, scale_dim, T]
        s2 = self.conv_scale2(x)  # [B, scale_dim, T]
        s3 = self.conv_scale3(x)  # [B, scale_dim, T]
        
        # Concatenate scales: [B, scale_dim*3, T]
        multi_scale = torch.cat([s1, s2, s3], dim=1)
        
        # Permute back: [B, C, T] -> [B, T, C]
        multi_scale = multi_scale.permute(0, 2, 1)
        
        # Project to d_model
        output = self.output_proj(multi_scale)
        
        return output


# ============================================================================
# STEP 2: Hyper-Fusion (Cross-Attention Bridge)
# ============================================================================

class CrossModalAttention(nn.Module):
    """
    Cross-Modal Attention Block for Hyper-Fusion.
    
    Allows one modality to query and attend to another modality:
    - Optical Query → SAR: "I see a dip here, do you see texture change?"
    - SAR Query → Optical: "I see roughness, is it green vegetation?"
    
    Result: Unified feature set where Optical is enriched with SAR context and vice-versa.
    """
    
    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        
        # Cross-attention: query attends to key/value from other modality
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization and dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Feed-forward network after cross-attention
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )
    
    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        """
        Args:
            query: [B, T, d_model] - Query modality (e.g., Optical)
            key_value: [B, T, d_model] - Key/Value modality (e.g., SAR)
            
        Returns:
            [B, T, d_model] - Query enriched with key_value context
        """
        # Cross-attention with residual
        attn_output, _ = self.cross_attn(query, key_value, key_value)
        x = self.norm1(query + self.dropout(attn_output))
        
        # FFN with residual
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        
        return x


class HyperFusionBridge(nn.Module):
    """
    Bidirectional Cross-Modal Fusion Bridge.
    
    Both modalities exchange information:
    1. Optical attends to SAR (fixing cloud noise with texture info)
    2. SAR attends to Optical (adding spectral context to roughness)
    
    Returns unified representations for both streams.
    """
    
    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        
        # Optical → SAR cross-attention
        self.optical_to_sar = CrossModalAttention(d_model, nhead, dropout)
        
        # SAR → Optical cross-attention
        self.sar_to_optical = CrossModalAttention(d_model, nhead, dropout)
        
        # Fusion gate to control information flow
        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
    
    def forward(
        self, 
        optical: torch.Tensor, 
        sar: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            optical: [B, T, d_model] - Optical stream features
            sar: [B, T, d_model] - SAR stream features
            
        Returns:
            Tuple of:
            - fused_optical: [B, T, d_model] - Optical enriched with SAR
            - fused_sar: [B, T, d_model] - SAR enriched with Optical
        """
        # Cross-modal attention in both directions
        optical_enriched = self.optical_to_sar(optical, sar)
        sar_enriched = self.sar_to_optical(sar, optical)
        
        return optical_enriched, sar_enriched


# ============================================================================
# STEP 3: Temporal Transformer Encoder
# ============================================================================

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for temporal sequences."""
    
    def __init__(self, d_model: int, max_len: int = 15, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create constant 'pe' matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding. x: [B, T, D]"""
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TemporalTransformerEncoder(nn.Module):
    """
    Core Temporal Transformer Encoder - The "Brain" of the model.
    
    Uses self-attention to analyze the full temporal sequence.
    Learns patterns like: "Low Greenness at Step 2 + High Texture at Step 8 = Wheat"
    """
    
    def __init__(
        self, 
        d_model: int, 
        nhead: int = 4, 
        num_layers: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-norm for better gradient flow
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output normalization
        self.output_norm = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, d_model] - Input sequence
            
        Returns:
            [B, T, d_model] - Temporally encoded sequence
        """
        x = self.pos_encoder(x)
        x = self.transformer(x)
        x = self.output_norm(x)
        return x


# ============================================================================
# STEP 4: Cross-Scale Pooling (Pyramid Aggregation)
# ============================================================================

class PyramidPooling(nn.Module):
    """
    Cross-Scale Pooling with Pyramid Aggregation.
    
    Instead of just averaging (which loses detail), we aggregate at multiple resolutions:
    - Global Pool: Average of all 15 steps → General season health
    - Local Pool: Max-Pooling → Captures peak events (e.g., maximum greenness day)
    
    Fusion: Concatenate Global and Local summaries into one final vector.
    """
    
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        
        self.d_model = d_model
        
        # Global pooling path
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Local pooling path (max pooling for peak detection)
        self.local_pool = nn.AdaptiveMaxPool1d(1)
        
        # Additional temporal attention for weighted pooling
        self.temporal_attention = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.Tanh(),
            nn.Linear(d_model // 4, 1)
        )
        
        # Fusion layer for combining all aggregations
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, d_model] - Temporal sequence
            
        Returns:
            [B, d_model * 2] - Aggregated representation
        """
        B, T, D = x.shape
        
        # 1. Global Average Pooling - General season health
        x_permuted = x.permute(0, 2, 1)  # [B, D, T]
        global_feat = self.global_pool(x_permuted).squeeze(-1)  # [B, D]
        
        # 2. Local Max Pooling - Peak events
        local_feat = self.local_pool(x_permuted).squeeze(-1)  # [B, D]
        
        # 3. Attention-weighted pooling - Learned importance
        attn_weights = self.temporal_attention(x)  # [B, T, 1]
        attn_weights = F.softmax(attn_weights, dim=1)
        attn_feat = (x * attn_weights).sum(dim=1)  # [B, D]
        
        # Concatenate all aggregations
        combined = torch.cat([global_feat, local_feat, attn_feat], dim=-1)  # [B, D*3]
        
        # Fuse to final representation
        output = self.fusion(combined)  # [B, D*2]
        
        return output


# ============================================================================
# STEP 5: Classification Head
# ============================================================================
class ClassificationHead(nn.Module):
    def __init__(
        self, 
        input_dim: int, 
        num_classes: int = 3, 
        hidden_dim: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        # --- NEW: Xavier Initialization ---
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)

# Add this SE Block class before MSTT
class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block to re-weight channels dynamically."""
    def __init__(self, channel, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B, C, T]
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)

# ... [Keep MultiScaleEmbedding, CrossModalAttention, HyperFusionBridge as is] ...

class UnifiedMSTT(nn.Module):
    """
    Unified Multi-Scale Temporal Transformer.
    Merges streams EARLIER to allow joint temporal-modal learning.
    """
    def __init__(
        self,
        optical_dim: int = 13,
        sar_dim: int = 4,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 6,  # Increased depth for single stream
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.2
    ):
        super().__init__()
        
        # Step 1: Embeddings
        self.optical_embedding = MultiScaleEmbedding(optical_dim, d_model, dropout)
        self.sar_embedding = MultiScaleEmbedding(sar_dim, d_model, dropout)
        
        # Squeeze-and-Excitation Refinement (New)
        self.se_optical = SEBlock(d_model)
        self.se_sar = SEBlock(d_model)

        # Step 2: Hyper-Fusion
        self.hyper_fusion = HyperFusionBridge(d_model, nhead, dropout)
        
        # Step 3: Unified Transformer (New)
        # We project the concatenated features (d_model*2) back to d_model
        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Deeper, single transformer
        self.transformer = TemporalTransformerEncoder(d_model, nhead, num_layers, dropout)
        
        # Step 4: Pooling
        self.pooling = PyramidPooling(d_model, dropout)
        
        # Step 5: Head
        self.classifier = ClassificationHead(
            input_dim=d_model * 2, # Output of pooling
            num_classes=num_classes,
            hidden_dim=256,
            dropout=dropout
        )

    def forward(self, x, return_features=False):
        # Split
        x_optical = x[:, :, OPTICAL_INDICES]
        x_sar = x[:, :, SAR_INDICES]
        
        # Embed
        opt_emb = self.optical_embedding(x_optical) # [B, T, D]
        sar_emb = self.sar_embedding(x_sar)         # [B, T, D]
        
        # SE Block Refinement (Apply on channel dim [B, D, T])
        opt_emb = self.se_optical(opt_emb.permute(0, 2, 1)).permute(0, 2, 1)
        sar_emb = self.se_sar(sar_emb.permute(0, 2, 1)).permute(0, 2, 1)

        # Hyper-Fusion
        opt_fused, sar_fused = self.hyper_fusion(opt_emb, sar_emb)
        
        # CONCATENATE & PROJECT (The Key Change)
        # Combine information [B, T, D*2]
        combined_seq = torch.cat([opt_fused, sar_fused], dim=-1)
        # Project back to [B, T, D] for processing
        unified_seq = self.fusion_proj(combined_seq)
        
        # Deep Temporal Processing
        context_seq = self.transformer(unified_seq)
        
        # Pool
        pooled = self.pooling(context_seq)
        
        # Classify
        logits = self.classifier(pooled)
        
        return logits
# ============================================================================
# COMPLETE MODEL: Multi-Scale Temporal Transformer (MSTT)
# ============================================================================
class MSTT(nn.Module):
    """
    Multi-Scale Temporal Transformer (MSTT) for Crop Classification.
    """
    
    def __init__(
        self,
        optical_dim: int = 13,
        sar_dim: int = 4,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.optical_dim = optical_dim
        self.sar_dim = sar_dim
        self.d_model = d_model
        
        # --- NEW: Learnable Input Normalization ---
        # Squashes raw inputs (0-10000) to standard range (-1 to 1)
        self.input_norm = nn.BatchNorm1d(optical_dim + sar_dim)
        
        # Step 1: Multi-Scale Input Embedding
        self.optical_embedding = MultiScaleEmbedding(optical_dim, d_model, dropout)
        self.sar_embedding = MultiScaleEmbedding(sar_dim, d_model, dropout)
        
        # Step 2: Hyper-Fusion
        self.hyper_fusion = HyperFusionBridge(d_model, nhead, dropout)
        
        # Step 3: Temporal Transformer
        self.optical_transformer = TemporalTransformerEncoder(d_model, nhead, num_layers, dropout)
        self.sar_transformer = TemporalTransformerEncoder(d_model, nhead, num_layers, dropout)
        
        # Step 4: Pooling
        self.optical_pooling = PyramidPooling(d_model, dropout)
        self.sar_pooling = PyramidPooling(d_model, dropout)
        
        # Step 5: Head
        self.classifier = ClassificationHead(
            input_dim=d_model * 4,
            num_classes=num_classes,
            hidden_dim=256,
            dropout=dropout
        )
    
    def forward(
        self, 
        x: torch.Tensor, 
        return_features: bool = False
    ) -> torch.Tensor:
        
        # --- NEW: Apply Normalization First ---
        # BatchNorm expects [Batch, Features, Time]
        x = x.permute(0, 2, 1)      # [B, T, F] -> [B, F, T]
        x = self.input_norm(x)      # Normalize
        x = x.permute(0, 2, 1)      # [B, F, T] -> [B, T, F]

        # Split into Optical and SAR
        x_optical = x[:, :, OPTICAL_INDICES]  # [B, T, 13]
        x_sar = x[:, :, SAR_INDICES]          # [B, T, 4]
        
        # Step 1: Embedding
        optical_embedded = self.optical_embedding(x_optical)
        sar_embedded = self.sar_embedding(x_sar)
        
        # Step 2: Hyper-Fusion
        optical_fused, sar_fused = self.hyper_fusion(optical_embedded, sar_embedded)
        
        # Step 3: Transformer
        optical_temporal = self.optical_transformer(optical_fused)
        sar_temporal = self.sar_transformer(sar_fused)
        
        # Step 4: Pooling
        optical_pooled = self.optical_pooling(optical_temporal)
        sar_pooled = self.sar_pooling(sar_temporal)
        
        # Concatenate
        combined = torch.cat([optical_pooled, sar_pooled], dim=-1)
        
        # Step 5: Classify
        logits = self.classifier(combined)
        
        if return_features:
            features = {
                'optical_pooled': optical_pooled,
                'sar_pooled': sar_pooled,
                'combined': combined
            }
            return logits, features
        
        return logits

# ============================================================================
# TRAINING FUNCTION
# ============================================================================

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance."""
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


def train_mstt(
    model: MSTT,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    use_mixup: bool = True,
    mixup_alpha: float = 0.2,
    use_temporal_mask: bool = True,
    temporal_mask_prob: float = 0.3,
    use_swa: bool = True,
    swa_start_pct: float = 0.7,
    swa_lr: float = 1e-4,
    device: torch.device = DEVICE,
    save_dir: str = 'results_mstt'
) -> Dict[str, List[float]]:
    """
    Train the MSTT model with SWA and Temporal Masking.
    
    Args:
        model: MSTT model to train
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        epochs: Number of training epochs
        lr: Initial learning rate
        weight_decay: L2 regularization weight
        use_mixup: Whether to use mixup augmentation
        mixup_alpha: Mixup alpha parameter
        use_temporal_mask: Whether to use temporal masking
        temporal_mask_prob: Probability of applying temporal masking
        use_swa: Whether to use Stochastic Weight Averaging
        swa_start_pct: When to start SWA (fraction of total epochs)
        swa_lr: SWA learning rate
        device: Device to train on
        save_dir: Directory to save results
    """
    print("\n" + "=" * 60)
    print("TRAINING: MULTI-SCALE TEMPORAL TRANSFORMER (MSTT)")
    print("=" * 60)
    print(f"Trainable parameters: {count_parameters(model):,}")
    print(f"SWA: {'Enabled (start epoch ' + str(int(epochs * swa_start_pct)) + ')' if use_swa else 'Disabled'}")
    print(f"Temporal Masking: {'Enabled (' + str(int(temporal_mask_prob*100)) + '%)' if use_temporal_mask else 'Disabled'}")
    
    os.makedirs(save_dir, exist_ok=True)
    
    # CUDA Memory Management - Clear cache before training
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        import gc
        gc.collect()
        print(f"[CUDA] Memory cleared. Available: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    model = model.to(device)
    
    # DIAGNOSTIC: Verify model outputs RAW LOGITS
    print("\n[DIAGNOSTIC] Verifying model outputs...")
    model.eval()
    with torch.no_grad():
        x_sample, y_sample = next(iter(train_loader))
        x_sample = x_sample[:4].to(device)
        logits_sample = model(x_sample)
        
        print(f"  Sample logits shape: {logits_sample.shape} (should be [batch, {NUM_CLASSES}])")
        print(f"  Sample logits range: [{logits_sample.min():.4f}, {logits_sample.max():.4f}]")
        print(f"  ✓ Logits are RAW (no softmax) - values can be negative" if logits_sample.min() < 0 
              else "  ⚠ WARNING: Logits are all positive - check if softmax is in model!")
    
    model.train()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    # Use FocalLoss instead of LabelSmoothing for better hard example handling
    criterion = FocalLoss(gamma=3.0, alpha=1.0)
    print(f"[LOSS] Using FocalLoss with gamma=3.0 (aggressive hard example mining)")
    
    # Scheduler
    total_steps = epochs * len(train_loader)
    scheduler = CosineWarmupScheduler(
        optimizer,
        warmup_steps=len(train_loader) * 2,
        total_steps=total_steps
    )
    
    # SWA setup
    swa_start_epoch = int(epochs * swa_start_pct)
    swa_model = None
    swa_scheduler = None
    if use_swa:
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=swa_lr)
    
    # Early stopping with increased patience
    early_stopping = EarlyStopping(patience=30, mode='max')
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}
    
    # Setup live plotting
    import matplotlib.pyplot as plt
    plt.ion()  # Enable interactive mode
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('MSTT Training Progress', fontsize=14, fontweight='bold')
    
    def update_live_plot(history, epoch, save_dir):
        """Update training curves visualization each epoch."""
        for ax in axes:
            ax.clear()
        
        epochs_range = range(1, len(history['train_loss']) + 1)
        
        # Plot 1: Loss curves
        axes[0].plot(epochs_range, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        axes[0].plot(epochs_range, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Loss Curves')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Accuracy curves
        axes[1].plot(epochs_range, history['train_acc'], 'b-', label='Train Acc', linewidth=2)
        axes[1].plot(epochs_range, history['val_acc'], 'r-', label='Val Acc', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Accuracy Curves')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim([0.5, 1.0])
        
        # Plot 3: F1 score
        axes[2].plot(epochs_range, history['val_f1'], 'g-', label='Val F1 (Macro)', linewidth=2)
        best_f1_idx = np.argmax(history['val_f1'])
        axes[2].axvline(x=best_f1_idx + 1, color='orange', linestyle='--', alpha=0.7, label=f'Best: {history["val_f1"][best_f1_idx]:.4f}')
        axes[2].scatter([best_f1_idx + 1], [history['val_f1'][best_f1_idx]], color='orange', s=100, zorder=5)
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('F1 Score')
        axes[2].set_title('Validation F1 Score')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        axes[2].set_ylim([0.5, 1.0])
        
        plt.tight_layout()
        
        # Save the figure
        plt.savefig(os.path.join(save_dir, 'live_training_curves.png'), dpi=100, bbox_inches='tight')
        
        # Update display
        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.1)
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        # Check if we're in SWA phase
        in_swa_phase = use_swa and epoch >= swa_start_epoch
        
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            
            # Apply temporal masking with probability
            if use_temporal_mask and np.random.random() < temporal_mask_prob:
                x = temporal_mask(x, max_masks=3)
            
            if use_mixup and np.random.random() < 0.5:
                x_mixed, y_a, y_b, lam = mixup_data(x, y, alpha=mixup_alpha)
                logits = model(x_mixed)
                loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
            else:
                logits = model(x)
                loss = criterion(logits, y)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            
            # Use SWA scheduler after swa_start_epoch
            if in_swa_phase:
                swa_scheduler.step()
            else:
                scheduler.step()
            
            train_loss += loss.item()
            preds = logits.argmax(dim=-1)
            train_correct += (preds == y).sum().item()
            train_total += y.size(0)
        
        train_loss /= len(train_loader)
        train_acc = train_correct / train_total
        
        # CUDA Memory Management - Clear cache after each epoch
        if torch.cuda.is_available() and epoch % 5 == 0:
            torch.cuda.empty_cache()
        
        # Update SWA model after each epoch in SWA phase
        if in_swa_phase and swa_model is not None:
            swa_model.update_parameters(model)
        
        # Validation
        val_metrics, _, _, _ = evaluate_model(model, val_loader, device)
        
        # Compute validation loss separately (not in evaluate_model)
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x_val, y_val in val_loader:
                x_val, y_val = x_val.to(device), y_val.to(device)
                logits_val = model(x_val)
                val_loss += criterion(logits_val, y_val).item()
        val_loss /= len(val_loader)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1_macro'])
        
        swa_marker = " [SWA]" if in_swa_phase else ""
        print(f"Epoch {epoch+1:3d}/{epochs}{swa_marker} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Acc: {val_metrics['accuracy']:.4f} | Val Loss: {val_loss:.4f} | "
              f"Val F1: {val_metrics['f1_macro']:.4f} | LR: {scheduler.get_lr():.2e}")
        
        # Update live training curves
        try:
            update_live_plot(history, epoch, save_dir)
        except Exception as e:
            pass  # Continue training even if plotting fails
        
        # Early stopping (only before SWA phase)
        if not in_swa_phase and early_stopping(val_metrics['f1_macro'], model):
            print(f"Early stopping triggered at epoch {epoch+1}")
            break
    
    # Finalize SWA: update batch norm statistics
    if use_swa and swa_model is not None:
        print("\n[SWA] Updating batch normalization statistics...")
        # We need to run the SWA model through the training data to update BN
        swa_model = swa_model.to(device)
        swa_model.train()
        with torch.no_grad():
            for x, _ in train_loader:
                x = x.to(device)
                swa_model(x)
        
        # Save SWA model
        torch.save(swa_model.module.state_dict(), os.path.join(save_dir, 'mstt_swa.pt'))
        print(f"✓ SWA model saved to {save_dir}/mstt_swa.pt")
        
        # Use SWA model for final evaluation
        model.load_state_dict(swa_model.module.state_dict())
    else:
        # Restore best weights (non-SWA)
        early_stopping.restore_best_weights(model)
    
    # Save model
    torch.save(model.state_dict(), os.path.join(save_dir, 'mstt_best.pt'))
    print(f"\n✓ Training complete. Best F1: {early_stopping.best_score:.4f}")
    
    return history


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_mstt(
    data_path: str = 'data/30k_data_fixed.csv',
    d_model: int = 128,
    nhead: int = 8,
    num_layers: int = 6,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 3e-4,
    dropout: float = 0.3,
    seed: int = 42,
    save_dir: str = 'results_mstt'
):
    """
    Complete MSTT training and evaluation pipeline.
    """
    set_seed(seed)
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "=" * 70)
    print("MULTI-SCALE TEMPORAL TRANSFORMER (MSTT)")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"d_model: {d_model}, nhead: {nhead}, layers: {num_layers}")
    print(f"Optical features: {len(OPTICAL_INDICES)}, SAR features: {len(SAR_INDICES)}")
    
    dataloaders = get_dataloaders(
        data_path, 
        batch_size=batch_size,
        force_resplit=False,
        verify_split=True
    )
    
    # Create model
    model = MSTT(
        optical_dim=13,
        sar_dim=4,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        num_classes=NUM_CLASSES,
        dropout=dropout
    )
    
    print(f"\nModel Parameters: {count_parameters(model):,}")
    
    # Train
    history = train_mstt(
        model, dataloaders['train'], dataloaders['val'],
        epochs=epochs, lr=lr, save_dir=save_dir
    )
    
    # Final Evaluation
    print("\n" + "=" * 60)
    print("FINAL EVALUATION ON TEST SET")
    print("=" * 60)
    
    test_metrics, y_true, y_pred, y_probs = evaluate_model(
        model, dataloaders['test'], DEVICE
    )
    
    print_classification_report(y_true, y_pred)
    
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Visualizations
    plot_confusion_matrix(y_true, y_pred, os.path.join(save_dir, 'confusion_matrix.png'))
    plot_training_curves(history, os.path.join(save_dir, 'training_curves.png'))
    
    # Detailed confusion analysis
    confusion_report = analyze_class_confusion(y_true, y_pred, save_dir)
    
    # Analyze multi-scale contributions
    analyze_multiscale_contributions(model, dataloaders['test'], save_dir)
    
    # Save results
    results = {
        'test_metrics': test_metrics,
        'config': {
            'd_model': d_model,
            'nhead': nhead,
            'num_layers': num_layers,
            'optical_features': len(OPTICAL_INDICES),
            'sar_features': len(SAR_INDICES),
            'seed': seed
        }
    }
    with open(os.path.join(save_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"  Final Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  Final Test F1 (Macro): {test_metrics['f1_macro']:.4f}")
    
    return model, test_metrics


def analyze_multiscale_contributions(
    model: MSTT,
    dataloader: DataLoader,
    save_dir: str
):
    """Analyze the contribution of optical vs SAR streams."""
    import matplotlib.pyplot as plt
    
    model.eval()
    
    all_optical_pooled = []
    all_sar_pooled = []
    all_labels = []
    
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(DEVICE)
            _, features = model(x, return_features=True)
            all_optical_pooled.append(features['optical_pooled'].cpu().numpy())
            all_sar_pooled.append(features['sar_pooled'].cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    
    all_optical_pooled = np.concatenate(all_optical_pooled, axis=0)
    all_sar_pooled = np.concatenate(all_sar_pooled, axis=0)
    all_labels = np.array(all_labels)
    
    # Analyze feature magnitudes per class
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for idx, cls in enumerate(CROP_CLASSES):
        mask = all_labels == idx
        optical_cls = all_optical_pooled[mask]
        sar_cls = all_sar_pooled[mask]
        
        optical_contrib = np.abs(optical_cls).mean()
        sar_contrib = np.abs(sar_cls).mean()
        
        axes[idx].bar(['Optical', 'SAR'], 
                     [optical_contrib, sar_contrib],
                     color=['forestgreen', 'royalblue'])
        axes[idx].set_title(f'{cls} - Stream Contribution')
        axes[idx].set_ylabel('Mean Feature Magnitude')
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'stream_contribution_analysis.png'), dpi=150)
    plt.close()
    print(f"Saved stream contribution analysis to {save_dir}/stream_contribution_analysis.png")


def analyze_class_confusion(y_true: np.ndarray, y_pred: np.ndarray, save_dir: str) -> Dict:
    """
    Analyze class confusion in detail and report specific mixing patterns.
    
    Returns a dictionary with confusion analysis including which classes are mixing.
    """
    from sklearn.metrics import confusion_matrix
    import matplotlib.pyplot as plt
    
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalize by true class (row-wise) to get percentages
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    print("\n" + "=" * 60)
    print("CLASS CONFUSION ANALYSIS")
    print("=" * 60)
    
    confusion_report = {
        'confusion_matrix': cm.tolist(),
        'normalized_matrix': cm_normalized.tolist(),
        'class_mixing': []
    }
    
    # Analyze each class
    for i, cls in enumerate(CROP_CLASSES):
        correct_pct = cm_normalized[i, i] * 100
        print(f"\n{cls} (True):")
        print(f"  Correct: {correct_pct:.1f}%")
        
        for j, other_cls in enumerate(CROP_CLASSES):
            if i != j:
                mix_pct = cm_normalized[i, j] * 100
                if mix_pct > 5:  # Report if >5% mixing
                    print(f"  → Confused as {other_cls}: {mix_pct:.1f}%")
                    confusion_report['class_mixing'].append({
                        'true_class': cls,
                        'predicted_as': other_cls,
                        'percentage': round(mix_pct, 1)
                    })
    
    # Identify the biggest confusion
    if confusion_report['class_mixing']:
        worst = max(confusion_report['class_mixing'], key=lambda x: x['percentage'])
        print(f"\n⚠ BIGGEST CONFUSION: {worst['true_class']} → {worst['predicted_as']} ({worst['percentage']}%)")
    
    # Plot enhanced confusion matrix
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Raw counts
    im1 = axes[0].imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    axes[0].figure.colorbar(im1, ax=axes[0])
    axes[0].set(xticks=np.arange(len(CROP_CLASSES)),
                yticks=np.arange(len(CROP_CLASSES)),
                xticklabels=CROP_CLASSES, yticklabels=CROP_CLASSES,
                title='Confusion Matrix (Counts)',
                ylabel='True label', xlabel='Predicted label')
    
    for i in range(len(CROP_CLASSES)):
        for j in range(len(CROP_CLASSES)):
            axes[0].text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > cm.max()/2 else "black")
    
    # Normalized percentages
    im2 = axes[1].imshow(cm_normalized * 100, interpolation='nearest', cmap=plt.cm.Blues, vmin=0, vmax=100)
    axes[1].figure.colorbar(im2, ax=axes[1])
    axes[1].set(xticks=np.arange(len(CROP_CLASSES)),
                yticks=np.arange(len(CROP_CLASSES)),
                xticklabels=CROP_CLASSES, yticklabels=CROP_CLASSES,
                title='Confusion Matrix (% of True Class)',
                ylabel='True label', xlabel='Predicted label')
    
    for i in range(len(CROP_CLASSES)):
        for j in range(len(CROP_CLASSES)):
            axes[1].text(j, i, f"{cm_normalized[i, j]*100:.1f}%",
                        ha="center", va="center",
                        color="white" if cm_normalized[i, j] > 0.5 else "black")
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_analysis.png'), dpi=150)
    plt.close()
    print(f"\nSaved confusion analysis to {save_dir}/confusion_analysis.png")
    
    # Save JSON report
    with open(os.path.join(save_dir, 'confusion_report.json'), 'w') as f:
        json.dump(confusion_report, f, indent=2)
    
    return confusion_report


# ============================================================================
# ENSEMBLE MODE
# ============================================================================

def train_ensemble(
    data_path: str,
    n_models: int = 3,
    seeds: List[int] = [42, 123, 456],
    d_model: int = 128,
    nhead: int = 8,
    num_layers: int = 4,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 5e-4,
    save_dir: str = 'results_mstt_ensemble'
):
    """
    Train an ensemble of MSTT models with different seeds.
    
    Returns:
        models: List of trained models
        ensemble_metrics: Metrics from ensemble prediction
    """
    print("\n" + "=" * 70)
    print(f"TRAINING ENSEMBLE OF {n_models} MSTT MODELS")
    print("=" * 70)
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Ensure we have enough seeds
    if len(seeds) < n_models:
        seeds = list(range(42, 42 + n_models))
    
    models = []
    all_histories = []
    
    for i, seed in enumerate(seeds[:n_models]):
        print(f"\n{'='*60}")
        print(f"TRAINING MODEL {i+1}/{n_models} (Seed: {seed})")
        print("=" * 60)
        
        set_seed(seed)
        
        # Load data
        dataloaders = get_dataloaders(
            data_path,
            batch_size=batch_size,
            force_resplit=False,
            verify_split=(i == 0)  # Only verify on first model
        )
        
        # Create model
        model = MSTT(
            optical_dim=13,
            sar_dim=4,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            num_classes=NUM_CLASSES,
            dropout=0.2
        )
        
        # Train
        model_save_dir = os.path.join(save_dir, f'model_{i+1}_seed{seed}')
        os.makedirs(model_save_dir, exist_ok=True)
        
        history = train_mstt(
            model, dataloaders['train'], dataloaders['val'],
            epochs=epochs, lr=lr, save_dir=model_save_dir
        )
        
        models.append(model)
        all_histories.append(history)
    
    # Ensemble prediction on test set
    print("\n" + "=" * 60)
    print("ENSEMBLE PREDICTION (Soft Voting)")
    print("=" * 60)
    
    # Get test loader (use last seed's dataloaders)
    test_loader = dataloaders['test']
    
    ensemble_probs, y_true = ensemble_predict(models, test_loader, DEVICE)
    y_pred = np.argmax(ensemble_probs, axis=1)
    
    # Compute metrics
    from sklearn.metrics import accuracy_score, f1_score
    ensemble_acc = accuracy_score(y_true, y_pred)
    ensemble_f1 = f1_score(y_true, y_pred, average='macro')
    
    print(f"\n✓ Ensemble Results:")
    print(f"  Accuracy: {ensemble_acc:.4f}")
    print(f"  F1 (Macro): {ensemble_f1:.4f}")
    
    # Confusion analysis
    confusion_report = analyze_class_confusion(y_true, y_pred, save_dir)
    
    # Print classification report
    print_classification_report(y_true, y_pred)
    
    # Save ensemble results
    ensemble_results = {
        'n_models': n_models,
        'seeds': seeds[:n_models],
        'ensemble_accuracy': ensemble_acc,
        'ensemble_f1_macro': ensemble_f1,
        'confusion_report': confusion_report
    }
    
    with open(os.path.join(save_dir, 'ensemble_results.json'), 'w') as f:
        json.dump(ensemble_results, f, indent=2)
    
    return models, ensemble_results


def ensemble_predict(
    models: List[MSTT],
    dataloader: DataLoader,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Make predictions using an ensemble of models with soft voting.
    
    Returns:
        ensemble_probs: [N, num_classes] - Averaged probabilities
        y_true: [N] - True labels
    """
    all_probs = []
    all_labels = []
    
    for model in models:
        model.eval()
        model_probs = []
        
        with torch.no_grad():
            for x, y in dataloader:
                x = x.to(device)
                logits = model(x)
                probs = F.softmax(logits, dim=-1)
                model_probs.append(probs.cpu().numpy())
                
                if len(all_labels) == 0 or len(all_labels) < len(dataloader.dataset):
                    all_labels.extend(y.numpy())
        
        all_probs.append(np.concatenate(model_probs, axis=0))
    
    # Average probabilities across models (soft voting)
    ensemble_probs = np.mean(all_probs, axis=0)
    y_true = np.array(all_labels[:len(ensemble_probs)])
    
    return ensemble_probs, y_true

# ============================================================================
# PHASE 5: XAI & FEATURE IMPORTANCE (The "Mentor Proof")
# ============================================================================

def run_xai(
    data_path: str = 'data/30k_data_fixed.csv',
    model_path: str = 'results_mstt/mstt_best.pt',
    d_model: int = 128,
    nhead: int = 8,
    num_layers: int = 4
):
    """
    Generate XAI Report: Feature Importance + Saliency Maps.
    
    1. Permutation Importance: Ranks all 17 features by impact on F1 Score.
    2. Saliency Map: Visualizes 'Time x Feature' heatmap for specific samples.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import f1_score
    
    print("\n" + "=" * 70)
    print("XAI MODULE: EXPLAINABLE AI & FEATURE VALIDATION")
    print("=" * 70)
    
    feature_names = [
        'B2', 'B3', 'B4', 'B5', 'B8', 'B11',        # Raw Optical
        'NDVI', 'NDRE', 'EVI2', 'SAVI', 'LSWI', 'RVI', 'DpRVI', # Indices
        'VH', 'VV', 'VH_VV', 'VV_VH'                # SAR
    ]
    
    # Load Data & Model
    dataloaders = get_dataloaders(data_path, batch_size=128, force_resplit=False)
    model = MSTT(optical_dim=13, sar_dim=4, d_model=d_model, nhead=nhead, num_layers=num_layers).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    
    # ---------------------------------------------------------
    # PART 1: GLOBAL FEATURE IMPORTANCE (Permutation)
    # ---------------------------------------------------------
    print("\n1. Calculating Permutation Feature Importance...")
    
    # Get baseline performance
    all_preds = []
    all_labels = []
    X_test = []
    y_test = []
    
    with torch.no_grad():
        for x, y in dataloaders['test']:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            probs = F.softmax(logits, dim=-1)
            all_preds.append(probs.argmax(dim=1).cpu().numpy())
            all_labels.append(y.cpu().numpy())
            X_test.append(x)
            y_test.append(y)
            
    base_f1 = f1_score(np.concatenate(all_labels), np.concatenate(all_preds), average='macro')
    print(f"   Baseline F1 Score: {base_f1:.4f}")
    
    X_full = torch.cat(X_test, dim=0)
    y_full = torch.cat(y_test, dim=0)
    
    importances = {}
    
    for i, feat_name in enumerate(feature_names):
        # Scramble this feature column across the entire batch
        X_permuted = X_full.clone()
        idx = torch.randperm(X_full.size(0))
        X_permuted[:, :, i] = X_full[idx, :, i] # Shuffle only feature 'i'
        
        # Predict again
        batch_preds = []
        with torch.no_grad():
            # Process in chunks to avoid OOM
            for start in range(0, len(X_full), 128):
                end = start + 128
                logits = model(X_permuted[start:end])
                batch_preds.append(logits.argmax(dim=1).cpu())
                
        new_f1 = f1_score(y_full.cpu(), torch.cat(batch_preds), average='macro')
        drop = base_f1 - new_f1
        importances[feat_name] = drop
        print(f"   - Shuffled {feat_name}: F1 dropped by {drop:.4f}")

    # Plot Importance
    plt.figure(figsize=(12, 6))
    sorted_feats = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    names, values = zip(*sorted_feats)
    
    colors = ['forestgreen' if n in feature_names[:13] else 'royalblue' for n in names]
    plt.bar(names, values, color=colors)
    plt.title(f"Global Feature Importance (Model: MSTT)\nGreen=Optical, Blue=SAR")
    plt.ylabel("Drop in F1 Score (Importance)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('results_mstt/feature_importance.png', dpi=300)
    print("   ✓ Saved Importance Plot to results_mstt/feature_importance.png")

    # ---------------------------------------------------------
    # PART 2: LOCAL XAI (Saliency Map for a Wheat Sample)
    # ---------------------------------------------------------
    print("\n2. Generating Saliency Maps (Why is it Wheat?)...")
    
    # Find a confident Wheat sample
    target_class = 2 # Wheat
    model.eval()
    
    # Enable gradients for Input
    x_sample = X_full[y_full == target_class][0:1].clone().detach().requires_grad_(True)
    
    # Forward pass
    logits = model(x_sample)
    score = logits[0, target_class]
    
    # Backward pass to get gradients
    score.backward()
    
    # Saliency = Magnitude of gradients
    gradients = x_sample.grad.data.abs().squeeze().cpu().numpy() # [Time, Features]
    
    # Normalize for visualization
    gradients = (gradients - gradients.min()) / (gradients.max() - gradients.min() + 1e-8)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(gradients.T, xticklabels=range(1, 16), yticklabels=feature_names, cmap='viridis')
    plt.title("Saliency Map: What did the model look at?\n(Brighter = More Important for Decision)")
    plt.xlabel("Time Step (Weeks)")
    plt.ylabel("Features")
    plt.tight_layout()
    plt.savefig('results_mstt/saliency_map_wheat.png', dpi=300)
    print("   ✓ Saved Saliency Map to results_mstt/saliency_map_wheat.png")



# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='MSTT: Multi-Scale Temporal Transformer')
    parser.add_argument('--mode', choices=['train', 'test', 'ensemble','xai'], default='train',
                        help='train: single model, test: smoke test, ensemble: train 3 models')
    parser.add_argument('--data', type=str, default='data/30k_data_fixed.csv')
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--nhead', type=int, default=8)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_dir', type=str, default='results_mstt')
    parser.add_argument('--n_models', type=int, default=3, help='Number of models for ensemble')
    
    args = parser.parse_args()
    
    if args.mode == 'test':
        # Smoke test
        print("Running smoke test...")
        set_seed(42)
        
        # Test model with dummy data
        dummy_input = torch.randn(4, NUM_TIMESTEPS, NUM_FEATURES).to(DEVICE)
        model = MSTT(optical_dim=13, sar_dim=4, d_model=64).to(DEVICE)
        
        output = model(dummy_input)
        print(f"Input shape: {dummy_input.shape}")
        print(f"Output shape: {output.shape}")
        print(f"Model parameters: {count_parameters(model):,}")
        
        # Test with features
        output, features = model(dummy_input, return_features=True)
        print(f"Optical embedded: {features['optical_embedded'].shape}")
        print(f"SAR embedded: {features['sar_embedded'].shape}")
        print(f"Combined: {features['combined'].shape}")
        
        # Test temporal masking
        masked = temporal_mask(dummy_input, max_masks=3)
        print(f"Temporal masked shape: {masked.shape}")
        
        print("✓ Smoke test passed!")
    
    elif args.mode == 'train':
        run_mstt(
            data_path=args.data,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            save_dir=args.save_dir
        )
    
    elif args.mode == 'ensemble':
        train_ensemble(
            data_path=args.data,
            n_models=args.n_models,
            seeds=[42, 123, 456],
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            save_dir=args.save_dir + '_ensemble'
        )
    elif args.mode == 'xai':
        run_xai(
            data_path=args.data,
            model_path='results_mstt/mstt_best.pt',
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers
        )


if __name__ == '__main__':
    main()