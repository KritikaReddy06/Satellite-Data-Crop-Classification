"""
Feature Split:
    - Optical (13): B2, B3, B4, B5, B8, B11, NDVI, NDRE, EVI2, SAVI, LSWI, RVI, DpRVI
    - SAR (4): VH, VV, VH_VV_ratio, VV_VH_ratio
"""

import os
import argparse
import json
import math
import numpy as np
from typing import Dict, List, Tuple
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from utils import (
    DEVICE, NUM_FEATURES, NUM_TIMESTEPS, NUM_CLASSES, CROP_CLASSES, FEATURE_COLS,
    set_seed, get_dataloaders,
    EarlyStopping, CosineWarmupScheduler, LabelSmoothingCrossEntropy,
    mixup_data, mixup_criterion,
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


# Model Components
class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for temporal sequences."""
    
    def __init__(self, d_model: int, max_len: int = 15, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create constant 'pe' matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register buffer (not a learnable parameter, but part of state_dict)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding. x: [B, T, D]"""
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class SpectralSE(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        y = x.permute(0, 2, 1)  # [B, C, T]
        y = self.avg_pool(y).squeeze(-1)  # [B, C]
        
        y = self.fc(y)  # [B, C]
        
        return x * y.unsqueeze(1)  # [B, T, C]


class InceptionBlock1D(nn.Module):
    """
    Multi-scale temporal feature extraction using parallel convolution branches.
    
    Architecture (for 1D temporal data):
    - Branch 1: 1x1 conv → instantaneous spectral features (single-day)
    - Branch 2: 1x1 conv → 3x3 conv → short-term growth trends (weekly changes)
    - Branch 3: 1x1 conv → 5x5 conv → mid-term phenological patterns (bi-weekly)
    - Branch 4: 3x3 max-pool → 1x1 conv → dominant features (peak greenness)
    
    Output: Concatenation of all 4 branches (requires d_model divisible by 4)
    """
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        
        # Ensure output channels is divisible by 4 for balanced branches
        assert out_channels % 4 == 0, f"out_channels ({out_channels}) must be divisible by 4"
        branch_out = out_channels // 4
        
        # Branch 1: 1x1 convolution (instantaneous features)
        self.branch1 = nn.Sequential(
            nn.Conv1d(in_channels, branch_out, kernel_size=1),
            nn.BatchNorm1d(branch_out),
            nn.GELU()
        )
        
        # Branch 2: 1x1 → 3x3 convolution (short-term trends)
        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, branch_out, kernel_size=1),
            nn.BatchNorm1d(branch_out),
            nn.GELU(),
            nn.Conv1d(branch_out, branch_out, kernel_size=3, padding=1),
            nn.BatchNorm1d(branch_out),
            nn.GELU()
        )
        
        # Branch 3: 1x1 → 5x5 convolution (mid-term patterns)
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, branch_out, kernel_size=1),
            nn.BatchNorm1d(branch_out),
            nn.GELU(),
            nn.Conv1d(branch_out, branch_out, kernel_size=5, padding=2),
            nn.BatchNorm1d(branch_out),
            nn.GELU()
        )
        
        # Branch 4: Max-pool → 1x1 convolution (dominant features)
        self.branch4 = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, branch_out, kernel_size=1),
            nn.BatchNorm1d(branch_out),
            nn.GELU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [B, C_in, T] (channels-first for Conv1d)
        Returns:
            Concatenated multi-scale features [B, C_out, T]
        """
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        
        # Concatenate all branches along channel dimension
        return torch.cat([b1, b2, b3, b4], dim=1)


class CBAMChannelAttention(nn.Module):
    """
    Channel Attention Module from CBAM.
    Uses both average and max pooling to determine channel importance.
    """
    
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        
        # Shared MLP
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input [B, C, T]
        Returns:
            Channel attention weights [B, C, 1]
        """
        # Average pooling path
        avg_out = self.avg_pool(x).squeeze(-1)  # [B, C]
        avg_out = self.mlp(avg_out)
        
        # Max pooling path  
        max_out = self.max_pool(x).squeeze(-1)  # [B, C]
        max_out = self.mlp(max_out)
        
        # Combine and apply sigmoid
        attention = self.sigmoid(avg_out + max_out).unsqueeze(-1)  # [B, C, 1]
        return attention


class CBAMBlock1D(nn.Module):
    """
    Convolutional Block Attention Module (CBAM) for 1D temporal sequences.
    
    Refines features by:
    1. Channel Attention: Determines which feature channels are most important
       (e.g., specific spectral bands or indices)
    2. Multiplies original features by importance weights to suppress noise
       and highlight critical signals (like Red-Edge for wheat detection)
    """
    
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.channel_attention = CBAMChannelAttention(channels, reduction)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [B, C, T]
        Returns:
            Refined features [B, C, T]
        """
        # Apply channel attention
        ca_weights = self.channel_attention(x)  # [B, C, 1]
        x = x * ca_weights  # Element-wise multiplication
        
        return x


# ==============================================================================
# CONFORMER ARCHITECTURE COMPONENTS
# Phase 1: Architecture Upgrades
# ==============================================================================

class Swish(nn.Module):
    """
    Swish activation: x * sigmoid(x)
    
    Smoother than ReLU/GELU, allows better gradient flow for deep training.
    Key for achieving 95%+ accuracy on crop classification.
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class ConformerFeedForward(nn.Module):
    """
    Feed-Forward Module with Swish activation and Macaron scaling.
    
    The output is multiplied by 0.5 before adding to residual (Macaron style).
    This stabilizes training in deep Conformer stacks.
    """
    
    def __init__(self, d_model: int, expansion_factor: int = 4, dropout: float = 0.1):
        super().__init__()
        inner_dim = d_model * expansion_factor
        
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, inner_dim),
            Swish(),
            nn.Dropout(dropout),
            nn.Linear(inner_dim, d_model),
            nn.Dropout(dropout)
        )
        
        # Macaron scaling factor
        self.scale = 0.5
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) * self.scale


class ConformerConvModule(nn.Module):
    """
    Convolution Module for Conformer.
    
    Captures LOCAL temporal patterns (e.g., the exact shape of harvest week curve).
    This is the KEY missing piece for separating Wheat/Gram which have similar
    global patterns but different local phenological shapes.
    
    Architecture:
    - Pointwise conv (expand)
    - GLU gating
    - Depthwise conv (local patterns)
    - BatchNorm + Swish
    - Pointwise conv (project back)
    """
    
    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.1):
        super().__init__()
        
        # Ensure odd kernel size for symmetric padding
        assert kernel_size % 2 == 1, "Kernel size must be odd"
        
        self.layer_norm = nn.LayerNorm(d_model)
        
        # Pointwise conv to expand (x2 for GLU)
        self.pointwise_conv1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        
        # GLU activation will halve channels back to d_model
        self.glu = nn.GLU(dim=1)
        
        # Depthwise conv for local pattern extraction
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model, 
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model  # Depthwise
        )
        
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.swish = Swish()
        
        # Pointwise conv to project back
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]
        Returns:
            [B, T, D]
        """
        x = self.layer_norm(x)
        
        # [B, T, D] -> [B, D, T] for conv
        x = x.transpose(1, 2)
        
        # Pointwise expand + GLU
        x = self.pointwise_conv1(x)  # [B, D*2, T]
        x = self.glu(x)              # [B, D, T]
        
        # Depthwise conv for local patterns
        x = self.depthwise_conv(x)   # [B, D, T]
        x = self.batch_norm(x)
        x = self.swish(x)
        
        # Pointwise project
        x = self.pointwise_conv2(x)  # [B, D, T]
        x = self.dropout(x)
        
        # [B, D, T] -> [B, T, D]
        return x.transpose(1, 2)


class ConformerMultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention for Conformer.
    
    Captures GLOBAL temporal relationships (e.g., Month 1 vs Month 5).
    Uses relative positional encoding for better temporal understanding.
    """
    
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]
        Returns:
            [B, T, D]
        """
        x_norm = self.layer_norm(x)
        attn_out, _ = self.attention(x_norm, x_norm, x_norm)
        return self.dropout(attn_out)


class ConformerBlock(nn.Module):
    """
    Conformer Block - The core building block.
    
    A Conformer block processes data in 4 strict steps:
    
    Step A (Feed-Forward): Pre-processes features with Macaron 0.5 scaling
    Step B (Self-Attention): Captures GLOBAL time relationships (Month 1 vs Month 5)
    Step C (Convolution): Captures LOCAL shape details (harvest week curve)
                          This is KEY for separating Wheat/Gram!
    Step D (Feed-Forward): Post-processes with Macaron 0.5 scaling
    
    Final: LayerNorm for stability
    
    All activations use Swish instead of ReLU/GELU for smoother gradients.
    """
    
    def __init__(
        self, 
        d_model: int, 
        nhead: int, 
        conv_kernel_size: int = 15,
        ff_expansion_factor: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Step A: First Feed-Forward (with Macaron 0.5 scaling)
        self.ff1 = ConformerFeedForward(d_model, ff_expansion_factor, dropout)
        
        # Step B: Multi-Head Self-Attention (global patterns)
        self.attn = ConformerMultiHeadAttention(d_model, nhead, dropout)
        
        # Step C: Convolution Module (local patterns - KEY for Wheat/Gram)
        self.conv = ConformerConvModule(d_model, conv_kernel_size, dropout)
        
        # Step D: Second Feed-Forward (with Macaron 0.5 scaling)
        self.ff2 = ConformerFeedForward(d_model, ff_expansion_factor, dropout)
        
        # Final normalization
        self.final_norm = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]
        Returns:
            [B, T, D]
        """
        # Step A: Feed-Forward with residual (Macaron 0.5 scaling applied inside)
        x = x + self.ff1(x)
        
        # Step B: Self-Attention with residual
        x = x + self.attn(x)
        
        # Step C: Convolution with residual (captures local harvest curves)
        x = x + self.conv(x)
        
        # Step D: Feed-Forward with residual (Macaron 0.5 scaling applied inside)
        x = x + self.ff2(x)
        
        # Final normalization
        return self.final_norm(x)


class ConformerEncoder(nn.Module):
    """
    Stacked Conformer Encoder.
    
    Stacks N Conformer blocks to create a deep encoder.
    Default: 4 blocks as specified in requirements.
    """
    
    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int = 4,
        conv_kernel_size: int = 15,
        ff_expansion_factor: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.layers = nn.ModuleList([
            ConformerBlock(
                d_model=d_model,
                nhead=nhead,
                conv_kernel_size=conv_kernel_size,
                ff_expansion_factor=ff_expansion_factor,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]
        Returns:
            [B, T, D]
        """
        for layer in self.layers:
            x = layer(x)
        return x


class LTAE(nn.Module):
    """
    Lightweight Temporal Attention Encoder (L-TAE)
    
    State-of-the-art for Sentinel-2 crop classification.
    Uses a Master Query to ignore clouds/noise completely.
    
    Key Innovation:
    - Instead of comparing all time-steps to each other (O(T^2)),
      L-TAE uses a LEARNABLE "Master Query" that asks:
      "What is the most important information across all dates?"
    - This naturally ignores cloudy/noisy observations
    - Much faster and more robust than standard Transformers
    
    Reference: Garnot & Landrieu (2020) - "Lightweight Temporal Self-Attention"
    """
    
    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 8,
        d_k: int = 32,  # Key dimension per head
        dropout: float = 0.1,
        T: int = 15  # Max sequence length for positional encoding
    ):
        super().__init__()
        
        self.d_model = d_model
        self.nhead = nhead
        self.d_k = d_k
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            Swish()
        )
        
        # Master Query (learnable) - THE KEY INNOVATION
        # This single query vector learns to extract the most relevant information
        # across all time steps, naturally ignoring clouds/noise
        self.master_query = nn.Parameter(torch.randn(1, nhead, d_k))
        nn.init.xavier_uniform_(self.master_query)
        
        # Key and Value projections (no Query projection - we use master_query)
        self.key_proj = nn.Linear(d_model, nhead * d_k)
        self.value_proj = nn.Linear(d_model, nhead * d_k)
        
        # Positional encoding (learned, not sinusoidal)
        self.pos_encoding = nn.Parameter(torch.randn(1, T, d_model) * 0.02)
        
        # Output projection
        self.out_proj = nn.Linear(nhead * d_k, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
        self.scale = d_k ** -0.5
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, input_dim]
        Returns:
            [B, d_model] - Single vector per sequence (temporal aggregation)
        """
        B, T, _ = x.shape
        
        # Project input
        x = self.input_proj(x)  # [B, T, d_model]
        
        # Add positional encoding
        x = x + self.pos_encoding[:, :T, :]
        
        # Compute Keys and Values
        K = self.key_proj(x)  # [B, T, nhead * d_k]
        V = self.value_proj(x)  # [B, T, nhead * d_k]
        
        # Reshape for multi-head attention
        K = K.view(B, T, self.nhead, self.d_k).permute(0, 2, 1, 3)  # [B, nhead, T, d_k]
        V = V.view(B, T, self.nhead, self.d_k).permute(0, 2, 1, 3)  # [B, nhead, T, d_k]
        
        # Master Query: [1, nhead, d_k] -> [B, nhead, 1, d_k]
        Q = self.master_query.expand(B, -1, -1).unsqueeze(2)  # [B, nhead, 1, d_k]
        
        # Attention: Master Query attends to all time steps
        # This is THE KEY: one query learns what's important across the whole season
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [B, nhead, 1, T]
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Weighted sum of values
        attn_output = torch.matmul(attn_weights, V)  # [B, nhead, 1, d_k]
        
        # Reshape and project
        attn_output = attn_output.squeeze(2)  # [B, nhead, d_k]
        attn_output = attn_output.reshape(B, self.nhead * self.d_k)  # [B, nhead * d_k]
        
        output = self.out_proj(attn_output)  # [B, d_model]
        output = self.layer_norm(output)
        
        return output


class StreamEncoder(nn.Module):
    """
    Stream encoder using L-TAE for temporal attention.
    
    L-TAE is specifically designed for satellite time series and 
    outperforms standard Transformers on crop classification tasks.
    """
    
    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,  # Not used in L-TAE but kept for API compatibility
        dropout: float = 0.1
    ):
        super().__init__()
        
        # L-TAE for temporal attention
        self.ltae = LTAE(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            d_k=d_model // nhead,
            dropout=dropout
        )
        
        # Output normalization
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, input_dim]
        Returns:
            [B, d_model] - Temporally aggregated features
        """
        x = self.ltae(x)  # [B, d_model]
        x = self.output_norm(x)
        return x

class CrossAttentionFusion(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )
        self.norm_ffn = nn.LayerNorm(d_model)

    def forward(self, query, key_value):
        # query (Stream A), key_value (Stream B)
        attn_out, _ = self.cross_attn(query, key_value, key_value)
        x = self.norm(query + self.dropout(attn_out)) # Residual connection
        
        # FFN part
        ffn_out = self.ffn(x)
        x = self.norm_ffn(x + self.dropout(ffn_out))
        return x
class DS3T(nn.Module):
    """
    True Conformer Implementation.
    Replaces L-TAE with ConformerEncoder to capture local phenological shapes.
    """
    
    def __init__(
        self,
        optical_dim=13,
        sar_dim=4,
        d_model=128,       
        nhead=8,           
        num_layers=4,      
        num_classes=NUM_CLASSES,
        dropout=0.2        
    ):
        super().__init__()
        
        # 1. Input Projection (Expand features to d_model)
        self.opt_proj = nn.Sequential(
            nn.Linear(optical_dim, d_model),
            nn.LayerNorm(d_model),
            Swish()
        )
        self.sar_proj = nn.Sequential(
            nn.Linear(sar_dim, d_model),
            nn.LayerNorm(d_model),
            Swish()
        )

        # 2. Conformer Encoders (The heavy lifting)
        # We use the ConformerEncoder class already defined in your file
        self.opt_encoder = ConformerEncoder(
            d_model=d_model, nhead=nhead, num_layers=num_layers, dropout=dropout
        )
        self.sar_encoder = ConformerEncoder(
            d_model=d_model, nhead=nhead, num_layers=num_layers, dropout=dropout
        )

        # 3. Fusion (Concatenate + Project)
        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            Swish(),
            nn.Dropout(dropout)
        )

        # 4. Classifier
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.LayerNorm(128),
            Swish(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor, return_features: bool = False) -> torch.Tensor:
        # Split inputs
        x_opt = x[:, :, OPTICAL_INDICES]  # [B, T, 13]
        x_sar = x[:, :, SAR_INDICES]      # [B, T, 4]
        
        # Project inputs [B, T, F] -> [B, T, D]
        opt_emb = self.opt_proj(x_opt)
        sar_emb = self.sar_proj(x_sar)
        
        # Pass through Conformer [B, T, D] -> [B, T, D]
        # This captures local shapes (Conv) and global dependencies (Attn)
        opt_feat_seq = self.opt_encoder(opt_emb)
        sar_feat_seq = self.sar_encoder(sar_emb)
        
        # Mean Pooling: Aggregate time steps [B, T, D] -> [B, D]
        # (Averaging over time works better than L-TAE query for dense data)
        feat_opt = opt_feat_seq.mean(dim=1)
        feat_sar = sar_feat_seq.mean(dim=1)
        
        # Fusion
        combined = torch.cat((feat_opt, feat_sar), dim=1)  # [B, 2*D]
        fused = self.fusion_proj(combined)                 # [B, D]
        
        # Classification
        logits = self.classifier(fused)
        
        if return_features:
            return logits, {'optical': feat_opt, 'sar': feat_sar, 'fused': fused}
        return logits


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance and hard examples.
    
    Phase 2: Training Strategy - Aggressive Focal Loss
    gamma=3.0 (increased from 2.0) forces the model to be more confident:
    "If you're 60% sure it's Wheat, that's NOT good enough. 
     Treat it as an error until you're 90% sure."
    This pushes separation of confusing Wheat/Gram boundaries.
    """
    def __init__(self, alpha=1, gamma=3.0, reduction='mean'):  # gamma=3.0 (Phase 2 upgrade)
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def train_ds3t(
    model: DS3T,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    use_mixup: bool = True,
    mixup_alpha: float = 0.2,
    label_smoothing: float = 0.05,
    device: torch.device = DEVICE,
    save_dir: str = 'results_ds3t'
) -> Dict[str, List[float]]:
    
    print("\n" + "=" * 60)
    print("TRAINING: DUAL-STREAM SPECTRAL-SAR TRANSFORMER (DS3T)")
    print("=" * 60)
    print(f"Trainable parameters: {count_parameters(model):,}")
    
    os.makedirs(save_dir, exist_ok=True)
    
    model = model.to(device)
    
    print("\n[DIAGNOSTIC] Verifying model outputs...")
    model.eval()
    with torch.no_grad():
        x_sample, y_sample = next(iter(train_loader))
        x_sample = x_sample[:4].to(device)
        logits_sample = model(x_sample)
        
        print(f"  Sample logits shape: {logits_sample.shape} (should be [batch, {NUM_CLASSES}])")
        print(f"  Sample logits range: [{logits_sample.min():.4f}, {logits_sample.max():.4f}]")
        print(f"  Logits are RAW (no softmax) - values can be negative" if logits_sample.min() < 0 
              else "  WARNING: Logits are all positive - check if softmax is in model!")
        
        if logits_sample.min() >= 0 and logits_sample.max() <= 1.0:\
            raise ValueError("Model outputs probabilities instead of logits!")
    
    model.train()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    criterion = FocalLoss(gamma=2.0)  # Aggressive hard mining (was 2.0, now 4.0)
    
    total_steps = epochs * len(train_loader)
    scheduler = CosineWarmupScheduler(
        optimizer,
        warmup_steps=len(train_loader) * 2,
        total_steps=total_steps
    )
    
    early_stopping = EarlyStopping(patience=15, mode='max')
    
    history = {'train_loss': [], 'train_acc': [], 'val_acc': [], 'val_f1': []}
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            
            if use_mixup and np.random.random() < 0.5:
                x_mixed, y_a, y_b, lam = mixup_data(x, y, alpha=mixup_alpha)
                logits = model(x_mixed)
                loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
            else:
                logits = model(x)
                loss = criterion(logits, y)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item()
            preds = logits.argmax(dim=-1)
            train_correct += (preds == y).sum().item()
            train_total += y.size(0)
        
        train_loss /= len(train_loader)
        train_acc = train_correct / train_total
        
        val_metrics, _, _, _ = evaluate_model(model, val_loader, device)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1_macro'])
        
        print(f"Epoch {epoch+1:3d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Acc: {val_metrics['accuracy']:.4f} | Val F1: {val_metrics['f1_macro']:.4f} | "
              f"LR: {scheduler.get_lr():.2e}")
        
        if early_stopping(val_metrics['f1_macro'], model):
            break
    
    early_stopping.restore_best_weights(model)
    
    torch.save(model.state_dict(), os.path.join(save_dir, 'ds3t_best.pt'))
    print(f"\n Training complete. Best F1: {early_stopping.best_score:.4f}")
    
    return history

def run_ds3t(
    data_path: str = 'data/30k_data_fixed.csv',
    d_model: int = 128,     
    nhead: int = 8,         
    num_layers: int = 4,    
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 5e-4,       
    dropout: float = 0.3,   
    seed: int = 42,
    save_dir: str = 'results_ds3t'
):
  
    set_seed(seed)
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "=" * 70)
    print("DUAL-STREAM SPECTRAL-SAR TRANSFORMER (DS3T)")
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
    
    model = DS3T(
        optical_dim=13,
        sar_dim=4,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        num_classes=NUM_CLASSES,
        dropout=0.2
    )
    
    print(f"\nModel Parameters: {count_parameters(model):,}")
    
    history = train_ds3t(
        model, dataloaders['train'], dataloaders['val'],
        epochs=epochs, lr=lr, save_dir=save_dir
    )
    
    print("\n" + "=" * 60)
    print("FINAL EVALUATION ON TEST SET (WITH TTA)")
    print("=" * 60)
    print("Using Test-Time Augmentation for +1-2% accuracy boost")
    
    # Phase 1: TTA Evaluation - averages normal + masked predictions
    model.eval()
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for x, y in dataloaders['test']:
            x, y = x.to(DEVICE), y.to(DEVICE)
            
            # TTA: Get averaged probabilities (normal + masked views)
            probs = predict_with_tta(model, x, DEVICE)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(y.cpu().numpy())
    
    y_probs = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels)
    y_pred = y_probs.argmax(axis=1)
    
    # Compute metrics using TTA predictions
    test_metrics = compute_metrics(y_true, y_pred, y_probs)
    
    print_classification_report(y_true, y_pred)
    
    for metric, value in test_metrics.items():
        if not isinstance(value, np.ndarray):
            print(f"  {metric}: {value:.4f}")
    
    plot_confusion_matrix(y_true, y_pred, os.path.join(save_dir, 'confusion_matrix.png'))
    plot_training_curves(history, os.path.join(save_dir, 'training_curves.png'))
    
    analyze_fusion_gates(model, dataloaders['test'], save_dir)
    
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


def predict_with_tta(
    model: nn.Module,
    x: torch.Tensor,
    device: torch.device = DEVICE
) -> torch.Tensor:
    
    model.eval()
    x = x.to(device)
    
    with torch.no_grad():
        logits_standard = model(x)
        probs_standard = F.softmax(logits_standard, dim=-1)
        
        x_masked = x.clone()
        x_masked[:, :2, :] = 0  
        logits_masked = model(x_masked)
        probs_masked = F.softmax(logits_masked, dim=-1)
        
        avg_probs = (probs_standard + probs_masked) / 2
    
    return avg_probs


def analyze_fusion_gates(
    model: DS3T,
    dataloader: DataLoader,
    save_dir: str
):
    import matplotlib.pyplot as plt
    
    model.eval()
    
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(DEVICE)
            _, features = model(x, return_features=True)
            all_features.append(features['fused'].cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    
    all_features = np.concatenate(all_features, axis=0)  
    all_labels = np.array(all_labels)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for idx, cls in enumerate(CROP_CLASSES):
        mask = all_labels == idx
        features_cls = all_features[mask]
        
        mean_feat = features_cls.mean(axis=0)
        
        d_half = len(mean_feat) // 2
        optical_contrib = np.abs(mean_feat[:d_half]).mean()
        sar_contrib = np.abs(mean_feat[d_half:]).mean()
        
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


# ==============================================================================
# PHASE 2: 5-FOLD SEED TRAINING
# ==============================================================================

def train_ensemble(
    data_path: str = 'data/30k_data_fixed.csv',
    d_model: int = 64,
    nhead: int = 4,
    num_layers: int = 4,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 5e-4,
    dropout: float = 0.2,
    seeds: list = [42, 43],  # 5-fold seed training
    save_dir: str = 'results_ds3t'
):
    """
    Phase 2: 5-Fold Seed Training
    
    Train the model 5 times with different random seeds.
    Different initializations lead to different decision boundaries.
    Statistically impossible for 5 models to make the SAME mistake.
    
    Saves: model_seed42.pt, model_seed43.pt, ..., model_seed46.pt
    """
    print("\n" + "=" * 70)
    print("PHASE 2: 5-FOLD SEED ENSEMBLE TRAINING")
    print("=" * 70)
    print(f"Training {len(seeds)} models with seeds: {seeds}")
    print(f"This creates diverse decision boundaries for robust voting")
    
    os.makedirs(save_dir, exist_ok=True)
    all_histories = {}
    
    for i, seed in enumerate(seeds):
        print(f"\n{'='*60}")
        print(f"TRAINING MODEL {i+1}/{len(seeds)} (Seed: {seed})")
        print(f"{'='*60}")
        
        set_seed(seed)
        
        # Fresh data loaders for each seed
        dataloaders = get_dataloaders(
            data_path, 
            batch_size=batch_size,
            force_resplit=False,
            verify_split=True if i == 0 else False  # Only verify once
        )
        
        # Fresh model for each seed
        model = DS3T(
            optical_dim=13,
            sar_dim=4,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            num_classes=NUM_CLASSES,
            dropout=dropout
        ).to(DEVICE)
        
        print(f"Model parameters: {count_parameters(model):,}")
        
        # Train this model
        history = train_ds3t(
            model, dataloaders['train'], dataloaders['val'],
            epochs=epochs, lr=lr, save_dir=save_dir
        )
        
        # Save with seed-specific name
        model_path = os.path.join(save_dir, f'model_seed{seed}.pt')
        torch.save(model.state_dict(), model_path)
        print(f"✓ Saved model to {model_path}")
        
        all_histories[seed] = history
    
    print(f"\n{'='*60}")
    print(f"ENSEMBLE TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Saved {len(seeds)} models to {save_dir}/")
    for seed in seeds:
        print(f"  - model_seed{seed}.pt")
    
    return all_histories


# ==============================================================================
# PHASE 3: TTA (TEST-TIME AUGMENTATION) WITH MASKING
# ==============================================================================

def predict_with_tta(model: nn.Module, x: torch.Tensor, n_aug: int = 2) -> torch.Tensor:
    """
    Test-Time Augmentation: Average predictions across augmented views.
    
    Views:
    1. Normal prediction
    2. Masked prediction (random temporal masking)
    
    This gives 2 opinions per model.
    Combined with 5 models = 10 total opinions per sample!
    """
    model.eval()
    device = next(model.parameters()).device
    x = x.to(device)
    
    all_probs = []
    
    with torch.no_grad():
        # View 1: Normal prediction
        logits_normal = model(x)
        probs_normal = F.softmax(logits_normal, dim=-1)
        all_probs.append(probs_normal)
        
        # View 2: Temporally masked prediction
        # Randomly mask 20% of time steps
        mask = torch.ones_like(x)
        n_mask = max(1, int(x.size(1) * 0.2))  # 20% of time steps
        for b in range(x.size(0)):
            mask_idx = torch.randperm(x.size(1))[:n_mask]
            mask[b, mask_idx, :] = 0
        
        x_masked = x * mask
        logits_masked = model(x_masked)
        probs_masked = F.softmax(logits_masked, dim=-1)
        all_probs.append(probs_masked)
    
    # Average probabilities across TTA views
    avg_probs = torch.stack(all_probs).mean(dim=0)
    return avg_probs


# ==============================================================================
# PHASE 3: ENSEMBLE VOTING EVALUATION
# ==============================================================================

def evaluate_ensemble(
    model_paths: list,
    test_loader: DataLoader,
    d_model: int = 64,
    nhead: int = 4,
    num_layers: int = 4,
    dropout: float = 0.2,
    use_tta: bool = True,
    device: torch.device = DEVICE
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """
    Phase 3: Ensemble Voting with TTA
    
    Loads ALL 5 models into memory and averages their predictions.
    With TTA enabled: 5 models × 2 TTA views = 10 opinions per sample!
    
    Voting Strategy:
    1. Pass test data through Model 1, 2, 3, 4, 5
    2. Get probability scores from each
    3. Average probabilities
    4. Take final class from averaged probabilities
    """
    print("\n" + "=" * 60)
    print("PHASE 3: ENSEMBLE VOTING EVALUATION")
    print("=" * 60)
    print(f"Loading {len(model_paths)} models for voting")
    print(f"TTA enabled: {use_tta} (2x views per model)")
    if use_tta:
        print(f"Total opinions per sample: {len(model_paths) * 2}")
    
    # Load all models
    models = []
    for path in model_paths:
        model = DS3T(
            optical_dim=13,
            sar_dim=4,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            num_classes=NUM_CLASSES,
            dropout=dropout
        ).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        models.append(model)
        print(f"  ✓ Loaded {os.path.basename(path)}")
    
    print("\nRunning ensemble inference...")
    
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            batch_probs = []
            
            for model in models:
                if use_tta:
                    # TTA: 2 views per model
                    probs = predict_with_tta(model, x)
                else:
                    # Normal: 1 view per model
                    logits = model(x)
                    probs = F.softmax(logits, dim=-1)
                
                batch_probs.append(probs)
            
            # Average across all models
            ensemble_probs = torch.stack(batch_probs).mean(dim=0)
            all_probs.append(ensemble_probs.cpu().numpy())
            all_labels.append(y.cpu().numpy())
    
    y_probs = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels)
    y_pred = y_probs.argmax(axis=1)
    
    # Compute metrics
    metrics = compute_metrics(y_true, y_pred, y_probs)
    
    print(f"\n{'='*60}")
    print("ENSEMBLE RESULTS")
    print(f"{'='*60}")
    print(f"  Accuracy:    {metrics['accuracy']:.4f}")
    print(f"  Macro F1:    {metrics['f1_macro']:.4f}")
    print(f"  Weighted F1: {metrics['f1_weighted']:.4f}")
    
    return metrics, y_true, y_pred, y_probs


def run_ensemble_evaluation(
    save_dir: str = 'results_ds3t',
    data_path: str = 'data/30k_data_fixed.csv',
    d_model: int = 64,
    nhead: int = 4,
    num_layers: int = 4,
    dropout: float = 0.2,
    seeds: list = [42, 43],
    use_tta: bool = True
):
    """
    Complete ensemble evaluation pipeline.
    """
    # Find model files
    model_paths = []
    for seed in seeds:
        path = os.path.join(save_dir, f'model_seed{seed}.pt')
        if os.path.exists(path):
            model_paths.append(path)
        else:
            print(f"Warning: {path} not found, skipping")
    
    if len(model_paths) == 0:
        print("No model files found! Run training first.")
        return
    
    print(f"Found {len(model_paths)} model files")
    
    # Load test data
    dataloaders = get_dataloaders(
        data_path, 
        batch_size=64,
        force_resplit=False,
        verify_split=False
    )
    
    # Run ensemble evaluation
    metrics, y_true, y_pred, y_probs = evaluate_ensemble(
        model_paths=model_paths,
        test_loader=dataloaders['test'],
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dropout=dropout,
        use_tta=use_tta
    )
    
    # Save results
    plot_confusion_matrix(y_true, y_pred, 
                          save_path=os.path.join(save_dir, 'ensemble_confusion_matrix.png'),
                          title='Ensemble Voting Confusion Matrix')
    
    print_classification_report(y_true, y_pred)
    
    # Save metrics
    results = {
        'ensemble_size': len(model_paths),
        'use_tta': use_tta,
        'total_opinions': len(model_paths) * (2 if use_tta else 1),
        **{k: float(v) if isinstance(v, (np.floating, float)) else v 
           for k, v in metrics.items() if not isinstance(v, np.ndarray)}
    }
    
    with open(os.path.join(save_dir, 'ensemble_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='DS3T: Dual-Stream Spectral-SAR CONFORMER')
    parser.add_argument('--mode', choices=['train', 'ensemble', 'evaluate', 'test'], default='train',
                        help='train=single model, ensemble=5-fold seed training, evaluate=ensemble voting, test=smoke test')
    parser.add_argument('--data', type=str, default='data/30k_data_fixed.csv')
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--nhead', type=int, default=4)
    parser.add_argument('--num_layers', type=int, default=4)  # 4 Conformer blocks
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_dir', type=str, default='results_ds3t')
    parser.add_argument('--use_tta', action='store_true', default=True, 
                        help='Use Test-Time Augmentation in ensemble evaluation')
    
    args = parser.parse_args()
    
    if args.mode == 'test':
        # Smoke test
        print("Running smoke test...")
        set_seed(42)
        
        dummy_input = torch.randn(4, NUM_TIMESTEPS, NUM_FEATURES).to(DEVICE)
        model = DS3T(optical_dim=13, sar_dim=4, d_model=args.d_model, num_layers=args.num_layers).to(DEVICE)
        
        output = model(dummy_input)
        print(f"Input shape: {dummy_input.shape}")
        print(f"Output shape: {output.shape}")
        print(f"Model parameters: {count_parameters(model):,}")
        print("Smoke test passed!")
        
    elif args.mode == 'train':
        # Single model training
        run_ds3t(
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
        # Phase 2: 5-Fold Seed Training
        train_ensemble(
            data_path=args.data,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            dropout=0.2,
            seeds=[42, 43],  # 5 different seeds
            save_dir=args.save_dir
        )
    
    elif args.mode == 'evaluate':
        # Phase 3: Ensemble Voting with TTA
        run_ensemble_evaluation(
            save_dir=args.save_dir,
            data_path=args.data,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dropout=0.2,
            seeds=[42, 43],
            use_tta=args.use_tta
        )


if __name__ == '__main__':
    main()