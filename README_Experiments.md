# Experiments: Previous MSTT Architecture (MSTT_old_backup.py)

## Overview

This document describes the **Experimental MSTT architecture** that was used during development. This version achieved ~79% accuracy but had architectural limitations that were addressed in the current MSTT implementation.


---

## Architecture Diagram

```
                           ┌─────────────────────────────────────────────┐
                           │           INPUT [B, 15, 17]                  │
                           │      (15 timesteps × 17 features)            │
                           └────────────────┬────────────────────────────┘
                                            │
                             ┌──────────────┴──────────────┐
                             ▼                              ▼
                  ┌──────────────────┐           ┌──────────────────┐
                  │  OPTICAL [B,15,13]│           │   SAR [B,15,4]   │
                  └────────┬─────────┘           └────────┬─────────┘
                           │                              │
                           ▼                              ▼
         ┌─────────────────────────────────┐ ┌─────────────────────────────────┐
         │    MultiScaleEmbedding          │ │    MultiScaleEmbedding          │
         │    k=1, k=3, k=5                │ │    k=1, k=3, k=5                │
         └───────────────┬─────────────────┘ └───────────────┬─────────────────┘
                         │                                   │
                         └──────────────┬────────────────────┘
                                        │
                                        ▼
                           ┌────────────────────────┐
                           │   HyperFusionBridge    │
                           │   Cross-Attention      │
                           └────────────┬───────────┘
                                        │
                         ┌──────────────┴──────────────┐
                         ▼                              ▼
         ┌─────────────────────────────────┐ ┌─────────────────────────────────┐
         │    TemporalTransformer          │ │    TemporalTransformer          │
         │    (SEPARATE - 4 layers)        │ │    (SEPARATE - 4 layers)        │
         └───────────────┬─────────────────┘ └───────────────┬─────────────────┘
                         │                                   │
                         ▼                                   ▼
         ┌─────────────────────────────────┐ ┌─────────────────────────────────┐
         │    PyramidPooling               │ │    PyramidPooling               │
         └───────────────┬─────────────────┘ └───────────────┬─────────────────┘
                         │                                   │
                         └──────────────┬────────────────────┘
                                        │ Concatenate
                                        ▼
                           ┌────────────────────────┐
                           │   ClassificationHead   │
                           │   [D×4] → 3 classes    │
                           └────────────────────────┘
```
---

## Key Differences from Current MSTT

| Aspect | Experiments | Current MSTT |
|--------|-------------|--------------|
| **Transformers** | 2 SEPARATE (Optical + SAR) | 1 UNIFIED |
| **SE Blocks** | ✗ None | ✅ Channel attention |
| **Layers** | 4 per stream | 6 unified |
| **Fusion Timing** | Middle | Early + projection |
| **SWA** | ✗ None | ✅ Enabled |
| **Temporal Masking** | ✗ None | ✅ 30% |
| **Focal Loss γ** | 2.0 | 3.0 |

---

## Components

### MultiScaleEmbedding

**Same as current MSTT** - captures patterns at 3 scales:

```python
conv_scale1 = Conv1d(input_dim, scale_dim, kernel_size=1)   # Instant
conv_scale2 = Conv1d(input_dim, scale_dim, kernel_size=3)   # Local
conv_scale3 = Conv1d(input_dim, scale_dim, kernel_size=5)   # Seasonal
```

### CrossModalAttention

Enables modality interaction:

```python
def forward(self, query, key_value):
    # Cross-attention: query attends to key_value
    attn_output, _ = self.cross_attn(query, key_value, key_value)
    x = self.norm1(query + self.dropout(attn_output))
    
    # FFN with residual
    ffn_output = self.ffn(x)
    x = self.norm2(x + self.dropout(ffn_output))
    return x
```

### HyperFusionBridge

Bidirectional cross-modal fusion:

```python
def forward(self, optical, sar):
    optical_enriched = self.optical_to_sar(optical, sar)
    sar_enriched = self.sar_to_optical(sar, optical)
    return optical_enriched, sar_enriched
```


### TemporalTransformerEncoder

Self-attention over time with sinusoidal positional encoding:

```python
def forward(self, x):
    x = self.pos_encoder(x)     # Add positional encoding
    x = self.transformer(x)     # Pre-norm transformer
    x = self.output_norm(x)
    return x
```

---

### PyramidPooling

Multi-resolution temporal aggregation:

```python
def forward(self, x):
    global_feat = self.global_pool(x)      # Avg pool
    local_feat = self.local_pool(x)         # Max pool
    attn_feat = attention_weighted_pool(x)  # Learned weights
    return fusion(cat([global_feat, local_feat, attn_feat]))
```

---

### ClassificationHead

Standard 2-layer MLP:

```python
mlp = Sequential(
    Linear(input_dim, hidden_dim),
    LayerNorm(hidden_dim),
    GELU(),
    Dropout(dropout),
    Linear(hidden_dim, hidden_dim // 2),
    LayerNorm(hidden_dim // 2),
    GELU(),
    Dropout(dropout),
    Linear(hidden_dim // 2, num_classes)
)
```

---

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| d_model | 128 |
| nhead | 8 |
| num_layers | 4 |
| dropout | 0.2 |
| epochs | 50 |
| lr | 5e-4 |
| batch_size | 64 |
| mixup_alpha | 0.2 |
| Focal Loss γ | 2.0 |

---

## Limitations Identified

### 1. Separate Transformers (Late Learning)

```
Problem: Optical and SAR learn independent patterns
         No joint temporal-modal learning

Impact: Misses cross-modal correlations
        "High NDVI + High VH at same timestep" not learned well
```

### 2. No Channel Attention

```
Problem: All channels weighted equally
         No dynamic importance adjustment

Impact: Cloudy bands not suppressed
        Important features not emphasized
```

### 3. Weak Focal Loss (γ=2.0)

```
Problem: Easy samples still contribute to loss
         Hard Wheat/Gram samples not prioritized enough

Impact: Model remains uncertain on boundary cases
```

### 4. No SWA

```
Problem: Training finds sharp minima
         Poor generalization to test set

Impact: Overfitting to training patterns
```

### 5. No Temporal Augmentation

```
Problem: Model expects all 15 timesteps
         Sensitive to missing observations

Impact: Poor robustness to cloud cover
```

---

## Results

| Metric | Experiments | Current MSTT |
|--------|-------------|--------------|
| Accuracy | ~79% | 80.44% |
| F1 Macro | ~79% | 80.42% |
| F1 Gram | ~77% | 78.64% |
| F1 Mustard | ~85% | 86.62% |
| F1 Wheat | ~75% | 76.00% |

---

## Usage (Historical Reference)

```python
from MSTT_old_backup import MSTT

model = MSTT(
    optical_dim=13,
    sar_dim=4,
    d_model=128,
    nhead=8,
    num_layers=4,
    dropout=0.2
)

# This file is kept for reference only
# Use MSTT.py for production
```

---

## Recommended: Use Current MSTT

```bash
python MSTT.py --mode train --epochs 30 --save_dir results_mstt
```
