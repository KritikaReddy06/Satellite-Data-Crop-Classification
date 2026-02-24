# MSTT Architecture: Multi-Scale Temporal Transformer

## Overview

The **Multi-Scale Temporal Transformer (MSTT)** is the current production architecture for crop classification. It processes Optical and SAR satellite data through unified temporal modeling with cross-modal fusion.

### Key Innovation: Unified Processing

Unlike the experimental dual-stream approach, MSTT fuses modalities EARLY and processes them through a single deep transformer, enabling joint temporal-modal learning.

---

## Architecture Diagram

```
                           ┌─────────────────────────────────────────────┐
                           │           INPUT [B, 15, 17]                  │
                           │      (15 timesteps × 17 features)            │
                           └────────────────┬────────────────────────────┘
                                            │
                                            ▼
                           ┌────────────────────────────────────────────┐
                           │         Input BatchNorm                     │
                           │   Normalizes raw satellite values           │
                           └────────────────┬───────────────────────────┘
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
         │    3 parallel Conv1D:           │ │    3 parallel Conv1D:           │
         │    k=1 (instant), k=3 (local),  │ │    k=1, k=3, k=5                │
         │    k=5 (seasonal)               │ │                                 │
         └───────────────┬─────────────────┘ └───────────────┬─────────────────┘
                         │                                   │
                         ▼                                   ▼
         ┌─────────────────────────────────┐ ┌─────────────────────────────────┐
         │         SE Block                │ │         SE Block                │
         │  Squeeze-and-Excitation         │ │  Channel re-weighting           │
         └───────────────┬─────────────────┘ └───────────────┬─────────────────┘
                         │                                   │
                         └──────────────┬────────────────────┘
                                        │
                                        ▼
                           ┌────────────────────────┐
                           │   HyperFusionBridge    │
                           │   Optical ↔ SAR        │
                           │   Cross-Attention      │
                           └────────────┬───────────┘
                                        │
                                        ▼
                           ┌────────────────────────┐
                           │   Concatenate + Project│
                           │   [B, T, D×2] → [B,T,D]│
                           └────────────┬───────────┘
                                        │
                                        ▼
                           ┌────────────────────────┐
                           │  Temporal Transformer  │
                           │  6 Pre-norm layers     │
                           │  with Self-Attention   │
                           └────────────┬───────────┘
                                        │
                                        ▼
                           ┌────────────────────────┐
                           │   PyramidPooling       │
                           │   Global + Local + Attn│
                           └────────────┬───────────┘
                                        │
                                        ▼
                           ┌────────────────────────┐
                           │   ClassificationHead   │
                           │   MLP → 3 classes      │
                           └────────────┬───────────┘
                                        │
                                        ▼
                           ┌────────────────────────┐
                           │  OUTPUT [B, 3]         │
                           │  (Gram, Wheat, Mustard)│
                           └────────────────────────┘
```

---

## Key Components

### Step 1: MultiScaleEmbedding

Captures temporal patterns at multiple scales using parallel 1D convolutions:

| Scale | Kernel | Purpose | Agricultural Meaning |
|-------|--------|---------|---------------------|
| Scale 1 | k=1 | Instantaneous | Current day's spectral value |
| Scale 2 | k=3 | Short-term | 3-step trend (weekly change) |
| Scale 3 | k=5 | Seasonal | 5-step pattern (phenological stage) |

```python
class MultiScaleEmbedding(nn.Module):
    def forward(self, x):  # x: [B, T, input_dim]
        s1 = self.conv_scale1(x)  # k=1: point-wise
        s2 = self.conv_scale2(x)  # k=3: local trend
        s3 = self.conv_scale3(x)  # k=5: seasonal
        return self.output_proj(cat([s1, s2, s3]))
```

---

### Step 2: SEBlock (Squeeze-and-Excitation)

Dynamically re-weights channel importance:

```
Input [B, C, T]
      │
      ▼
AdaptiveAvgPool1d → [B, C, 1]  (Squeeze)
      │
      ▼
FC → ReLU → FC → Sigmoid       (Excitation)
      │
      ▼
Multiply with input            (Scale)
```

**Purpose**: Learns which spectral bands are most important for classification.

---

### Step 3: HyperFusionBridge

Bidirectional cross-modal attention enabling modality interaction:

```
Optical                    SAR
   │                        │
   ▼                        ▼
   └───── Cross-Attention ─────┘
          (Query ↔ Key/Value)
   
   Optical queries SAR: "I see a dip, do you see texture change?"
   SAR queries Optical: "I see roughness, is it green vegetation?"
```

**Components**:
- `optical_to_sar`: CrossModalAttention(optical_query, sar_kv)
- `sar_to_optical`: CrossModalAttention(sar_query, optical_kv)
- `fusion_gate`: Learned sigmoid gate for information flow

---

### Step 4: TemporalTransformerEncoder

The "brain" of the model - self-attention over full temporal sequence:

| Feature | Value |
|---------|-------|
| Layers | 4 |
| Heads | 8 |
| d_model | 128 |
| Norm | Pre-norm (better gradients) |
| Activation | GELU |
| Positional Encoding | Sinusoidal |

**Key Pattern**: "Low Greenness at Step 2 + High Texture at Step 8 = Wheat"

---

### Step 5: PyramidPooling

Multi-resolution temporal aggregation instead of simple mean:

| Pooling Type | Method | Purpose |
|--------------|--------|---------|
| Global | AdaptiveAvgPool1d | Season-wide health |
| Local | AdaptiveMaxPool1d | Peak events (max greenness) |
| Attention | Learned weights | Focus on important timesteps |

```python
combined = torch.cat([global_feat, local_feat, attn_feat], dim=-1)
output = self.fusion(combined)  # [B, D×2]
```

---

### Step 6: ClassificationHead

Standard MLP with Xavier initialization:

```
[B, d_model×2]
      │
Linear(D×2, 256) → LayerNorm → GELU → Dropout
      │
Linear(256, 128) → LayerNorm → GELU → Dropout
      │
Linear(128, 3)
      │
[B, 3] raw logits
```

---

## Feature Split

| Stream | Features | Count |
|--------|----------|-------|
| **Optical** | B2, B3, B4, B5, B8, B11, NDVI, NDRE, EVI2, SAVI, LSWI, RVI, DpRVI | 13 |
| **SAR** | VH, VV, VH/VV ratio, VV/VH ratio | 4 |

---

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `d_model` | 128 | Hidden dimension |
| `nhead` | 8 | Attention heads |
| `num_layers` | 4 | Unified transformer layers |
| `dropout` | 0.2 | Regularization |
| `epochs` | 100 | Training epochs |
| `lr` | 5e-4 (peak) | Cosine annealing with warmup |
| `swa_start` | epoch 70 | SWA starts at 70% |
| `temporal_mask_prob` | 0.3 | Masking probability |
| `Focal Loss γ` | 3.0 | Hard example mining |

---

## Training Enhancements

| Feature | Description |
|---------|-------------|
| **SWA** | Stochastic Weight Averaging from epoch 70 |
| **Temporal Masking** | 30% probability of masking timesteps |
| **Mixup** | Data augmentation (α=0.2) |
| **Gradient Clipping** | Max norm = 0.5 |
| **CUDA Memory** | Automatic cache clearing |

---

## Usage

```python
from MSTT import UnifiedMSTT

model = UnifiedMSTT(
    optical_dim=13,
    sar_dim=4,
    d_model=128,
    nhead=8,
    num_layers=6,
    num_classes=3,
    dropout=0.2
)

# Forward pass
logits = model(x)  # x: [B, 15, 17]
```

---

## Training

```bash
python MSTT.py
```

---

## Model Size

**2,428,213** trainable parameters

---

## Test Performance (Final)

| Metric | Value |
|--------|-------|
| **Accuracy** | **80.74%** |
| **F1 Macro** | **80.76%** |
| Precision | 80.82% |
| Recall | 80.74% |
| F1 Gram | 78.84% |
| F1 Mustard | 87.22% |
| F1 Wheat | 76.22% |

### Training Summary

| Phase | Epochs | Best Val F1 |
|-------|--------|-------------|
| Regular | 1-69 | 80.71% (epoch 65) |
| SWA | 70-100 | 80.84% |

> **Note**: ~80% accuracy is near-optimal for this dataset due to spectral overlap between Wheat and Gram (~17.8% confusion).
