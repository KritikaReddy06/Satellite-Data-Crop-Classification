# DS3T Architecture: Dual-Stream Spectral-SAR Transformer

## Overview

The **Dual-Stream Spectral-SAR Transformer (DS3T)** is a deep learning architecture for crop classification that processes Optical and SAR satellite data through separate transformer streams before fusing them with cross-attention.

### 🧠 DS3T's Brain: Conformer Encoder

The key innovation in DS3T is the **Conformer Encoder** - a powerful combination of Convolution + Attention that captures both LOCAL patterns (harvest curves) and GLOBAL patterns (seasonal relationships).

> **Note**: The Conformer components from DS3T have been merged into **Super-MSTT** (`MSTT.py`) to create the best of both architectures. See [README_MSTT_Architecture.md](README_MSTT_Architecture.md) for the merged architecture.

---

## Architecture Diagram (Original DS3T)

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
         │    L-TAE (Master Query)         │ │    L-TAE (Master Query)         │
         │    Lightweight Temporal         │ │    Lightweight Temporal         │
         │    Attention Encoder            │ │    Attention Encoder            │
         └───────────────┬─────────────────┘ └───────────────┬─────────────────┘
                         │                                   │
                         │ [B, d_model]                      │ [B, d_model]
                         │                                   │
                         └──────────────┬────────────────────┘
                                        │ Concatenate
                                        ▼
                           ┌────────────────────────┐
                           │   Combined [B, D×2]    │
                           └────────────┬───────────┘
                                        │
                                        ▼
                           ┌────────────────────────┐
                           │   Classification Head  │
                           │   Linear(D×2, 128)     │
                           │   LayerNorm + Swish    │
                           │   Dropout              │
                           │   Linear(128, 3)       │
                           └────────────┬───────────┘
                                        │
                                        ▼
                           ┌────────────────────────┐
                           │  OUTPUT [B, 3]         │
                           │  (Gram, Wheat, Mustard)│
                           └────────────────────────┘
```

---

## Key Components: The "Brain" That Was Merged

### Conformer Encoder (Now in Super-MSTT)

The Conformer architecture was transferred to MSTT.py. Each Conformer Block has 4 steps:

```
┌──────────────────────────────────────────────────────────┐
│                    CONFORMER BLOCK                       │
├──────────────────────────────────────────────────────────┤
│                                                          │
│  Step A: Feed-Forward (Macaron 0.5)                     │
│          LayerNorm → Linear → Swish → Linear            │
│                          │                               │
│                          ▼ + residual                    │
│                                                          │
│  Step B: Self-Attention (GLOBAL patterns)               │
│          "Month 1 vs Month 5 relationship"               │
│                          │                               │
│                          ▼ + residual                    │
│                                                          │
│  Step C: Convolution Module (LOCAL patterns) ⭐ KEY!    │
│          Kernel=15 → detects harvest curve shapes        │
│          "Wheat's sharp peak vs Gram's plateau"          │
│                          │                               │
│                          ▼ + residual                    │
│                                                          │
│  Step D: Feed-Forward (Macaron 0.5)                     │
│                          │                               │
│                          ▼                               │
│  Final LayerNorm                                         │
└──────────────────────────────────────────────────────────┘
```

### Swish Activation

```python
Swish(x) = x * sigmoid(x)
```

- Smoother than ReLU/GELU
- Better gradient flow for deep training
- Transferred to Super-MSTT

---

## Component Details

### L-TAE (Lightweight Temporal Attention Encoder)

DS3T uses L-TAE instead of standard Transformers:

| Feature | Standard Transformer | L-TAE |
|---------|---------------------|-------|
| Query | Each position queries others | Single Master Query |
| Cloud handling | Must learn to ignore | Naturally ignores noise |
| Output | [B, T, D] sequence | [B, D] aggregated |
| Complexity | O(T²) | O(T) |

**Master Query**: A learnable vector that asks "What's important across all time steps?" - naturally filters out cloudy/noisy observations.

---

### Classification Head

```
Input: [B, d_model × 2]
    │
    ▼
Linear(d_model × 2, 128)
    │
LayerNorm(128)
    │
Swish  ← Note: Swish, not GELU
    │
Dropout(0.3)
    │
Linear(128, 3)
    │
    ▼
Output: [B, 3] (raw logits)
```

---

## Feature Split

| Stream | Features | Count |
|--------|----------|-------|
| **Optical** | B2, B3, B4, B5, B8, B11, NDVI, NDRE, EVI2, SAVI, LSWI, RVI, DpRVI | 13 |
| **SAR** | VH, VV, VH/VV ratio, VV/VH ratio | 4 |

---

## Default Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `d_model` | 128 | Hidden dimension |
| `nhead` | 8 | Attention heads |
| `num_layers` | 4 | Encoder layers |
| `dropout` | 0.3 | Dropout rate |
| `lr` | 5e-4 | Learning rate |
| `batch_size` | 64 | Training batch size |

---

## Usage

```python
model = DS3T(
    optical_dim=13,
    sar_dim=4,
    d_model=128,
    nhead=8,
    num_layers=4,
    num_classes=3,
    dropout=0.3
)

# Forward pass
logits = model(x)  # x: [B, 15, 17]

# With features for analysis
logits, features = model(x, return_features=True)
```

---

## Training

```bash
python Dt3.py --mode train --epochs 50 --save_dir results_ds3t
```

---

## What Was Merged into Super-MSTT

| Component | From DS3T | Status |
|-----------|-----------|--------|
| `Swish` | Activation function | ✅ Merged |
| `ConformerFeedForward` | Macaron-style FF | ✅ Merged |
| `ConformerConvModule` | Local pattern detection | ✅ Merged |
| `ConformerMultiHeadAttention` | Global pattern detection | ✅ Merged |
| `ConformerBlock` | 4-step processing block | ✅ Merged |
| `ConformerEncoder` | Stacked Conformer blocks | ✅ Merged |
| `L-TAE` | Lightweight attention | Kept in DS3T only |

---

## Model Size

~2.4M parameters (varies with d_model and num_layers)

---

## Recommended: Use Super-MSTT

For best results, use the merged **Super-MSTT** architecture in `MSTT.py`:

```bash
python MSTT.py --mode train --epochs 50 --save_dir results_super_mstt
```

Super-MSTT combines:
- ✅ DS3T's Conformer (Conv + Attention for local + global patterns)
- ✅ MSTT's Multi-Scale Embedding (patterns at 3 scales)
- ✅ MSTT's HyperFusion Bridge (early cloud correction)
- ✅ MSTT's PyramidPooling (multi-resolution aggregation)
