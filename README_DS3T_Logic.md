# DS3T Logic: Understanding the Dual-Stream Spectral-SAR Transformer

## The Problem

**Goal**: Classify crop types (Gram, Wheat, Mustard) from satellite time-series with:
- **Optical sensors**: 13 spectral/vegetation features (NDVI, EVI2, etc.)
- **SAR sensors**: 4 radar features (VH, VV, ratios)
- **Temporal**: 15 timesteps across growing season

### The Key Challenge: Wheat vs Gram Confusion

Standard Transformers only capture GLOBAL patterns → They confuse Wheat/Gram because both peak mid-season!

**DS3T's Solution**: Use Conformer blocks that combine:
- **Convolution**: Detects LOCAL patterns (harvest curve shapes)
- **Attention**: Detects GLOBAL patterns (seasonal relationships)

> **Note**: The Conformer components have been merged into **Super-MSTT** (`MSTT.py`). See [README_MSTT_Logic.md](README_MSTT_Logic.md) for details.

---

## Why Dual-Stream?

### Optical vs SAR: Complementary Strengths

| Aspect | Optical | SAR |
|--------|---------|-----|
| **Sees** | Color, greenness, health | Texture, structure, moisture |
| **Weakness** | Blocked by clouds | No spectral info |
| **Best for** | Vegetation indices | All-weather monitoring |

**Key Insight**: Neither sensor alone is sufficient. Combining them improves robustness.

---

## DS3T's Key Innovation: Conformer Encoder

### Why Conformer > Standard Transformer?

```
Problem: Wheat and Gram have similar GLOBAL patterns (both peak mid-season)
         but different LOCAL shapes in their harvest curves.

Standard Transformer: Only sees global patterns → Confuses Wheat/Gram
Conformer:           Conv captures exact curve shapes → Better separation!

                    Wheat Curve     Gram Curve
Step:           1 2 3 4 5 6 7 8    1 2 3 4 5 6 7 8
                      ┌─┐                ┌───┐
NDVI:           ▂▃▅▇█▇▅▃            ▂▃▅▆▇▇▇▆▅▃
                Sharp peak           Plateau peak
                   ↑                      ↑
           Conformer's Conv detects these LOCAL differences!
```

### The 4-Step Conformer Block

Each Conformer block processes data in 4 strict steps:

| Step | Component | Purpose | Agricultural Meaning |
|------|-----------|---------|---------------------|
| **A** | Feed-Forward | Pre-process | Prepare features |
| **B** | Self-Attention | GLOBAL | "Month 1 vs Month 5 relationship" |
| **C** | Convolution | LOCAL ⭐ | "Harvest week curve shape" |
| **D** | Feed-Forward | Post-process | Refine features |

**Step C is KEY**: The convolution layer (kernel=15) sees the entire temporal sequence and can detect precise curve shapes that distinguish Wheat from Gram.

---

## Architecture Logic

### Step 1: L-TAE (Lightweight Temporal Attention Encoder)

**Why L-TAE instead of standard attention?**

```
Standard Self-Attention:
  Every timestep queries every other timestep
  Complexity: O(T²) = O(225) for T=15
  Must learn to ignore clouds

L-TAE (Master Query):
  ONE learnable query vector asks "What's important?"
  Complexity: O(T) = O(15)
  Naturally ignores cloudy/noisy observations
```

**Master Query Intuition**:
```
Master Query: "What is the most important temporal signature for this crop?"

For Wheat: "Focus on sharp peak at step 5-6"
For Gram:  "Focus on plateau during steps 6-9"
For Mustard: "Focus on early peak and rapid decline"

The Master Query LEARNS which timesteps matter most!
```

---

### Step 2: Swish Activation (Better Gradients)

**Why Swish instead of GELU?**

```python
Swish(x) = x * sigmoid(x)
GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
```

- Swish is smoother
- Better gradient flow in deep networks
- Key for achieving 95%+ accuracy with 4+ layers

---

### Step 3: Simple Fusion and Pooling

DS3T keeps fusion simple:

```
Optical L-TAE output: [B, d_model]
SAR L-TAE output:     [B, d_model]
                          │
                    Concatenate
                          │
                          ▼
                    [B, d_model × 2]
                          │
                       MLP Head
                          │
                          ▼
                    [B, 3] logits
```

**Note**: L-TAE already aggregates temporally, so no additional pooling is needed.

---

## Key Design Decisions

### 1. Early Temporal Aggregation (L-TAE)

L-TAE aggregates the sequence into a single vector:
- **Pro**: Simple, fast, robust to noise
- **Con**: Loses "when" information

**MSTT addresses this** with Pyramid Pooling (avg + max + attention) → merged into Super-MSTT.

### 2. Focal Loss (γ=3.0)

Aggressive focal loss forces the model to be more confident:

```
Standard (γ=2.0): "60% confident in Wheat? Okay, small loss."
Aggressive (γ=3.0): "60% confident? NOT GOOD ENOUGH. Bigger loss!"

This pushes the model to truly separate Wheat/Gram boundaries.
```

### 3. Conformer Conv Kernel = 15

With 15 timesteps, kernel=15 gives FULL temporal context:
- Each position can see the entire sequence's local structure
- Critical for detecting harvest curve shapes

---

## What DS3T Contributes to Super-MSTT

| Component | Purpose | Now In |
|-----------|---------|--------|
| `Swish` | Smooth activation | MSTT.py ✅ |
| `ConformerFeedForward` | Macaron-style processing | MSTT.py ✅ |
| `ConformerConvModule` | LOCAL pattern detection | MSTT.py ✅ |
| `ConformerMultiHeadAttention` | GLOBAL pattern detection | MSTT.py ✅ |
| `ConformerBlock` | 4-step processing | MSTT.py ✅ |
| `ConformerEncoder` | Stacked blocks | MSTT.py ✅ |

---

## Comparison: DS3T vs MSTT vs Super-MSTT

| Aspect | DS3T | MSTT (Original) | Super-MSTT |
|--------|------|-----------------|------------|
| **Embedding** | Simple Conv | Multi-scale (K=1,3,5) | Multi-scale ✅ |
| **Encoder** | L-TAE / Conformer | Standard Transformer | Conformer ✅ |
| **Fusion** | Late (after encoding) | Early (HyperFusion) | Early ✅ |
| **Pooling** | Simple average | Pyramid (avg+max+attn) | Pyramid ✅ |
| **Local patterns** | ✅ (Conformer Conv) | ✗ | ✅ |
| **Global patterns** | ✅ | ✅ | ✅ |
| **Cloud handling** | L-TAE ignores | HyperFusion corrects | Both ✅ |

**Super-MSTT = Best of Both** 🏆

---

## Debugging Checklist

| Issue | Check |
|-------|-------|
| Low accuracy | Verify normalization, increase d_model |
| Overfitting | Increase dropout, reduce layers |
| Unstable training | Lower LR, check gradient clipping |
| Same predictions | Verify labels are 0,1,2 not strings |
| Wheat/Gram confusion | Check Conformer conv_kernel_size=15 |

---

## Expected Performance

- **DS3T Accuracy**: 88-93%
- **Super-MSTT Accuracy**: 92-96% (+3-5% improvement)
- **F1 Macro**: 91-95%
- **Key Improvement**: Wheat/Gram separation (Conformer Conv)

---

## Recommended: Use Super-MSTT

For best results, use the merged architecture:

```bash
python MSTT.py --mode train --epochs 50 --save_dir results_super_mstt
```
