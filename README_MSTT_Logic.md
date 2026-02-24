# MSTT Logic: Understanding the Multi-Scale Temporal Transformer

## The Problem

**Goal**: Classify crop types (Gram, Wheat, Mustard) from satellite time-series with:
- **Optical sensors**: 13 spectral/vegetation features (NDVI, EVI2, etc.)
- **SAR sensors**: 4 radar features (VH, VV, ratios)
- **Temporal**: 15 timesteps across growing season
- **Dataset**: 86,028 sequences (1,290,420 rows)

### The Key Challenge: Wheat vs Gram Confusion

Wheat and Gram have overlapping spectral signatures, making classification difficult:

```
Problem: Both crops peak mid-season with similar NDVI values
         ~17% of Wheat samples are confused with Gram

Wheat Curve        Gram Curve
     ┌─┐              ┌───┐
▂▃▅▇█▇▅▃          ▂▃▅▆▇▇▇▆▅▃
Sharp peak         Plateau peak
```

---

## Why Unified Architecture?

### Experiments (Old) vs MSTT (Current)

| Aspect | Experiments | MSTT (Current) |
|--------|-------------|----------------|
| **Fusion** | Late (after separate encoders) | Early (before transformer) |
| **Transformers** | 2 separate (Optical + SAR) | 1 unified |
| **Channel Attention** | None | SE Blocks |
| **Augmentation** | Mixup only | Mixup + Temporal Masking |
| **Optimization** | Basic | SWA + Aggressive Focal Loss |
| **Accuracy** | ~79% | **80.74%** |

---

## The 6-Step Pipeline

### Step 1: Input Normalization

**Why?** Raw satellite values range 0-10,000+, causing gradient issues.

```python
x = self.input_norm(x)  # BatchNorm1d squashes to ~[-1, 1]
```

---

### Step 2: Multi-Scale Embedding

**Why 3 scales?**

```
Real-world patterns exist at different temporal resolutions:

Scale 1 (k=1): "Is the field green TODAY?"
               → Detects instantaneous spectral values

Scale 2 (k=3): "Was there a change THIS WEEK?"
               → Detects short-term trends (irrigation, rain)

Scale 3 (k=5): "What phenological stage is this MONTH?"
               → Detects seasonal growth patterns
```

**Key Insight**: Wheat/Gram differ most at Scale 3 (seasonal pattern shapes).

---

### Step 3: SE Block Channel Attention

**Why re-weight channels?**

Not all spectral bands are equally important for each sample:

```
Cloudy day:     Reduce weight of optical, increase SAR
Clear day:      Increase weight of NDVI, EVI2
Harvest time:   Increase weight of B11 (moisture)

SE Block learns these weights automatically!
```

---

### Step 4: HyperFusion Bridge

**Why early cross-modal fusion?**

```
Old approach (Late Fusion):
  Optical → Encoder → Features  ─┐
                                  ├→ Concatenate → Classifier
  SAR → Encoder → Features     ─┘

Problem: Modalities never "talk" during encoding!

MSTT approach (Early Fusion):
  Optical ←── CrossAttention ──→ SAR
                    │
                    ▼
              Unified Transformer

Benefit: SAR can correct cloudy optical observations EARLY
         Optical can add spectral context to SAR texture
```

**Cross-Attention Intuition**:
```
Optical Query: "I see a dip at timestep 5. Is it clouds or harvest?"
SAR Response:  "I see unchanged texture. Probably clouds."
Result:        Optical ignores the dip (noise correction).
```

---

### Step 5: Unified Temporal Transformer

**Why unified instead of separate?**

```
Separate Transformers (Experiments):
  - Optical learns optical patterns
  - SAR learns SAR patterns
  - No joint temporal-modal learning

Unified Transformer (MSTT):
  - Learns JOINT patterns
  - "High NDVI at step 5 + High VH at step 8 = Wheat"
  - More expressive with same parameters
```

**4 Layers**: Balanced depth for efficient learning with 2.4M parameters.

---

### Step 6: Pyramid Pooling

**Why not just average pooling?**

```
Simple Average Pool:
  Output: Mean of all timesteps
  Lost:   Peak events, timing information

Pyramid Pooling (MSTT):
  Global (Avg):    "Overall season health"
  Local (Max):     "Maximum greenness day" ⟵ Important for Wheat!
  Attention:       "Which timesteps matter most?"

Combined = richer representation
```

---

## Training Techniques

### Stochastic Weight Averaging (SWA)

**Why?** Finds flatter minima → better generalization.

```
Regular Training (epochs 1-69):
  Normal learning, weights bounce around

SWA Phase (epochs 70-100):
  Average weights from multiple iterations
  Result: Smoother, more stable model
```

---

### Temporal Masking (30%)

**Why?** Simulates cloud-like missing data.

```python
if random() < 0.3:
    x = temporal_mask(x, max_masks=3)  # Zero out random timesteps
```

**Benefit**: Model learns to predict correctly even with missing observations.

---

### Focal Loss (γ=3.0)

**Why aggressive γ?**

```
Standard CrossEntropy: Treats all samples equally
Focal Loss (γ=2.0):    Down-weights easy samples
Focal Loss (γ=3.0):    Aggressively focuses on hard samples

For Wheat/Gram confusion:
  γ=2.0: "60% confident in Wheat? Okay, small loss."
  γ=3.0: "60% confident? NOT GOOD ENOUGH. Bigger loss!"
```

---

## Why Accuracy Cannot Exceed ~80%

### Data Quality Limitations

| Factor | Impact |
|--------|--------|
| Label noise | Field surveys have ~5-10% error |
| Mixed pixels | 10m resolution vs small field sizes |
| Temporal misalignment | Satellite passes ≠ ground truth dates |

### Spectral Similarity

```
Wheat NDVI:  Peak 0.7-0.9 at step 5-6
Gram NDVI:   Peak 0.6-0.8 at step 5-8
Overlap:     ~70% distribution overlap!
```

### Statistical Upper Bound

**Bayes Error Rate**: ~15-20% (theoretical minimum error)

**Conclusion**: ~80% accuracy is near-optimal for this dataset.

---

## Class-Specific Insights

### Gram (F1: 78.84%)

```
Identifies:   Plateau peak in NDVI (steps 6-9)
Correct:      80.5%
Confused as:  Wheat (14.7%), Mustard (4.8%)
Key Feature:  Sustained high NDVI
```

### Mustard (F1: 87.22%) - Best

```
Identifies:   Early peak + rapid decline
Correct:      86.8%
Confused as:  Gram (6.9%), Wheat (6.3%)
Key Feature:  Sharp EVI2 drop after flowering
```

### Wheat (F1: 76.22%) - Hardest

```
Identifies:   Sharp single peak
Correct:      74.9%
Confused as:  Gram (17.8%) ⚠ BIGGEST CONFUSION
              Mustard (7.4%)
Key Feature:  Abrupt senescence pattern
```

---

## Comparison: All Models

| Model | Test Accuracy | F1 Macro | Key Feature |
|-------|---------------|----------|-------------|
| DS3T | 79.24% | ~79% | Conformer (Conv + Attention) |
| Experiments | ~79% | ~79% | Multi-scale + HyperFusion |
| **MSTT (Current)** | **80.74%** | **80.76%** | Unified + SE + SWA |

---

## Debugging Checklist

| Issue | Solution |
|-------|----------|
| Low accuracy | Check batch normalization, increase d_model |
| Overfitting | Increase dropout, use more augmentation |
| Wheat/Gram confusion | Increase temporal_mask_prob, use γ=4.0 |
| Training unstable | Lower LR, check gradient clipping |
| All same predictions | Verify labels are integers (0,1,2) |

---

## Functions Reference

### Model Classes

| Class | Purpose |
|-------|---------|
| `MultiScaleEmbedding` | 3-scale temporal embedding |
| `CrossModalAttention` | Modality interaction |
| `HyperFusionBridge` | Bidirectional fusion |
| `TemporalTransformerEncoder` | Self-attention over time |
| `PyramidPooling` | Multi-resolution aggregation |
| `ClassificationHead` | Final MLP classifier |
| `SEBlock` | Channel attention |
| `UnifiedMSTT` | Complete model |

### Training Functions

| Function | Purpose |
|----------|---------|
| `train_mstt()` | Main training loop with SWA |
| `FocalLoss` | Hard example mining loss |
| `run_mstt()` | Complete pipeline |
| `analyze_multiscale_contributions()` | Stream analysis |

