# 🛰️ Satellite Crop Classification

Multi-temporal satellite image analysis for crop type classification using deep learning transformers.

## 📋 Overview

This project classifies three crop types (**Gram**, **Wheat**, **Mustard**) using multi-temporal **Sentinel-2 (Optical)** and **Sentinel-1 (SAR)** satellite imagery. The system processes 15-timestep sequences across the growing season.

### Key Results

| Model | Test Accuracy | F1-Score (Macro) |
|-------|---------------|------------------|
| **MSTT** (Primary) | **80.74%** | **80.76%** |
| DS3T | 79.24% | ~79% |

> **Note**: ~80% accuracy represents near-optimal performance for this dataset due to inherent spectral overlap between Wheat and Gram crops (~17% confusion).

---

## 🏗️ Architecture

### MSTT - Multi-Scale Temporal Transformer (Primary Model)

The MSTT architecture combines:
- **Multi-Scale Embedding**: 3 parallel Conv1D (k=1,3,5) capturing instant, weekly, and seasonal patterns
- **SE Blocks**: Squeeze-and-Excitation for dynamic channel attention
- **HyperFusion Bridge**: Early bidirectional cross-modal attention (Optical ↔ SAR)
- **Unified Temporal Transformer**: 4-layer self-attention with positional encoding
- **Pyramid Pooling**: Global + Local + Attention-weighted aggregation

### DS3T - Dual-Stream Spectral-SAR Transformer

Alternative architecture using:
- **Conformer Blocks**: Convolution + Attention for local and global patterns
- **L-TAE**: Lightweight Temporal Attention Encoder with Master Query
- **Late Fusion**: Concatenated stream features

---

## 📁 Project Structure

```
├── MSTT.py                      # Primary model (Multi-Scale Temporal Transformer)
├── Dt3.py                       # Alternative model (DS3T)
├── preprocess_data.py           # Data preprocessing pipeline
├── eda_analysis.py              # Exploratory data analysis
├── utils.py                     # Shared utilities
├── data/                        # Dataset directory (not in repo)
├── results_mstt/                # Training outputs (not in repo)
└── README_*.md                  # Detailed documentation
```

---

## 🚀 Quick Start

### Prerequisites

```bash
pip install torch numpy pandas scikit-learn matplotlib seaborn tqdm
```

### Training

```bash
# Train MSTT (recommended)
python MSTT.py --mode train --epochs 100 --save_dir results_mstt

# Train DS3T (alternative)
python Dt3.py --mode train --epochs 50 --save_dir results_ds3t

# Train ensemble (3 models with different seeds)
python MSTT.py --mode ensemble --n_models 3
```

### Explainability (XAI)

```bash
# Generate feature importance and saliency maps
python MSTT.py --mode xai
```

---

## 📊 Features

### Input Features (17 total)

| Type | Features | Count |
|------|----------|-------|
| **Optical** | B2, B3, B4, B5, B8, B11, NDVI, NDRE, EVI2, SAVI, LSWI, RVI, DpRVI | 13 |
| **SAR** | VH, VV, VH/VV ratio, VV/VH ratio | 4 |

### Data Specifications

- **Timesteps**: 15 (across growing season)
- **Dataset Size**: 86,028 sequences (1,290,420 rows)
- **Classes**: Gram, Wheat, Mustard
- **Split**: Train/Val/Test = 70/15/15

---

## ⚙️ Training Enhancements

| Feature | Description |
|---------|-------------|
| **SWA** | Stochastic Weight Averaging from epoch 70 |
| **Focal Loss** | γ=3.0 for hard example mining |
| **Temporal Masking** | 30% probability (simulates cloudy observations) |
| **Mixup** | α=0.2 data augmentation |
| **Gradient Clipping** | Max norm = 0.5 |
| **Cosine Annealing** | Learning rate schedule with warmup |

---

## 📖 Documentation

- [MSTT Architecture](README_MSTT_Architecture.md) - Detailed MSTT component breakdown
- [MSTT Logic](README_MSTT_Logic.md) - Design decisions and intuition
- [DS3T Architecture](README_DS3T_Architecture.md) - Alternative model details
- [DS3T Logic](README_DS3T_Logic.md) - DS3T design rationale
- [Experiments](README_Experiments.md) - Experimental results and comparisons

---

## 🔬 Class-Specific Performance

| Class | F1-Score | Key Pattern |
|-------|----------|-------------|
| **Mustard** | 87.22% | Early peak + rapid decline |
| **Gram** | 78.84% | Plateau peak in NDVI (steps 6-9) |
| **Wheat** | 76.22% | Sharp single peak (most confused with Gram) |

---

## 📝 Citation

If you use this work, please cite:

```bibtex
@misc{satellite-crop-classification,
  title={Satellite Crop Classification using Multi-Scale Temporal Transformers},
  author={Kesava Datta, Kritika Reddy},
  year={2026},
  howpublished={\url{https://github.com/Kesavadatta2410/Satellite-Crop-Classification}}
}
```

---

## 📄 License

This project is for academic and research purposes.