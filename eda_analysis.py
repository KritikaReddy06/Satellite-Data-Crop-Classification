"""
EDA Analysis for Crop Detection Dataset
Comprehensive Exploratory Data Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configuration
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
OUTPUT_DIR = Path("eda_results")
OUTPUT_DIR.mkdir(exist_ok=True)

FEATURE_COLS = [
    'B2', 'B3', 'B4', 'B5', 'B8', 'B11',  # Spectral bands
    'NDVI', 'NDRE', 'EVI2', 'SAVI', 'LSWI', 'RVI', 'DpRVI',  # Vegetation indices
    'VH', 'VV', 'VH_VV_ratio', 'VV_VH_ratio'  # SAR features
]

def load_data(filepath='data/30k_data_fixed.csv'):
    """Load the fixed dataset with stratified splits."""
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    return df


def print_basic_stats(df):
    """Print basic dataset statistics."""
    print("\n" + "="*70)
    print("📊 BASIC DATASET STATISTICS")
    print("="*70)
    
    print(f"\n📁 Dataset Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"📈 Total Sequences: {df['seq_no'].nunique():,}")
    print(f"⏱️  Timesteps per sequence: {df.groupby('seq_no').size().unique()[0]}")
    print(f"📅 Date Range: {df['date'].min()} to {df['date'].max()}")
    
    print("\n🌾 CROP CLASSES:")
    seq_df = df.groupby('seq_no').agg({'cropname': 'first', 'split': 'first'})
    for crop in sorted(df['cropname'].unique()):
        count = (seq_df['cropname'] == crop).sum()
        print(f"   • {crop:10s}: {count:,} sequences ({count/len(seq_df)*100:.1f}%)")


def analyze_split_distribution(df):
    """Analyze and visualize train/val/test split distribution."""
    print("\n" + "="*70)
    print("📊 SPLIT DISTRIBUTION ANALYSIS")
    print("="*70)
    
    seq_df = df.groupby('seq_no').agg({
        'cropname': 'first',
        'split': 'first'
    }).reset_index()
    
    # Create cross-tabulation
    cross_tab = pd.crosstab(seq_df['split'], seq_df['cropname'], margins=True)
    pct_tab = pd.crosstab(seq_df['split'], seq_df['cropname'], normalize='index') * 100
    
    print("\n📊 Sequence Count by Split and Class:")
    print(cross_tab)
    
    print("\n📊 Percentage Distribution per Split:")
    print(pct_tab.round(1).to_string())
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Count plot
    splits = ['train', 'val', 'test']
    crops = sorted(df['cropname'].unique())
    x = np.arange(len(splits))
    width = 0.25
    
    for i, crop in enumerate(crops):
        counts = [len(seq_df[(seq_df['split'] == s) & (seq_df['cropname'] == crop)]) for s in splits]
        axes[0].bar(x + i*width, counts, width, label=crop)
    
    axes[0].set_xlabel('Split')
    axes[0].set_ylabel('Number of Sequences')
    axes[0].set_title('Class Distribution by Split (Counts)')
    axes[0].set_xticks(x + width)
    axes[0].set_xticklabels([s.upper() for s in splits])
    axes[0].legend(title='Crop')
    axes[0].grid(True, alpha=0.3)
    
    # Percentage stacked bar
    bottom = np.zeros(3)
    for crop in crops:
        pcts = [(seq_df[(seq_df['split'] == s) & (seq_df['cropname'] == crop)].shape[0] / 
                 seq_df[seq_df['split'] == s].shape[0] * 100) for s in splits]
        axes[1].bar(splits, pcts, bottom=bottom, label=crop)
        bottom += pcts
    
    axes[1].set_xlabel('Split')
    axes[1].set_ylabel('Percentage')
    axes[1].set_title('Class Distribution by Split (Normalized %)')
    axes[1].legend(title='Crop')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'split_distribution.png', dpi=150)
    print(f"\n✓ Saved: {OUTPUT_DIR / 'split_distribution.png'}")
    plt.close()
    
    return seq_df


def analyze_feature_statistics(df):
    """Analyze feature distributions and statistics."""
    print("\n" + "="*70)
    print("📊 FEATURE STATISTICS")
    print("="*70)
    
    stats = df[FEATURE_COLS].describe()
    print("\n📈 Feature Summary:")
    print(stats.round(4).to_string())
    
    # Check for missing values
    missing = df[FEATURE_COLS].isnull().sum()
    if missing.sum() > 0:
        print("\n⚠️ Missing Values:")
        print(missing[missing > 0])
    else:
        print("\n✓ No missing values in feature columns")
    
    # Check for outliers (values outside 3 std)
    print("\n📊 Outlier Analysis (values > 3 std from mean):")
    for col in FEATURE_COLS:
        mean, std = df[col].mean(), df[col].std()
        outliers = ((df[col] < mean - 3*std) | (df[col] > mean + 3*std)).sum()
        pct = outliers / len(df) * 100
        if pct > 1:
            print(f"   • {col:15s}: {outliers:,} outliers ({pct:.2f}%)")


def plot_feature_distributions(df):
    """Plot feature distributions by crop type."""
    print("\n" + "="*70)
    print("📊 FEATURE DISTRIBUTIONS BY CROP")
    print("="*70)
    
    # Spectral bands
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    spectral = ['B2', 'B3', 'B4', 'B5', 'B8', 'B11']
    
    for idx, col in enumerate(spectral):
        ax = axes[idx // 3, idx % 3]
        for crop in sorted(df['cropname'].unique()):
            data = df[df['cropname'] == crop][col]
            ax.hist(data, bins=50, alpha=0.5, label=crop, density=True)
        ax.set_title(f'{col} Distribution')
        ax.set_xlabel(col)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Spectral Band Distributions by Crop', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'spectral_distributions.png', dpi=150)
    print(f"✓ Saved: {OUTPUT_DIR / 'spectral_distributions.png'}")
    plt.close()
    
    # Vegetation indices
    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    veg_indices = ['NDVI', 'NDRE', 'EVI2', 'SAVI', 'LSWI', 'RVI', 'DpRVI']
    
    for idx, col in enumerate(veg_indices):
        ax = axes[idx // 4, idx % 4]
        for crop in sorted(df['cropname'].unique()):
            data = df[df['cropname'] == crop][col]
            ax.hist(data, bins=50, alpha=0.5, label=crop, density=True)
        ax.set_title(f'{col} Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide empty subplot
    axes[1, 3].axis('off')
    
    plt.suptitle('Vegetation Index Distributions by Crop', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'vegetation_distributions.png', dpi=150)
    print(f"✓ Saved: {OUTPUT_DIR / 'vegetation_distributions.png'}")
    plt.close()
    
    # SAR features
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    sar_features = ['VH', 'VV', 'VH_VV_ratio', 'VV_VH_ratio']
    
    for idx, col in enumerate(sar_features):
        ax = axes[idx // 2, idx % 2]
        for crop in sorted(df['cropname'].unique()):
            data = df[df['cropname'] == crop][col]
            ax.hist(data, bins=50, alpha=0.5, label=crop, density=True)
        ax.set_title(f'{col} Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('SAR Feature Distributions by Crop', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'sar_distributions.png', dpi=150)
    print(f"✓ Saved: {OUTPUT_DIR / 'sar_distributions.png'}")
    plt.close()


def plot_temporal_patterns(df):
    """Analyze temporal patterns of features across growth stages."""
    print("\n" + "="*70)
    print("📊 TEMPORAL PATTERNS ANALYSIS")
    print("="*70)
    
    # Aggregate by timestep and crop
    temporal_data = df.groupby(['time_step', 'cropname'])[FEATURE_COLS].mean().reset_index()
    
    # Key indices over time
    key_features = ['NDVI', 'NDRE', 'EVI2', 'VH', 'VV']
    fig, axes = plt.subplots(len(key_features), 1, figsize=(14, 4*len(key_features)))
    
    for idx, feat in enumerate(key_features):
        ax = axes[idx]
        for crop in sorted(df['cropname'].unique()):
            crop_data = temporal_data[temporal_data['cropname'] == crop]
            ax.plot(crop_data['time_step'], crop_data[feat], marker='o', label=crop, linewidth=2)
        ax.set_xlabel('Time Step')
        ax.set_ylabel(feat)
        ax.set_title(f'{feat} Temporal Pattern by Crop')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'temporal_patterns.png', dpi=150)
    print(f"✓ Saved: {OUTPUT_DIR / 'temporal_patterns.png'}")
    plt.close()
    
    # Print key observations
    print("\n📈 Temporal Statistics (mean across timesteps):")
    for crop in sorted(df['cropname'].unique()):
        crop_temp = temporal_data[temporal_data['cropname'] == crop]
        ndvi_range = crop_temp['NDVI'].max() - crop_temp['NDVI'].min()
        peak_ndvi_step = crop_temp.loc[crop_temp['NDVI'].idxmax(), 'time_step']
        print(f"   {crop:10s}: NDVI range={ndvi_range:.3f}, Peak at step {int(peak_ndvi_step)}")


def plot_correlation_matrix(df):
    """Plot feature correlation matrix."""
    print("\n" + "="*70)
    print("📊 FEATURE CORRELATION ANALYSIS")
    print("="*70)
    
    corr = df[FEATURE_COLS].corr()
    
    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap='RdBu_r', center=0, 
                annot=True, fmt='.2f', square=True, linewidths=0.5,
                cbar_kws={'shrink': 0.8})
    ax.set_title('Feature Correlation Matrix', fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'correlation_matrix.png', dpi=150)
    print(f"✓ Saved: {OUTPUT_DIR / 'correlation_matrix.png'}")
    plt.close()
    
    # Report high correlations
    print("\n🔗 Highly Correlated Feature Pairs (|r| > 0.9):")
    high_corr = []
    for i in range(len(FEATURE_COLS)):
        for j in range(i+1, len(FEATURE_COLS)):
            if abs(corr.iloc[i, j]) > 0.9:
                high_corr.append((FEATURE_COLS[i], FEATURE_COLS[j], corr.iloc[i, j]))
    
    if high_corr:
        for f1, f2, r in sorted(high_corr, key=lambda x: abs(x[2]), reverse=True):
            print(f"   • {f1} ↔ {f2}: r = {r:.3f}")
    else:
        print("   No pairs with |r| > 0.9")


def plot_class_separability(df):
    """Analyze class separability using box plots."""
    print("\n" + "="*70)
    print("📊 CLASS SEPARABILITY ANALYSIS")
    print("="*70)
    
    key_features = ['NDVI', 'NDRE', 'EVI2', 'VH', 'VV', 'VH_VV_ratio']
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    for idx, feat in enumerate(key_features):
        ax = axes[idx // 3, idx % 3]
        df.boxplot(column=feat, by='cropname', ax=ax)
        ax.set_title(f'{feat} by Crop')
        ax.set_xlabel('Crop')
        ax.set_ylabel(feat)
    
    plt.suptitle('Feature Distributions by Crop Class', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'class_separability.png', dpi=150)
    print(f"✓ Saved: {OUTPUT_DIR / 'class_separability.png'}")
    plt.close()
    
    # Calculate class separation metrics
    print("\n📊 Class Separation (Mean ± Std by Crop):")
    for feat in ['NDVI', 'VH', 'VH_VV_ratio']:
        print(f"\n   {feat}:")
        for crop in sorted(df['cropname'].unique()):
            data = df[df['cropname'] == crop][feat]
            print(f"      {crop:10s}: {data.mean():.4f} ± {data.std():.4f}")


def main():
    """Run complete EDA analysis."""
    print("="*70)
    print("🌾 CROP DETECTION DATASET - EDA ANALYSIS")
    print("="*70)
    
    # Try fixed data first, otherwise use original
    try:
        df = load_data('data/30k_data_fixed.csv')
        print("✓ Using stratified split data (30k_data_fixed.csv)")
    except FileNotFoundError:
        df = load_data('data/30k_data.csv')
        print("⚠ Using original data (may have split issues)")
    
    print_basic_stats(df)
    analyze_split_distribution(df)
    analyze_feature_statistics(df)
    plot_feature_distributions(df)
    plot_temporal_patterns(df)
    plot_correlation_matrix(df)
    plot_class_separability(df)
    
    print("\n" + "="*70)
    print("✅ EDA ANALYSIS COMPLETE!")
    print("="*70)
    print(f"\n📁 All visualizations saved to: {OUTPUT_DIR.absolute()}")
    print("\nGenerated files:")
    for f in OUTPUT_DIR.glob('*.png'):
        print(f"   • {f.name}")


if __name__ == "__main__":
    main()
