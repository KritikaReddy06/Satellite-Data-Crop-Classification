"""
Data Preprocessing and Summary Script for Satellite Imagery Crop Classification Dataset
========================================================================================
This script loads, preprocesses, and prints a comprehensive summary of the crop classification
dataset containing satellite imagery data with spectral bands and vegetation indices.
"""

import pandas as pd
import numpy as np
from pathlib import Path


def load_data(filepath: str) -> pd.DataFrame:
    """Load the CSV dataset."""
    print(f"Loading data from: {filepath}")
    df = pd.read_csv(filepath)
    print(f"✓ Data loaded successfully!\n")
    return df


def print_basic_summary(df: pd.DataFrame) -> None:
    """Print basic dataset summary."""
    print("=" * 70)
    print("                    DATASET SUMMARY")
    print("=" * 70)
    
    print(f"\n📊 BASIC STATISTICS")
    print("-" * 40)
    print(f"  Total Rows:              {len(df):,}")
    print(f"  Total Columns:           {len(df.columns)}")
    print(f"  Memory Usage:            {df.memory_usage(deep=True).sum() / 1e6:.2f} MB")
    
    # Unique sequences (samples)
    unique_sequences = df['seq_no'].nunique()
    print(f"  Unique Sequences:        {unique_sequences:,}")
    print(f"  Time Steps per Sequence: {df['time_step'].nunique()}")


def print_column_info(df: pd.DataFrame) -> None:
    """Print column information."""
    print(f"\n📋 COLUMN INFORMATION")
    print("-" * 40)
    
    # Spectral bands
    spectral_bands = ['B2', 'B3', 'B4', 'B5', 'B8', 'B11']
    print(f"  Spectral Bands:          {', '.join(spectral_bands)}")
    
    # Vegetation indices
    veg_indices = ['NDVI', 'NDRE', 'EVI2', 'SAVI', 'LSWI', 'RVI', 'DpRVI']
    print(f"  Vegetation Indices:      {', '.join(veg_indices)}")
    
    # SAR data
    sar_features = ['VH', 'VV', 'VH_VV_ratio', 'VV_VH_ratio']
    print(f"  SAR Features:            {', '.join(sar_features)}")
    
    # Metadata
    metadata_cols = ['cropname', 'date', 'seq_no', 'time_step', 'split']
    print(f"  Metadata Columns:        {', '.join(metadata_cols)}")


def print_crop_distribution(df: pd.DataFrame) -> None:
    """Print crop type distribution."""
    print(f"\n🌾 CROP TYPE DISTRIBUTION")
    print("-" * 40)
    
    crop_counts = df['cropname'].value_counts()
    total = len(df)
    
    for crop, count in crop_counts.items():
        percentage = (count / total) * 100
        bar = '█' * int(percentage / 2)
        print(f"  {crop:12s} | {count:>10,} ({percentage:5.2f}%) {bar}")
    
    # Unique samples per crop
    print(f"\n  Unique samples per crop:")
    for crop in crop_counts.index:
        unique_samples = df[df['cropname'] == crop]['seq_no'].nunique()
        print(f"    {crop:12s}: {unique_samples:,} samples")


def print_split_distribution(df: pd.DataFrame) -> None:
    """Print train/val/test split distribution."""
    print(f"\n📂 DATA SPLIT DISTRIBUTION")
    print("-" * 40)
    
    split_counts = df['split'].value_counts()
    total = len(df)
    
    for split, count in split_counts.items():
        percentage = (count / total) * 100
        unique_samples = df[df['split'] == split]['seq_no'].nunique()
        print(f"  {split:6s} | {count:>10,} rows ({percentage:5.2f}%) | {unique_samples:,} samples")


def print_temporal_info(df: pd.DataFrame) -> None:
    """Print temporal information."""
    print(f"\n📅 TEMPORAL INFORMATION")
    print("-" * 40)
    
    print(f"  Time Steps Range:        0 to {df['time_step'].max()}")
    print(f"  Rows per Time Step:      {len(df) // df['time_step'].nunique():,}")
    
    # Date range
    df['date'] = pd.to_datetime(df['date'])
    print(f"  Date Range:              {df['date'].min().date()} to {df['date'].max().date()}")


def print_feature_statistics(df: pd.DataFrame) -> None:
    """Print statistics for numerical features."""
    print(f"\n📈 FEATURE STATISTICS")
    print("-" * 70)
    
    # Select numerical features
    feature_cols = ['B2', 'B3', 'B4', 'B5', 'B8', 'B11', 
                    'NDVI', 'NDRE', 'EVI2', 'SAVI', 'LSWI', 'RVI', 'DpRVI',
                    'VH', 'VV', 'VH_VV_ratio', 'VV_VH_ratio']
    
    print(f"  {'Feature':<15} {'Min':>10} {'Max':>10} {'Mean':>10} {'Std':>10}")
    print(f"  {'-'*15} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    
    for col in feature_cols:
        if col in df.columns:
            min_val = df[col].min()
            max_val = df[col].max()
            mean_val = df[col].mean()
            std_val = df[col].std()
            print(f"  {col:<15} {min_val:>10.4f} {max_val:>10.4f} {mean_val:>10.4f} {std_val:>10.4f}")


def print_missing_values(df: pd.DataFrame) -> None:
    """Print missing values summary."""
    print(f"\n🔍 MISSING VALUES CHECK")
    print("-" * 40)
    
    missing = df.isnull().sum()
    total_missing = missing.sum()
    
    if total_missing == 0:
        print("  ✓ No missing values found in the dataset!")
    else:
        print(f"  Total missing values: {total_missing:,}")
        for col, count in missing[missing > 0].items():
            print(f"    {col}: {count:,} ({count/len(df)*100:.2f}%)")


def print_data_quality(df: pd.DataFrame) -> None:
    """Print data quality checks."""
    print(f"\n✅ DATA QUALITY CHECKS")
    print("-" * 40)
    
    # Check for duplicates
    duplicates = df.duplicated().sum()
    print(f"  Duplicate rows:          {duplicates:,}")
    
    # Check sequence completeness (each seq should have 15 time steps)
    seq_lengths = df.groupby('seq_no').size()
    incomplete_seqs = (seq_lengths != 15).sum()
    print(f"  Incomplete sequences:    {incomplete_seqs:,}")
    
    # Check for negative values in spectral bands (should be >= 0)
    spectral_cols = ['B2', 'B3', 'B4', 'B5', 'B8', 'B11']
    negative_count = (df[spectral_cols] < 0).sum().sum()
    print(f"  Negative spectral values:{negative_count:,}")


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply preprocessing steps to the data."""
    print(f"\n🔧 PREPROCESSING STEPS")
    print("-" * 40)
    
    # 1. Convert date to datetime
    df['date'] = pd.to_datetime(df['date'])
    print("  ✓ Converted 'date' column to datetime")
    
    # 2. Create label encoding for crop names
    crop_mapping = {crop: idx for idx, crop in enumerate(df['cropname'].unique())}
    df['crop_label'] = df['cropname'].map(crop_mapping)
    print(f"  ✓ Created label encoding for crops: {crop_mapping}")
    
    # 3. Create split encoding
    split_mapping = {'train': 0, 'val': 1, 'test': 2}
    df['split_label'] = df['split'].map(split_mapping)
    print(f"  ✓ Created label encoding for splits: {split_mapping}")
    
    # 4. Sort by sequence and time step
    df = df.sort_values(['seq_no', 'time_step']).reset_index(drop=True)
    print("  ✓ Sorted data by sequence number and time step")
    
    return df


def main():
    """Main function to run the preprocessing pipeline."""
    # Define data path
    data_path = Path("data/30k_data.csv")
    
    # Check if file exists
    if not data_path.exists():
        print(f"❌ Error: Data file not found at {data_path}")
        return
    
    # Load data
    df = load_data(str(data_path))
    
    # Print comprehensive summary
    print_basic_summary(df)
    print_column_info(df)
    print_crop_distribution(df)
    print_split_distribution(df)
    print_temporal_info(df)
    print_feature_statistics(df)
    print_missing_values(df)
    print_data_quality(df)
    
    # Preprocess data
    df = preprocess_data(df)
    
    # Final summary
    print(f"\n" + "=" * 70)
    print("                    PREPROCESSING COMPLETE")
    print("=" * 70)
    print(f"\n  Final DataFrame Shape: {df.shape}")
    print(f"  New Columns Added:     crop_label, split_label")
    print(f"\n  Ready for model training! 🚀")
    
    return df


if __name__ == "__main__":
    df = main()
