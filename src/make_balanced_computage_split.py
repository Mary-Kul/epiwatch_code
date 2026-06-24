import pandas as pd
import numpy as np
import json
import argparse
import os
from datetime import datetime
from sklearn.model_selection import train_test_split

def make_balanced_split(
    data_dir,
    output_path,
    test_size=0.2,
    seed=42,
    age_min=0,
    age_max=120,
    age_bin_years=10,
    source_split="all",
):
    """
    Creates a balanced train/test split for ComputAge data.
    """
    # 1. Load metadata
    train_meta_path = os.path.join(data_dir, 'computage_train_meta.tsv')
    bench_meta_path = os.path.join(data_dir, 'computage_bench_meta.tsv')
    
    if not os.path.exists(train_meta_path) or not os.path.exists(bench_meta_path):
        raise FileNotFoundError(f"Metadata files not found in {data_dir}")
        
    train_df = pd.read_csv(train_meta_path, sep='\t')
    bench_df = pd.read_csv(bench_meta_path, sep='\t')
    
    train_df['SourceSplit'] = 'computage_train'
    bench_df['SourceSplit'] = 'computage_benchmark'
    
    df = pd.concat([train_df, bench_df], ignore_index=True)
    if source_split != "all":
        df = df[df["SourceSplit"] == source_split].reset_index(drop=True)
    initial_count = len(df)
    
    # 2. Filtering and Cleaning
    # Handle duplicates in SampleID
    duplicates = df[df['SampleID'].duplicated(keep='first')]
    duplicate_ids = duplicates['SampleID'].tolist()
    df = df.drop_duplicates(subset='SampleID', keep='first').reset_index(drop=True)
    
    # Exclude samples with missing or invalid Age
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    invalid_age = df[df['Age'].isna() | (df['Age'] < age_min) | (df['Age'] > age_max)]
    invalid_age_ids = invalid_age['SampleID'].tolist()
    
    excluded_samples = list(set(duplicate_ids + invalid_age_ids))
    
    df = df.drop(invalid_age.index).reset_index(drop=True)
    
    # 3. Feature Engineering for Stratification
    # Age Bins
    bins = list(range(age_min, age_max + age_bin_years, age_bin_years))
    labels = [f"{bins[i]}-{bins[i+1]-1}" for i in range(len(bins)-1)]
    df['AgeBin'] = pd.cut(df['Age'], bins=bins, labels=labels, right=False)
    
    # Stratification Key Construction
    # We want to balance by: AgeBin, Class, Gender, PlatformID, Tissue, CellType
    # To avoid too many unique strata with 1 sample, we'll use a fallback mechanism
    
    if source_split == "computage_train":
        strat_cols = ['AgeBin', 'Gender', 'PlatformID', 'CellType']
    else:
        strat_cols = ['AgeBin', 'Class', 'Gender', 'PlatformID', 'Tissue', 'CellType']
    
    # Fill NAs for stratification
    # Note: AgeBin is categorical, so we need to add 'UNKNOWN' to categories if it has NAs
    if df['AgeBin'].isna().any():
        df['AgeBin'] = df['AgeBin'].cat.add_categories(['UNKNOWN']).fillna('UNKNOWN')
    
    for col in strat_cols:
        if col != 'AgeBin':
            df[col] = df[col].fillna('UNKNOWN')
    
    # Create a combined key
    df['strat_key'] = df[strat_cols].astype(str).agg('_'.join, axis=1)
    
    # 4. Deterministic Stratified Split
    # Fallback logic: if a stratum has only 1 member, it can't be split.
    # We'll progressively simplify the key for singletons.
    
    def get_strat_key(row, cols):
        return '_'.join([str(row[c]) for k, c in enumerate(cols)])

    if source_split == "computage_train":
        fallback_levels = [
            ['AgeBin', 'Gender', 'PlatformID', 'CellType'],
            ['AgeBin', 'Gender', 'PlatformID'],
            ['AgeBin', 'PlatformID'],
            ['AgeBin'],
            ['SourceSplit'] # Very broad fallback
        ]
    else:
        fallback_levels = [
            ['AgeBin', 'Class', 'Gender', 'PlatformID', 'Tissue', 'CellType'],
            ['AgeBin', 'Class', 'Gender', 'PlatformID'],
            ['AgeBin', 'Class', 'PlatformID'],
            ['AgeBin', 'Class'],
            ['AgeBin'],
            ['SourceSplit'] # Very broad fallback
        ]
    
    df['strat_key'] = df[fallback_levels[0]].astype(str).agg('_'.join, axis=1)
    
    for i in range(1, len(fallback_levels)):
        counts = df['strat_key'].value_counts()
        singletons = df['strat_key'].map(counts) == 1
        if not singletons.any():
            break
        
        # Update strat_key for singletons using the next level of simplification
        df.loc[singletons, 'strat_key'] = df.loc[singletons, fallback_levels[i]].astype(str).agg('_'.join, axis=1)
    
    # Final check for singletons - if any left, group them into a single 'FINAL_FALLBACK'
    counts = df['strat_key'].value_counts()
    final_singletons = df['strat_key'].map(counts) == 1
    if final_singletons.any():
        df.loc[final_singletons, 'strat_key'] = 'FINAL_FALLBACK'

    # Ensure we have at least 2 samples in the final fallback if it exists
    if (df['strat_key'] == 'FINAL_FALLBACK').sum() == 1:
        # If only one sample is left in FINAL_FALLBACK, merge it with the largest group
        largest_group = df['strat_key'].value_counts().idxmax()
        df.loc[df['strat_key'] == 'FINAL_FALLBACK', 'strat_key'] = largest_group

    train_idx, test_idx = train_test_split(
        df.index, 
        test_size=test_size, 
        random_state=seed, 
        stratify=df['strat_key']
    )
    
    train_samples = df.loc[train_idx, 'SampleID'].tolist()
    test_samples = df.loc[test_idx, 'SampleID'].tolist()
    
    # 5. Diagnostics
    def get_dist(series):
        return series.value_counts(normalize=True).to_dict()
    
    def get_shift(train_s, test_s):
        t_dist = get_dist(train_s)
        v_dist = get_dist(test_s)
        all_keys = set(t_dist.keys()) | set(v_dist.keys())
        diffs = {k: abs(t_dist.get(k, 0) - v_dist.get(k, 0)) for k in all_keys}
        return {
            "max_abs_diff": max(diffs.values()) if diffs else 0,
            "mean_abs_diff": np.mean(list(diffs.values())) if diffs else 0,
            "distributions": {"train": t_dist, "test": v_dist}
        }

    diagnostics = {
        "counts": {
            "initial": initial_count,
            "included": len(df),
            "excluded": len(excluded_samples),
            "train": len(train_samples),
            "test": len(test_samples)
        },
        "excluded_samples": excluded_samples,
        "metrics": {}
    }
    
    for col in strat_cols + ['SourceSplit', 'DatasetID']:
        diagnostics["metrics"][col] = get_shift(df.loc[train_idx, col], df.loc[test_idx, col])
        
    # Age stats
    diagnostics["metrics"]["Age"] = {
        "train": df.loc[train_idx, "Age"].describe().to_dict(),
        "test": df.loc[test_idx, "Age"].describe().to_dict(),
        "mean_diff": abs(df.loc[train_idx, "Age"].mean() - df.loc[test_idx, "Age"].mean())
    }
    
    # 6. Prepare JSON Output
    output = {
        "created_at": datetime.now().isoformat(),
        "parameters": {
            "test_size": test_size,
            "seed": seed,
            "age_min": age_min,
            "age_max": age_max,
            "age_bin_years": age_bin_years,
            "source_split": source_split,
            "population": "computage_train_only" if source_split == "computage_train" else "all_samples_including_conditions",
            "stratification_columns": strat_cols,
        },
        "logic_description": (
            "Balanced split inside ComputAge train metadata only."
            if source_split == "computage_train"
            else "Balanced split across train and benchmark metadata to minimize domain shift."
        ),
        "logic_steps": [
            "Merged computage_train_meta.tsv and computage_bench_meta.tsv",
            f"Filtered SourceSplit to {source_split}" if source_split != "all" else "Kept all SourceSplit values",
            f"Filtered Age to range [{age_min}, {age_max}]",
            f"Created age bins of {age_bin_years} years",
            f"Constructed stratification key using {', '.join(strat_cols)}",
            "Applied fallback stratification for small strata to ensure deterministic split",
            "Performed stratified train/test split"
        ],
        "splits": {
            "train": train_samples,
            "test": test_samples
        },
        "sample_metadata": df.set_index('SampleID')[['DatasetID', 'SourceSplit', 'Age', 'AgeBin', 'Class', 'Gender', 'PlatformID', 'Tissue', 'CellType']].to_dict(orient='index'),
        "diagnostics": diagnostics
    }
    
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"Successfully created balanced split at {output_path}")
    print(f"Included: {len(df)}, Excluded: {len(excluded_samples)}")
    print(f"Train: {len(train_samples)}, Test: {len(test_samples)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate balanced train/test split for ComputAge data.")
    parser.add_argument("--data-dir", type=str, default="/workspace/data/computage_bench", help="Directory containing metadata TSV files")
    parser.add_argument("--output", type=str, default="/workspace/data/computage_bench/balanced_train_test_split.json", help="Path to save the JSON output")
    parser.add_argument("--test-size", type=float, default=0.2, help="Proportion of the dataset to include in the test split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--source-split",
        choices=["all", "computage_train", "computage_benchmark"],
        default="all",
        help="SourceSplit population to split. Use computage_train to train/evaluate only within original ComputAge train.",
    )
    
    args = parser.parse_args()
    
    make_balanced_split(
        data_dir=args.data_dir,
        output_path=args.output,
        test_size=args.test_size,
        seed=args.seed,
        source_split=args.source_split,
    )
