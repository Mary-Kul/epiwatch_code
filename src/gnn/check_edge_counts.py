import numpy as np
import pandas as pd
import json
from src.data_loading import build_xy, load_split_info
from src.feature_sets import get_panel_3833
from src.gnn.config import GNNPaths

def check_thresholds():
    paths = GNNPaths()
    cpg_sites = get_panel_3833(str(paths.panel_path))
    
    split_json = "/workspace/data/computage_bench/computage_train_stratified_split.json"
    with open(split_json, "r") as f:
        splits = json.load(f)
    train_ids = splits["splits"]["train"]
    sample_metadata = splits["sample_metadata"]
    
    # Building X, y for approx 6000 samples
    x_train, _, _, _ = build_xy(train_ids, sample_metadata, cpg_sites, str(paths.data_root))
    
    # Impute
    impute_values = np.nanmean(x_train, axis=0)
    impute_values = np.nan_to_num(impute_values, nan=0.0)
    x = np.where(np.isnan(x_train), impute_values[None, :], x_train).astype(np.float32)
    
    print("Computing correlations...")
    corr = np.corrcoef(x, rowvar=False)
    abs_corr = np.abs(corr)
    np.fill_diagonal(abs_corr, 0.0)
    
    thresholds = [0.70, 0.75, 0.80, 0.85, 0.90]
    for t in thresholds:
        count = (abs_corr > t).sum()
        print(f"Threshold {t}: {count} edges ({count / 2} undirected)")

if __name__ == "__main__":
    check_thresholds()
