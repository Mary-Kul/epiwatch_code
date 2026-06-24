import pandas as pd
import numpy as np
import os
import json
import logging
import pyarrow.parquet as pq
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_split_info(split_json_path):
    """Loads the train/test split and metadata from the JSON file."""
    logger.info(f"Loading split info from {split_json_path}")
    with open(split_json_path, 'r') as f:
        data = json.load(f)
    return data['splits'], data['sample_metadata']

def get_parquet_path(dataset_id, source_split, data_root):
    """Returns the path to the parquet file for a given dataset and split."""
    # SourceSplit is either 'computage_train' or 'computage_benchmark'
    split_dir = 'train' if source_split == 'computage_train' else 'benchmark'
    prefix = 'computage_train_data_' if source_split == 'computage_train' else 'computage_bench_data_'
    path = Path(data_root) / 'data' / split_dir / f"{prefix}{dataset_id}.parquet"
    return path

def build_xy(sample_ids, sample_metadata, feature_columns, data_root):
    """
    Loads parquet files for the given samples and features.
    Returns X (np.float32), y_age, y_class, and sample_ids.
    """
    feature_columns = list(feature_columns)
    num_samples = len(sample_ids)
    num_features = len(feature_columns)
    
    logger.info(f"Building X, y for {num_samples} samples and {num_features} features")
    
    # Initialize X with NaNs
    X = np.full((num_samples, num_features), np.nan, dtype=np.float32)
    y_age = np.zeros(num_samples, dtype=np.float32)
    y_class = [None] * num_samples
    
    # Map sample_id to its index in the output
    sample_to_idx = {sid: i for i, sid in enumerate(sample_ids)}
    
    # Group samples by DatasetID to minimize parquet reads
    datasets = {}
    for sid in sample_ids:
        meta = sample_metadata[sid]
        ds_id = meta['DatasetID']
        src_split = meta['SourceSplit']
        if (ds_id, src_split) not in datasets:
            datasets[(ds_id, src_split)] = []
        datasets[(ds_id, src_split)].append(sid)
        
    total_nan_count = 0
    total_elements = 0
    
    for (ds_id, src_split), ds_samples in datasets.items():
        pq_path = get_parquet_path(ds_id, src_split, data_root)
        if not pq_path.exists():
            logger.error(f"Parquet file not found: {pq_path}")
            continue
            
        logger.info(f"Loading {len(ds_samples)} samples from {pq_path.name}")
        
        # Load only necessary samples and features if possible, 
        # but pandas read_parquet doesn't support row filtering well without loading the whole thing or using pyarrow.
        # We'll load the whole thing and then filter.
        try:
            # The parquet is stored as (CpG x samples), so we need to transpose.
            # We can use columns argument to filter samples (which are columns in the file).
            # We also need to identify the CpG ID column ('index' or 'ID_REF').
            schema = pq.read_schema(pq_path)
            cpg_col = 'index' if 'index' in schema.names else ('ID_REF' if 'ID_REF' in schema.names else None)
            
            if cpg_col is None:
                logger.error(f"Could not find CpG ID column in {pq_path.name}")
                continue

            columns = [cpg_col] + ds_samples
            df = pd.read_parquet(pq_path, columns=columns)
            # If the CpG IDs are in a column, set it as index
            if cpg_col in df.columns:
                df = df.set_index(cpg_col)
            # Transpose to get (samples x CpG)
            df = df.T
            
            # Find which requested features are present in this dataset
            present_features = df.columns.intersection(feature_columns)
            missing_features_count = len(feature_columns) - len(present_features)
            
            if missing_features_count > 0:
                logger.warning(f"Dataset {ds_id} missing {missing_features_count} features")
            
            # Fill X
            for sid in ds_samples:
                idx = sample_to_idx[sid]
                # Map present features to their indices in feature_columns
                # This is a bit slow, let's optimize
                row_data = df.loc[sid]
                
                # Use a mask or reindex to align with feature_columns
                aligned_row = row_data.reindex(feature_columns).values.astype(np.float32)
                X[idx] = aligned_row
                
                # Fill y
                y_age[idx] = sample_metadata[sid]['Age']
                y_class[idx] = sample_metadata[sid]['Class']
                
                total_nan_count += np.isnan(aligned_row).sum()
                total_elements += num_features
                
        except Exception as e:
            logger.error(f"Error loading {pq_path}: {e}")
            
    nan_fraction = total_nan_count / total_elements if total_elements > 0 else 0
    logger.info(f"Data loading complete. Overall NaN fraction: {nan_fraction:.2%}")
    
    return X, y_age, np.array(y_class), sample_ids
