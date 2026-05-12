import pandas as pd
import json
import os
import logging
import pyarrow.parquet as pq
from pathlib import Path
import argparse

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def get_panel_3833(panel_path="/workspace/data/CpG_sites_names.tsv"):
    """Returns the list of 3833 CpG sites from the panel file."""
    logger.info(f"Loading panel from {panel_path}")
    df = pd.read_csv(panel_path, sep='\t')
    return df['CpG'].tolist()

def get_platform_intersection(data_root="/workspace/data/computage_bench", cache_path="/workspace/epiwatch_code/artifacts/_cache/intersection_columns.json"):
    """
    Returns the intersection of CpG sites across all parquet files.
    Caches the result to avoid recomputing.
    """
    if os.path.exists(cache_path):
        logger.info(f"Loading cached intersection from {cache_path}")
        with open(cache_path, 'r') as f:
            return json.load(f)
            
    logger.info("Computing platform intersection across all parquet files...")
    data_dir = Path(data_root) / 'data'
    all_files = list(data_dir.glob('**/*.parquet'))
    
    intersection = None
    
    for i, fpath in enumerate(all_files):
        logger.info(f"[{i+1}/{len(all_files)}] Reading CpG sites from {fpath.name}")
        # We need to read the column containing CpG IDs. It's usually 'index' or 'ID_REF'.
        schema = pq.read_schema(fpath)
        cpg_col = 'index' if 'index' in schema.names else ('ID_REF' if 'ID_REF' in schema.names else None)
        
        if cpg_col is None:
            logger.error(f"Could not find CpG ID column in {fpath.name}. Available columns: {schema.names[:5]}")
            continue

        table = pq.read_table(fpath, columns=[cpg_col])
        cpg_sites = set(table.column(0).to_pylist())
        
        if intersection is None:
            intersection = cpg_sites
        else:
            intersection = intersection.intersection(cpg_sites)
        
        logger.info(f"Current intersection size: {len(intersection)}")
        if len(intersection) == 0:
            logger.warning("Intersection is empty!")
            break
            
    if intersection:
        result = sorted(list(intersection))
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'w') as f:
            json.dump(result, f)
        return result
    return []

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-intersection", action="store_true")
    parser.add_argument("--data-root", type=str, default="/workspace/data/computage_bench")
    parser.add_argument("--cache-path", type=str, default="/workspace/epiwatch_code/artifacts/_cache/intersection_columns.json")
    args = parser.parse_args()
    
    if args.build_intersection:
        get_platform_intersection(args.data_root, args.cache_path)
