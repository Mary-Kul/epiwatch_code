import os
import joblib
import json
import numpy as np
import pandas as pd
import logging
from src.data_loading import load_split_info, build_xy
from src.feature_sets import get_panel_3833
from src.metrics import compute_regression_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    artifacts_dir = "/workspace/epiwatch_code/artifacts/panel3833"
    data_root = "/workspace/data/computage_bench"
    split_json = "/workspace/data/computage_bench/balanced_train_test_split.json"
    
    # 1. Load feature columns
    feature_columns = get_panel_3833()
        
    # 2. Load split info
    splits, sample_metadata = load_split_info(split_json)
    
    # 3. Load Model 1
    model1_path = os.path.join(artifacts_dir, 'models', 'model1.joblib')
    if not os.path.exists(model1_path):
        print("Model 1 not found.")
        return
    m1 = joblib.load(model1_path)
    
    # 4. Load Test Data
    logger.info("Loading test data...")
    X_test, y_age_test, y_class_test, test_ids = build_xy(splits['test'], sample_metadata, feature_columns, data_root)
    
    # 5. Predict
    logger.info("Predicting on test...")
    y_pred_test = m1.predict(X_test)
    
    # 6. Analyze by group (HC vs Diseased)
    is_hc = (y_class_test == 'HC')
    
    metrics_hc = compute_regression_metrics(y_age_test[is_hc], y_pred_test[is_hc])
    metrics_diseased = compute_regression_metrics(y_age_test[~is_hc], y_pred_test[~is_hc])
    
    print("\n=== Model 1 (Age Regression) Group Analysis (Test Set) ===")
    print(f"{'Metric':<20} | {'HC (Healthy)':<15} | {'Diseased':<15}")
    print("-" * 55)
    for key in ['mae', 'rmse', 'mse', 'r2', 'spearman']:
        print(f"{key:<20} | {metrics_hc[key]:<15.4f} | {metrics_diseased[key]:<15.4f}")
    
    # Mean Bias
    print(f"{'Mean Bias (Pred-True)':<20} | {metrics_hc['mean_bias']:<15.4f} | {metrics_diseased['mean_bias']:<15.4f}")
    
    # Count
    print(f"{'Sample Count':<20} | {np.sum(is_hc):<15} | {np.sum(~is_hc):<15}")

if __name__ == "__main__":
    main()
