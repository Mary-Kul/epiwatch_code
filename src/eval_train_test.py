import os
import joblib
import json
import numpy as np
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
    
    # 4. Evaluate on Train
    logger.info("Loading train data...")
    X_train, y_age_train, _, _ = build_xy(splits['train'], sample_metadata, feature_columns, data_root)
    logger.info("Predicting on train...")
    y_pred_train = m1.predict(X_train)
    metrics_train = compute_regression_metrics(y_age_train, y_pred_train)
    
    # 5. Evaluate on Test
    logger.info("Loading test data...")
    X_test, y_age_test, _, _ = build_xy(splits['test'], sample_metadata, feature_columns, data_root)
    logger.info("Predicting on test...")
    y_pred_test = m1.predict(X_test)
    metrics_test = compute_regression_metrics(y_age_test, y_pred_test)
    
    print("\n=== Model 1 (Age Regression) Comparison ===")
    print(f"{'Metric':<20} | {'Train':<15} | {'Test':<15}")
    print("-" * 55)
    for key in ['mae', 'rmse', 'mse', 'r2', 'spearman']:
        print(f"{key:<20} | {metrics_train[key]:<15.4f} | {metrics_test[key]:<15.4f}")

if __name__ == "__main__":
    main()
