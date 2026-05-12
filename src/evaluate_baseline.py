import os
import argparse
import logging
import joblib
import json
import numpy as np
import matplotlib.pyplot as plt

from src.data_loading import load_split_info, build_xy
from src.feature_sets import get_panel_3833, get_platform_intersection
from src.metrics import compute_regression_metrics, compute_classification_metrics, plot_regression_calibration, plot_classification_calibration

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="/workspace/data/computage_bench")
    parser.add_argument("--split-json", type=str, default="/workspace/data/computage_bench/balanced_train_test_split.json")
    args = parser.parse_args()
    
    os.makedirs(os.path.join(args.artifacts_dir, 'metrics'), exist_ok=True)
    os.makedirs(os.path.join(args.artifacts_dir, 'plots'), exist_ok=True)
    
    # 1. Load config
    with open(os.path.join(args.artifacts_dir, 'config.json'), 'r') as f:
        config = json.load(f)
    
    # 2. Load feature columns
    if config['feature_set'] == "panel3833":
        feature_columns = get_panel_3833()
    else:
        feature_columns = get_platform_intersection(args.data_root)
        
    # 3. Load split info
    splits, sample_metadata = load_split_info(args.split_json)
    
    # 4. Build X, y for test
    X_test, y_age_test, y_class_test, test_ids = build_xy(splits['test'], sample_metadata, feature_columns, args.data_root)
    y_disease_test = (y_class_test != 'HC').astype(int)
    
    # 5. Load models and evaluate
    # Model 1
    m1 = joblib.load(os.path.join(args.artifacts_dir, 'models', 'model1.joblib'))
    y_pred1 = m1.predict(X_test)
    metrics1 = compute_regression_metrics(y_age_test, y_pred1)
    with open(os.path.join(args.artifacts_dir, 'metrics', 'model1.json'), 'w') as f:
        json.dump(metrics1, f, indent=2)
    plot_regression_calibration(y_age_test, y_pred1, "Model 1 (Age)", os.path.join(args.artifacts_dir, 'plots', 'model1_calibration.png'))
    
    # Model 2
    m2 = joblib.load(os.path.join(args.artifacts_dir, 'models', 'model2.joblib'))
    p2_test = m2.predict_proba(X_test)
    metrics2 = compute_classification_metrics(y_disease_test, p2_test)
    with open(os.path.join(args.artifacts_dir, 'metrics', 'model2.json'), 'w') as f:
        json.dump(metrics2, f, indent=2)
    plot_classification_calibration(y_disease_test, p2_test, "Model 2 (Disease Binary)", os.path.join(args.artifacts_dir, 'plots', 'model2_calibration.png'))
    
    # Model 3
    m3 = joblib.load(os.path.join(args.artifacts_dir, 'models', 'model3.joblib'))
    p3_test = m3.predict_proba(X_test)
    metrics3 = compute_classification_metrics(y_class_test, p3_test, labels=config['classes'])
    with open(os.path.join(args.artifacts_dir, 'metrics', 'model3.json'), 'w') as f:
        json.dump(metrics3, f, indent=2)
    plot_classification_calibration(y_class_test, p3_test, "Model 3 (Class 8-way)", os.path.join(args.artifacts_dir, 'plots', 'model3_calibration.png'), labels=config['classes'])
    
    # Model 4
    m4 = joblib.load(os.path.join(args.artifacts_dir, 'models', 'model4.joblib'))
    X_aug_test = np.hstack([X_test, p2_test[:, 1:2], p3_test])
    y_pred4 = m4.predict(X_aug_test)
    metrics4 = compute_regression_metrics(y_age_test, y_pred4)
    with open(os.path.join(args.artifacts_dir, 'metrics', 'model4.json'), 'w') as f:
        json.dump(metrics4, f, indent=2)
    plot_regression_calibration(y_age_test, y_pred4, "Model 4 (Augmented Age)", os.path.join(args.artifacts_dir, 'plots', 'model4_calibration.png'))
    
    logger.info(f"Evaluation complete. Results saved in {args.artifacts_dir}")

if __name__ == "__main__":
    main()
