import os
import joblib
import json
import numpy as np
import logging
from src.data_loading import load_split_info, build_xy
from src.feature_sets import get_panel_3833
from src.metrics import compute_regression_metrics, compute_classification_metrics, plot_regression_calibration, plot_classification_calibration

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    artifacts_dir = "/workspace/epiwatch_code/artifacts/panel3833"
    data_root = "/workspace/data/computage_bench"
    split_json = "/workspace/data/computage_bench/balanced_train_test_split.json"
    
    os.makedirs(os.path.join(artifacts_dir, 'plots'), exist_ok=True)
    
    # 1. Load feature columns
    feature_columns = get_panel_3833()
        
    # 2. Load split info
    splits, sample_metadata = load_split_info(split_json)
    
    # 3. Build X, y for test
    logger.info("Loading test data...")
    X_test, y_age_test, y_class_test, test_ids = build_xy(splits['test'], sample_metadata, feature_columns, data_root)
    y_disease_test = (y_class_test != 'HC').astype(int)
    
    # 4. Evaluate Model 1
    model1_path = os.path.join(artifacts_dir, 'models', 'model1.joblib')
    if os.path.exists(model1_path):
        logger.info("Evaluating Model 1...")
        m1 = joblib.load(model1_path)
        y_pred1 = m1.predict(X_test)
        metrics1 = compute_regression_metrics(y_age_test, y_pred1)
        print("\n--- Model 1 (Age Regression) Metrics ---")
        print(json.dumps(metrics1, indent=2))
        plot_regression_calibration(y_age_test, y_pred1, "Model 1 (Age)", os.path.join(artifacts_dir, 'plots', 'model1_calibration.png'))
    
    # 5. Evaluate Model 2
    model2_path = os.path.join(artifacts_dir, 'models', 'model2.joblib')
    if os.path.exists(model2_path):
        logger.info("Evaluating Model 2...")
        m2 = joblib.load(model2_path)
        p2_test = m2.predict_proba(X_test)
        metrics2 = compute_classification_metrics(y_disease_test, p2_test)
        print("\n--- Model 2 (Binary Disease) Metrics ---")
        print(json.dumps(metrics2, indent=2))
        plot_classification_calibration(y_disease_test, p2_test, "Model 2 (Disease Binary)", os.path.join(artifacts_dir, 'plots', 'model2_calibration.png'))

if __name__ == "__main__":
    main()
