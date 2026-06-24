import os
import argparse
import logging
import joblib
import json
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV, LogisticRegressionCV
from sklearn.model_selection import cross_val_predict

from src.data_loading import load_split_info, build_xy
from src.feature_sets import get_panel_3833, get_platform_intersection

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train_model1(X, y_age, output_dir):
    """Trains Model 1: ElasticNetCV on CpG -> Age."""
    model_path = os.path.join(output_dir, 'models', 'model1.joblib')
    if os.path.exists(model_path):
        logger.info(f"Model 1 already exists at {model_path}. Skipping.")
        return joblib.load(model_path)

    logger.info("Training Model 1 (Age regression)...")
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler()),
        ('model', ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=5, n_jobs=-1, max_iter=10000, verbose=1))
    ])
    pipeline.fit(X, y_age)
    
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(pipeline, model_path)
    logger.info(f"Model 1 saved to {model_path}")
    return pipeline

def train_model2(X, y_class, output_dir):
    """Trains Model 2 (Binary disease)."""
    y_disease = (y_class != 'HC').astype(int)
    model2_path = os.path.join(output_dir, 'models', 'model2.joblib')
    if os.path.exists(model2_path):
        logger.info(f"Model 2 already exists at {model2_path}. Loading.")
        return joblib.load(model2_path)
    
    logger.info("Training Model 2 (Binary disease clf)...")
    pipeline2 = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler()),
        ('model', LogisticRegressionCV(penalty='elasticnet', solver='saga', l1_ratios=[0.1, 0.5, 0.9], cv=5, max_iter=5000, n_jobs=-1, verbose=1))
    ])
    pipeline2.fit(X, y_disease)
    joblib.dump(pipeline2, model2_path)
    logger.info(f"Model 2 saved to {model2_path}")
    return pipeline2

def train_model3(X, y_class, output_dir):
    """Trains Model 3 (8-way Class)."""
    model3_path = os.path.join(output_dir, 'models', 'model3.joblib')
    if os.path.exists(model3_path):
        logger.info(f"Model 3 already exists at {model3_path}. Loading.")
        return joblib.load(model3_path)
    
    logger.info("Training Model 3 (8-way Class clf)...")
    pipeline3 = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler()),
        ('model', LogisticRegressionCV(penalty='elasticnet', solver='saga', l1_ratios=[0.1, 0.5, 0.9], cv=5, max_iter=5000, n_jobs=-1, multi_class='multinomial', verbose=1))
    ])
    pipeline3.fit(X, y_class)
    joblib.dump(pipeline3, model3_path)
    logger.info(f"Model 3 saved to {model3_path}")
    return pipeline3

def compute_oof(pipeline, X, y, method, path):
    if os.path.exists(path):
        logger.info(f"OOF data already exists at {path}. Loading.")
        return joblib.load(path)
    logger.info(f"Computing OOF for {path}...")
    oof = cross_val_predict(pipeline, X, y, cv=5, method=method, n_jobs=-1)
    joblib.dump(oof, path)
    return oof

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-set", type=str, choices=["panel3833", "intersection"], required=True)
    parser.add_argument("--data-root", type=str, default="/workspace/data/computage_bench")
    parser.add_argument("--split-json", type=str, default="/workspace/data/computage_bench/balanced_train_test_split.json")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--parallel", action="store_true", help="Run model 1 and 2/3 in parallel")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'models'), exist_ok=True)
    
    # 1. Load feature columns
    if args.feature_set == "panel3833":
        feature_columns = get_panel_3833()
    else:
        feature_columns = get_platform_intersection(args.data_root)
        
    # 2. Load split info
    splits, sample_metadata = load_split_info(args.split_json)
    
    # 3. Build X, y for train
    X_train, y_age_train, y_class_train, train_ids = build_xy(splits['train'], sample_metadata, feature_columns, args.data_root)
    
    # 4. Train models
    if args.parallel:
        logger.info("Starting parallel training of Model 1 and Models 2/3...")
        from joblib import Parallel, delayed
        
        # We run Model 1 and (Model 2, Model 3) in parallel
        # Note: Model 2 and 3 are still sequential relative to each other in this simple setup
        # but parallel to Model 1.
        def run_m1():
            return train_model1(X_train, y_age_train, args.output_dir)
            
        def run_m23():
            m2 = train_model2(X_train, y_class_train, args.output_dir)
            m3 = train_model3(X_train, y_class_train, args.output_dir)
            return m2, m3

        results = Parallel(n_jobs=2)( [delayed(run_m1)(), delayed(run_m23)()] )
        m1 = results[0]
        m2, m3 = results[1]
    else:
        m1 = train_model1(X_train, y_age_train, args.output_dir)
        m2 = train_model2(X_train, y_class_train, args.output_dir)
        m3 = train_model3(X_train, y_class_train, args.output_dir)
    
    # OOF Probabilities (needed for Model 4)
    y_disease_train = (y_class_train != 'HC').astype(int)
    p2_oof = compute_oof(m2, X_train, y_disease_train, 'predict_proba', os.path.join(args.output_dir, 'models', 'p2_oof.joblib'))
    p3_oof = compute_oof(m3, X_train, y_class_train, 'predict_proba', os.path.join(args.output_dir, 'models', 'p3_oof.joblib'))
    
    # Model 4
    train_model4(X_train, p2_oof, p3_oof, y_age_train, args.output_dir)
    
    # Save config
    config = {
        "feature_set": args.feature_set,
        "num_features": len(feature_columns),
        "num_train_samples": len(train_ids),
        "classes": m3.classes_.tolist()
    }
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

if __name__ == "__main__":
    main()
