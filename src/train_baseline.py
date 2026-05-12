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

def train_models_2_3(X, y_class, output_dir):
    """Trains Model 2 (Binary disease) and Model 3 (8-way Class)."""
    y_disease = (y_class != 'HC').astype(int)
    oof_path = os.path.join(output_dir, 'models', 'oof_probs.joblib')
    
    # Model 2: Binary
    model2_path = os.path.join(output_dir, 'models', 'model2.joblib')
    if os.path.exists(model2_path):
        logger.info(f"Model 2 already exists at {model2_path}. Loading.")
        pipeline2 = joblib.load(model2_path)
    else:
        logger.info("Training Model 2 (Binary disease clf)...")
        pipeline2 = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler()),
            ('model', LogisticRegressionCV(penalty='elasticnet', solver='saga', l1_ratios=[0.1, 0.5, 0.9], cv=5, max_iter=5000, n_jobs=-1, verbose=1))
        ])
        pipeline2.fit(X, y_disease)
        joblib.dump(pipeline2, model2_path)
        logger.info(f"Model 2 saved to {model2_path}")

    # Model 3: Multiclass
    model3_path = os.path.join(output_dir, 'models', 'model3.joblib')
    if os.path.exists(model3_path):
        logger.info(f"Model 3 already exists at {model3_path}. Loading.")
        pipeline3 = joblib.load(model3_path)
    else:
        logger.info("Training Model 3 (8-way Class clf)...")
        pipeline3 = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler()),
            ('model', LogisticRegressionCV(penalty='elasticnet', solver='saga', l1_ratios=[0.1, 0.5, 0.9], cv=5, max_iter=5000, n_jobs=-1, multi_class='multinomial', verbose=1))
        ])
        pipeline3.fit(X, y_class)
        joblib.dump(pipeline3, model3_path)
        logger.info(f"Model 3 saved to {model3_path}")

    # OOF Probabilities
    if os.path.exists(oof_path):
        logger.info(f"OOF probabilities already exist at {oof_path}. Loading.")
        oof_data = joblib.load(oof_path)
        p2_oof = oof_data['p2_oof']
        p3_oof = oof_data['p3_oof']
    else:
        logger.info("Computing OOF probabilities for models 2 and 3...")
        p2_oof = cross_val_predict(pipeline2, X, y_disease, cv=5, method='predict_proba', n_jobs=-1)
        p3_oof = cross_val_predict(pipeline3, X, y_class, cv=5, method='predict_proba', n_jobs=-1)
        joblib.dump({'p2_oof': p2_oof, 'p3_oof': p3_oof}, oof_path)
        logger.info(f"OOF probabilities saved to {oof_path}")
    
    return pipeline2, pipeline3, p2_oof, p3_oof

def train_model4(X, p2_probs, p3_probs, y_age, output_dir):
    """Trains Model 4: ElasticNetCV on [CpG, p2, p3] -> Age."""
    model4_path = os.path.join(output_dir, 'models', 'model4.joblib')
    if os.path.exists(model4_path):
        logger.info(f"Model 4 already exists at {model4_path}. Skipping.")
        return joblib.load(model4_path)

    logger.info("Training Model 4 (Augmented Age regression)...")
    # p2_probs is (n, 2), we only need p(diseased) which is column 1
    X_aug = np.hstack([X, p2_probs[:, 1:2], p3_probs])
    
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler()),
        ('model', ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=5, n_jobs=-1, max_iter=10000, verbose=1))
    ])
    pipeline.fit(X_aug, y_age)
    
    joblib.dump(pipeline, model4_path)
    logger.info(f"Model 4 saved to {model4_path}")
    return pipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-set", type=str, choices=["panel3833", "intersection"], required=True)
    parser.add_argument("--data-root", type=str, default="/workspace/data/computage_bench")
    parser.add_argument("--split-json", type=str, default="/workspace/data/computage_bench/balanced_train_test_split.json")
    parser.add_argument("--output-dir", type=str, required=True)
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
    train_model1(X_train, y_age_train, args.output_dir)
    m2, m3, p2_oof, p3_oof = train_models_2_3(X_train, y_class_train, args.output_dir)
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
