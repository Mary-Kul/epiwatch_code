import joblib
import numpy as np

def main():
    model_path = "/workspace/epiwatch_code/artifacts/panel3833/models/model1.joblib"
    pipeline = joblib.load(model_path)
    
    # The pipeline structure is: [('imputer', ...), ('scaler', ...), ('model', ...)]
    model = pipeline.named_steps['model']
    
    coefs = model.coef_
    non_zero = np.sum(coefs != 0)
    total = len(coefs)
    
    print(f"Total features in panel: {total}")
    print(f"Features with non-zero coefficients (selected by ElasticNet): {non_zero}")
    print(f"Sparsity: {100 * (1 - non_zero/total):.2f}%")

if __name__ == "__main__":
    main()
