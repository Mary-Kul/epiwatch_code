import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr, pearsonr
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

def compute_regression_metrics(y_true, y_pred):
    """
    Computes regression metrics including MSE, Spearman, Pearson, 
    and calibration slope/intercept.
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    spearman_corr, _ = spearmanr(y_true, y_pred)
    pearson_corr, _ = pearsonr(y_true, y_pred)
    
    # Calibration slope and intercept: y_true ~ alpha + beta * y_pred
    reg = LinearRegression().fit(y_pred.reshape(-1, 1), y_true)
    slope = reg.coef_[0]
    intercept = reg.intercept_
    
    # Bootstrap for CI of slope and intercept
    n_bootstrap = 1000
    slopes = []
    intercepts = []
    indices = np.arange(len(y_true))
    for _ in range(n_bootstrap):
        boot_idx = np.random.choice(indices, size=len(indices), replace=True)
        if len(np.unique(y_pred[boot_idx])) < 2:
            continue
        boot_reg = LinearRegression().fit(y_pred[boot_idx].reshape(-1, 1), y_true[boot_idx])
        slopes.append(boot_reg.coef_[0])
        intercepts.append(boot_reg.intercept_)
    
    slope_ci = (np.percentile(slopes, 2.5), np.percentile(slopes, 97.5))
    intercept_ci = (np.percentile(intercepts, 2.5), np.percentile(intercepts, 97.5))
    
    # Mean bias
    mean_bias = np.mean(y_pred - y_true)
    
    # Bin-wise bias
    df = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred})
    df['bin'] = pd.qcut(df['y_pred'], q=10, duplicates='drop')
    bin_stats = df.groupby('bin', observed=True).agg({'y_true': 'mean', 'y_pred': 'mean'})
    bin_bias_mae = np.mean(np.abs(bin_stats['y_pred'] - bin_stats['y_true']))
    
    return {
        'mse': float(mse),
        'rmse': float(rmse),
        'mae': float(mae),
        'r2': float(r2),
        'spearman': float(spearman_corr),
        'pearson': float(pearson_corr),
        'calib_slope': float(slope),
        'calib_intercept': float(intercept),
        'calib_slope_ci': [float(slope_ci[0]), float(slope_ci[1])],
        'calib_intercept_ci': [float(intercept_ci[0]), float(intercept_ci[1])],
        'mean_bias': float(mean_bias),
        'bin_bias_mae': float(bin_bias_mae)
    }

def compute_classification_metrics(y_true, y_prob, labels=None):
    """
    Computes classification metrics including ECE and Brier score.
    y_prob is expected to be probabilities for the positive class (binary) 
    or a matrix of probabilities (multiclass).
    """
    from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, f1_score
    
    metrics = {}
    
    if len(y_prob.shape) == 1 or y_prob.shape[1] == 2:
        # Binary
        if len(y_prob.shape) == 2:
            y_prob_pos = y_prob[:, 1]
        else:
            y_prob_pos = y_prob
            
        y_pred = (y_prob_pos > 0.5).astype(int)
        # Ensure y_true is 0/1
        if labels is not None:
            y_true_bin = (y_true == labels[1]).astype(int)
        else:
            # Assume y_true is already 0/1 or similar
            unique_vals = np.unique(y_true)
            y_true_bin = (y_true == unique_vals[1]).astype(int)

        metrics['accuracy'] = float(accuracy_score(y_true_bin, y_pred))
        metrics['f1_macro'] = float(f1_score(y_true_bin, y_pred, average='macro'))
        metrics['log_loss'] = float(log_loss(y_true_bin, y_prob_pos))
        metrics['brier_score'] = float(brier_score_loss(y_true_bin, y_prob_pos))
        
        # ECE
        prob_true, prob_pred = calibration_curve(y_true_bin, y_prob_pos, n_bins=10)
        # Simple ECE approximation: mean absolute difference weighted by bin size
        # To do it properly we need bin counts
        df = pd.DataFrame({'y_true': y_true_bin, 'y_prob': y_prob_pos})
        df['bin'] = pd.cut(df['y_prob'], bins=np.linspace(0, 1, 11), include_lowest=True)
        bin_groups = df.groupby('bin', observed=True)
        ece = 0
        for _, group in bin_groups:
            if len(group) > 0:
                bin_acc = group['y_true'].mean()
                bin_conf = group['y_prob'].mean()
                ece += (len(group) / len(df)) * np.abs(bin_acc - bin_conf)
        metrics['ece'] = float(ece)
        
    else:
        # Multiclass
        y_pred = np.argmax(y_prob, axis=1)
        # Map y_true to indices
        label_to_idx = {l: i for i, l in enumerate(labels)}
        y_true_idx = np.array([label_to_idx[l] for l in y_true])
        
        metrics['accuracy'] = float(accuracy_score(y_true_idx, y_pred))
        metrics['f1_macro'] = float(f1_score(y_true_idx, y_pred, average='macro'))
        metrics['log_loss'] = float(log_loss(y_true_idx, y_prob))
        
        # Top-label ECE
        confidences = np.max(y_prob, axis=1)
        accuracies = (y_pred == y_true_idx).astype(int)
        
        df = pd.DataFrame({'acc': accuracies, 'conf': confidences})
        df['bin'] = pd.cut(df['conf'], bins=np.linspace(0, 1, 11), include_lowest=True)
        bin_groups = df.groupby('bin', observed=True)
        ece = 0
        for _, group in bin_groups:
            if len(group) > 0:
                bin_acc = group['acc'].mean()
                bin_conf = group['conf'].mean()
                ece += (len(group) / len(df)) * np.abs(bin_acc - bin_conf)
        metrics['ece'] = float(ece)
        
    return metrics

def plot_regression_calibration(y_true, y_pred, title, save_path):
    plt.figure(figsize=(10, 5))
    
    # Scatter plot
    plt.subplot(1, 2, 1)
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.3)
    max_val = max(y_true.max(), y_pred.max())
    min_val = min(y_true.min(), y_pred.min())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    plt.xlabel('True Age')
    plt.ylabel('Predicted Age')
    plt.title(f'{title} - Scatter')
    
    # Bias curve
    plt.subplot(1, 2, 2)
    df = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred})
    df['bin'] = pd.qcut(df['y_pred'], q=10, duplicates='drop')
    bin_stats = df.groupby('bin', observed=True).agg({'y_true': 'mean', 'y_pred': 'mean'})
    
    plt.plot(bin_stats['y_pred'], bin_stats['y_true'], 'o-')
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    plt.xlabel('Mean Predicted Age in Bin')
    plt.ylabel('Mean True Age in Bin')
    plt.title(f'{title} - Bin-wise Bias')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_classification_calibration(y_true, y_prob, title, save_path, labels=None):
    if len(y_prob.shape) == 1 or y_prob.shape[1] == 2:
        # Binary
        if len(y_prob.shape) == 2:
            y_prob_pos = y_prob[:, 1]
        else:
            y_prob_pos = y_prob
            
        if labels is not None:
            y_true_bin = (y_true == labels[1]).astype(int)
        else:
            unique_vals = np.unique(y_true)
            y_true_bin = (y_true == unique_vals[1]).astype(int)
            
        prob_true, prob_pred = calibration_curve(y_true_bin, y_prob_pos, n_bins=10)
        
        plt.figure(figsize=(6, 6))
        plt.plot(prob_pred, prob_true, "s-")
        plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
        plt.xlabel("Mean predicted probability")
        plt.ylabel("Fraction of positives")
        plt.title(f"{title} - Reliability Diagram")
        plt.savefig(save_path)
        plt.close()
    else:
        # Multiclass - Top label
        y_pred = np.argmax(y_prob, axis=1)
        label_to_idx = {l: i for i, l in enumerate(labels)}
        y_true_idx = np.array([label_to_idx[l] for l in y_true])
        
        confidences = np.max(y_prob, axis=1)
        accuracies = (y_pred == y_true_idx).astype(int)
        
        df = pd.DataFrame({'acc': accuracies, 'conf': confidences})
        df['bin'] = pd.cut(df['conf'], bins=np.linspace(0, 1, 11), include_lowest=True)
        bin_stats = df.groupby('bin', observed=True).agg({'acc': 'mean', 'conf': 'mean'})
        
        plt.figure(figsize=(6, 6))
        plt.plot(bin_stats['conf'], bin_stats['acc'], "s-")
        plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
        plt.xlabel("Mean confidence")
        plt.ylabel("Accuracy")
        plt.title(f"{title} - Top-label Reliability Diagram")
        plt.savefig(save_path)
        plt.close()
