import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

def plot_grid(experiment_dir, predictions_path, split_json_path, output_png_path):
    print(f"Loading predictions from: {predictions_path}")
    data = np.load(predictions_path)
    y_true = data[:, 0]
    y_pred = data[:, 1]
    
    print(f"Loading split metadata from: {split_json_path}")
    with open(split_json_path, "r") as f:
        split_info = json.load(f)
    test_ids = split_info["splits"]["test"]
    sample_metadata = split_info["sample_metadata"]
    
    # Create DataFrame
    df = pd.DataFrame({
        "SampleID": test_ids,
        "TrueAge": y_true,
        "PredAge": y_pred
    })
    df["Class"] = df["SampleID"].map(lambda x: sample_metadata[x]["Class"])
    
    # Translation mapping
    class_map = {
        "HC": "Здоровые",
        "CVD": "Сердечно-сосудистые",
        "ISD": "Инфекционные/Иммунные",
        "MBD": "Метаболические",
        "MSD": "Опорно-двигательные",
        "NDD": "Нейродегенеративные",
        "PGS": "Прогерия/Старение",
        "RSD": "Дыхательные"
    }
    
    df["ClassRU"] = df["Class"].map(lambda x: class_map.get(x, x))
    
    # Generate a single grid plot with all classes
    num_classes = len([c for c in class_map.keys() if not df[df["Class"] == c].empty])
    cols = 3
    rows = (num_classes + cols - 1) // cols
    
    plt.figure(figsize=(cols * 6, rows * 5))
    
    for i, (cls_name, cls_ru) in enumerate(class_map.items()):
        df_cls = df[df["Class"] == cls_name]
        if df_cls.empty:
            continue
            
        plt.subplot(rows, cols, i + 1)
        sns.scatterplot(data=df_cls, x="TrueAge", y="PredAge", color="skyblue", alpha=0.6, s=30)
        plt.plot([0, 100], [0, 100], "r--", alpha=0.8)
        
        mse = ((df_cls["TrueAge"] - df_cls["PredAge"])**2).mean()
        pearson = df_cls["TrueAge"].corr(df_cls["PredAge"])
        
        plt.title(f"{cls_ru}\n(MSE: {mse:.1f}, R: {pearson:.3f})", fontsize=14, fontweight='bold')
        plt.xlabel("Реальный возраст")
        plt.ylabel("Предсказано")
        plt.grid(True, alpha=0.2)

    plt.tight_layout()
    output_png_path = Path(output_png_path)
    output_png_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png_path, dpi=300, bbox_inches="tight")
    print(f"Grid plot successfully saved to: {output_png_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", required=True, help="Path to experiment directory.")
    parser.add_argument("--predictions-path", default=None, help="Explicit path to npy predictions.")
    parser.add_argument("--split-json", default="/workspace/data/computage_bench/gnn_benchmark_split.json")
    parser.add_argument("--output-png", default=None, help="Explicit output PNG path.")
    args = parser.parse_args()
    
    exp_dir = Path(args.experiment_dir)
    
    # Try to find predictions npy file
    if args.predictions_path:
        pred_path = Path(args.predictions_path)
    else:
        # Search for *predictions.npy inside experiment_dir / "benchmark_eval" / "metrics"
        metrics_dir = exp_dir / "benchmark_eval" / "metrics"
        matches = list(metrics_dir.glob("*_predictions.npy"))
        if not matches:
            raise FileNotFoundError(f"No predictions file found in {metrics_dir}. Run evaluation on benchmark split first!")
        pred_path = matches[0]
        
    if args.output_png:
        out_png = Path(args.output_png)
    else:
        out_png = exp_dir / "benchmark_eval" / "all_classes_grid.png"
        
    plot_grid(exp_dir, pred_path, args.split_json, out_png)

if __name__ == "__main__":
    main()
