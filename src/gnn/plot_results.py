import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def plot_results():
    # Paths
    train_eval_dir = Path("/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833")
    bench_eval_dir = train_eval_dir / "benchmark_eval"
    
    train_split_json = Path("/workspace/data/computage_bench/computage_train_stratified_split.json")
    bench_split_json = Path("/workspace/data/computage_bench/gnn_benchmark_split.json")
    
    # Load train test predictions
    train_preds_path = train_eval_dir / "metrics" / "gnn_age_predictions.npy"
    train_data = np.load(train_preds_path)
    y_true_train = train_data[:, 0]
    y_pred_train = train_data[:, 1]
    
    with open(train_split_json, "r") as f:
        train_split_info = json.load(f)
    train_test_ids = train_split_info["splits"]["test"]
    train_metadata = train_split_info["sample_metadata"]
    
    # Load bench predictions
    bench_preds_path = bench_eval_dir / "metrics" / "gnn_age_predictions.npy"
    bench_data = np.load(bench_preds_path)
    y_true_bench = bench_data[:, 0]
    y_pred_bench = bench_data[:, 1]
    
    with open(bench_split_json, "r") as f:
        bench_split_info = json.load(f)
    bench_test_ids = bench_split_info["splits"]["test"]
    bench_metadata = bench_split_info["sample_metadata"]
    
    # Prepare DataFrames
    df_train = pd.DataFrame({
        "SampleID": train_test_ids,
        "TrueAge": y_true_train,
        "PredAge": y_pred_train,
        "Source": "TrainTest"
    })
    df_train["AgeBin"] = df_train["SampleID"].map(lambda x: train_metadata[x]["AgeBin"])
    df_train["Class"] = df_train["SampleID"].map(lambda x: train_metadata[x]["Class"])
    
    df_bench = pd.DataFrame({
        "SampleID": bench_test_ids,
        "TrueAge": y_true_bench,
        "PredAge": y_pred_bench,
        "Source": "Benchmark"
    })
    df_bench["AgeBin"] = df_bench["SampleID"].map(lambda x: bench_metadata[x]["AgeBin"])
    df_bench["Class"] = df_bench["SampleID"].map(lambda x: bench_metadata[x]["Class"])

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
    df_bench["ClassRU"] = df_bench["Class"].map(lambda x: class_map.get(x, x))
    
    # Plotting
    plt.figure(figsize=(20, 10))
    
    # Plot 1: Train Test grouped by AgeBin
    plt.subplot(1, 2, 1)
    # Sort AgeBin for better legend
    age_bins = sorted(df_train["AgeBin"].unique(), key=lambda x: int(x.split("-")[0]) if "-" in x else 0)
    sns.scatterplot(data=df_train, x="TrueAge", y="PredAge", hue="AgeBin", hue_order=age_bins, palette="viridis", alpha=0.6)
    plt.plot([0, 100], [0, 100], "r--", label="Идеал")
    plt.title("Обучающая выборка (Тестовый сплит) - Группировка по возрасту")
    plt.xlabel("Реальный возраст")
    plt.ylabel("Предсказанный возраст")
    plt.grid(True, alpha=0.3)
    plt.legend(title="Возрастная группа", bbox_to_anchor=(1.05, 1), loc="upper left")
    
    # Plot 2: Benchmark grouped by Class
    plt.subplot(1, 2, 2)
    # Sort classes to have HC first or just use alphabetical
    classes_ru = sorted(df_bench["ClassRU"].unique())
    if "Здоровые" in classes_ru:
        classes_ru.remove("Здоровые")
        classes_ru = ["Здоровые"] + classes_ru

    sns.scatterplot(data=df_bench, x="TrueAge", y="PredAge", hue="ClassRU", hue_order=classes_ru, palette="tab10", alpha=0.6)
    plt.plot([0, 100], [0, 100], "r--", label="Идеал")
    plt.title("Бенчмарк - Группировка по заболеваниям")
    plt.xlabel("Реальный возраст")
    plt.ylabel("Предсказанный возраст")
    plt.grid(True, alpha=0.3)
    plt.legend(title="Тип заболевания", bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.tight_layout()
    output_path = train_eval_dir / "benchmark_eval" / "evaluation_plots.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Plots saved to {output_path}")
    
    plt.tight_layout()
    output_path = train_eval_dir / "benchmark_eval" / "evaluation_plots.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Plots saved to {output_path}")

    # Generate individual plots for each benchmark class
    individual_plots_dir = train_eval_dir / "benchmark_eval" / "individual_classes"
    individual_plots_dir.mkdir(parents=True, exist_ok=True)
    
    for cls_name, cls_ru in class_map.items():
        df_cls = df_bench[df_bench["Class"] == cls_name]
        if df_cls.empty:
            continue
            
        plt.figure(figsize=(10, 8))
        sns.scatterplot(data=df_cls, x="TrueAge", y="PredAge", color="skyblue", alpha=0.7)
        plt.plot([0, 100], [0, 100], "r--", label="Идеал")
        
        # Calculate metrics for this class
        mse = ((df_cls["TrueAge"] - df_cls["PredAge"])**2).mean()
        mae = (df_cls["TrueAge"] - df_cls["PredAge"]).abs().mean()
        
        plt.title(f"Бенчмарк: {cls_ru}\n(MSE: {mse:.2f}, MAE: {mae:.2f})", fontsize=14)
        plt.xlabel("Реальный возраст")
        plt.ylabel("Предсказанный возраст")
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        cls_filename = f"{cls_name}_{cls_ru.replace('/', '_')}.png"
        plt.savefig(individual_plots_dir / cls_filename, dpi=300, bbox_inches="tight")
        plt.close()
    
    print(f"Individual class plots saved to {individual_plots_dir}")

    # Generate a single grid plot with all classes
    num_classes = len([c for c in class_map.keys() if not df_bench[df_bench["Class"] == c].empty])
    cols = 3
    rows = (num_classes + cols - 1) // cols
    
    plt.figure(figsize=(cols * 6, rows * 5))
    
    for i, (cls_name, cls_ru) in enumerate(class_map.items()):
        df_cls = df_bench[df_bench["Class"] == cls_name]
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
    grid_output_path = train_eval_dir / "benchmark_eval" / "all_classes_grid.png"
    plt.savefig(grid_output_path, dpi=300, bbox_inches="tight")
    print(f"Grid plot saved to {grid_output_path}")

if __name__ == "__main__":
    plot_results()
