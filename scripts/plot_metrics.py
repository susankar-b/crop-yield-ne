# scripts/plot_metrics.py
import os
import json
import numpy as np
import matplotlib.pyplot as plt

MODELS_DIR = "models"
ALGO_REPORT_PATH = os.path.join(MODELS_DIR, "algo_performance.json")
OUT_DIR = os.path.join(MODELS_DIR, "plots")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading algorithms report from:", ALGO_REPORT_PATH)
    with open(ALGO_REPORT_PATH, encoding="utf-8") as f:
        metrics = json.load(f)

    algorithms = list(metrics.keys())
    mse = [metrics[a]["mse"] for a in algorithms]
    mae = [metrics[a]["mae"] for a in algorithms]
    rmse = [metrics[a]["rmse"] for a in algorithms]
    r2 = [metrics[a]["r2"] for a in algorithms]

    x = np.arange(len(algorithms))

    # 1. MSE
    plt.figure()
    plt.bar(x, mse)
    plt.xticks(x, algorithms, rotation=45)
    plt.ylabel("MSE")
    plt.title("Comparison of MSE for Different Algorithms")
    plt.tight_layout()
    mse_path = os.path.join(OUT_DIR, "mse_comparison.png")
    plt.savefig(mse_path)
    print("Saved:", mse_path)

    # 2. MAE
    plt.figure()
    plt.bar(x, mae)
    plt.xticks(x, algorithms, rotation=45)
    plt.ylabel("MAE")
    plt.title("Comparison of MAE for Different Algorithms")
    plt.tight_layout()
    mae_path = os.path.join(OUT_DIR, "mae_comparison.png")
    plt.savefig(mae_path)
    print("Saved:", mae_path)

    # 3. RMSE
    plt.figure()
    plt.bar(x, rmse)
    plt.xticks(x, algorithms, rotation=45)
    plt.ylabel("RMSE")
    plt.title("Comparison of RMSE for Different Algorithms")
    plt.tight_layout()
    rmse_path = os.path.join(OUT_DIR, "rmse_comparison.png")
    plt.savefig(rmse_path)
    print("Saved:", rmse_path)

    # 4. R²
    plt.figure()
    plt.bar(x, r2)
    plt.xticks(x, algorithms, rotation=45)
    plt.ylabel("R² Score")
    plt.title("Comparison of R² for Different Algorithms")
    plt.tight_layout()
    r2_path = os.path.join(OUT_DIR, "r2_comparison.png")
    plt.savefig(r2_path)
    print("Saved:", r2_path)

    print("\nAll plots saved in:", OUT_DIR)


if __name__ == "__main__":
    main()