# scripts/train_and_compare.py
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Lasso
from xgboost import XGBRegressor

DATA_PATH = os.path.join("data", "processed", "ne_crop_data.csv")
MODELS_DIR = "models"

BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model_xgb.pkl")          # XGBoost (deployed)
PREPROCESS_PATH = os.path.join(MODELS_DIR, "preprocessing.pkl")
STATE_DISTRICT_MAP_PATH = os.path.join(MODELS_DIR, "state_district_map.json")
DISTRICT_SEASON_CROPS_PATH = os.path.join(MODELS_DIR, "district_season_crops.json")
ALGO_REPORT_PATH = os.path.join(MODELS_DIR, "algo_performance.json")
METRICS_CSV_PATH = os.path.join(MODELS_DIR, "algorithms_metrics.csv")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Loading processed NE dataset from:", DATA_PATH)
    df = pd.read_csv(DATA_PATH)

    print("Columns in processed data:", list(df.columns))

    df = df[
        [
            "State_Name",
            "District_Name",
            "Crop_Year",
            "Season",
            "Crop",
            "Area",
            "Production",
            "ProductionPerArea",
            "Avg_Temperature",
            "Total_Rainfall",
        ]
    ]

    # ---------- state–district map ----------
    print("Building state–district map...")
    state_district_map = {}
    for _, row in df.iterrows():
        s = row["State_Name"]
        d = row["District_Name"]
        state_district_map.setdefault(s, set()).add(d)
    state_district_map = {s: sorted(list(districts)) for s, districts in state_district_map.items()}
    with open(STATE_DISTRICT_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(state_district_map, f, ensure_ascii=False, indent=2)
    print("Saved state_district_map.json")

    # ---------- district+season -> crops map ----------
    print("Building (district, season) -> crops map...")
    district_season_crops = {}
    for _, row in df.iterrows():
        d = row["District_Name"]
        season = row["Season"]
        crop = row["Crop"]
        key = f"{d}||{season}"
        district_season_crops.setdefault(key, set()).add(crop)
    # convert sets to lists for JSON
    district_season_crops = {
        key: sorted(list(crops)) for key, crops in district_season_crops.items()
    }
    with open(DISTRICT_SEASON_CROPS_PATH, "w", encoding="utf-8") as f:
        json.dump(district_season_crops, f, ensure_ascii=False, indent=2)
    print("Saved district_season_crops.json")

    # ---------- label encode categorical ----------
    print("Encoding categorical columns...")
    cat_cols = ["District_Name", "Season", "Crop"]
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    # ---------- scale year to [0,1] ----------
    year_min = df["Crop_Year"].min()
    year_max = df["Crop_Year"].max()
    df["Crop_Year_scaled"] = (df["Crop_Year"] - year_min) / (year_max - year_min)

    # ---------- target scaling ----------
    y = df["ProductionPerArea"].values
    y_mean = y.mean()
    y_std = y.std() if y.std() != 0 else 1.0
    y_scaled = (y - y_mean) / y_std

    X = df[["District_Name", "Season", "Crop", "Crop_Year_scaled","Avg_Temperature", "Total_Rainfall"]].values

    print("Splitting train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_scaled, test_size=0.2, random_state=42
    )

    # ---------- define algorithms ----------
    models = {
        "DecisionTree": DecisionTreeRegressor(
            random_state=42,
            max_depth=12,
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=300,
            max_depth=12,
            random_state=42,
            n_jobs=-1,
        ),
        "KNN": KNeighborsRegressor(
            n_neighbors=5,
        ),
        "Lasso": Lasso(
            alpha=0.001,
            max_iter=10000,
            random_state=42,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        ),
    }

    def decode_target(y_s):
        return y_s * y_std + y_mean

    results = {}
    rows_for_csv = []

    print("\nTraining & comparing algorithms (MSE, MAE, RMSE, R2)...\n")

    for name, model in models.items():
        print(f"=== {name} ===")
        model.fit(X_train, y_train)

        y_test_pred = model.predict(X_test)
        y_test_real = decode_target(y_test)
        y_test_pred_real = decode_target(y_test_pred)

        mse = mean_squared_error(y_test_real, y_test_pred_real)
        mae = mean_absolute_error(y_test_real, y_test_pred_real)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test_real, y_test_pred_real)

        results[name] = {
            "mse": float(mse),
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2),
        }

        rows_for_csv.append(
            {
                "Algorithm": name,
                "MSE": mse,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
            }
        )

        print(f"Test MSE : {mse:.4f}")
        print(f"Test MAE : {mae:.4f}")
        print(f"Test RMSE: {rmse:.4f}")
        print(f"Test R²  : {r2:.4f}\n")

    best_name_by_rmse = min(results.items(), key=lambda kv: kv[1]["rmse"])[0]
    print(f"Best by Test RMSE: {best_name_by_rmse}")

    for name in results:
        results[name]["is_best_by_rmse"] = name == best_name_by_rmse

    # ---------- DEPLOYED MODEL: ALWAYS XGBoost ----------
    deployed_model_name = "XGBoost"
    deployed_model = models[deployed_model_name]

    joblib.dump(deployed_model, BEST_MODEL_PATH)

    preprocessing = {
        "encoders": encoders,
        "year_min": year_min,
        "year_max": year_max,
        "y_mean": y_mean,
        "y_std": y_std,
        "deployed_model_name": deployed_model_name,
        "best_by_rmse": best_name_by_rmse,
        "uses_climate_features": True,
    }
    joblib.dump(preprocessing, PREPROCESS_PATH)

    with open(ALGO_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    pd.DataFrame(rows_for_csv).to_csv(METRICS_CSV_PATH, index=False)

    print("\n=== Saved ===")
    print("Deployed model (XGBoost):", BEST_MODEL_PATH)
    print("Preprocessing:", PREPROCESS_PATH)
    print("Algorithms JSON report:", ALGO_REPORT_PATH)
    print("Algorithms CSV metrics:", METRICS_CSV_PATH)
    print("State–district map:", STATE_DISTRICT_MAP_PATH)
    print("District–season–crops map:", DISTRICT_SEASON_CROPS_PATH)


if __name__ == "__main__":
    main()
