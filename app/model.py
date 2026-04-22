# app/model.py
import os
import json
import joblib
import numpy as np
from app.weather import get_weather_data

MODELS_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model_xgb.pkl")
PREPROCESS_PATH = os.path.join(MODELS_DIR, "preprocessing.pkl")
STATE_DISTRICT_MAP_PATH = os.path.join(MODELS_DIR, "state_district_map.json")
DISTRICT_SEASON_CROPS_PATH = os.path.join(MODELS_DIR, "district_season_crops.json")
ALGO_REPORT_PATH = os.path.join(MODELS_DIR, "algo_performance.json")


class CropYieldModel:
    def __init__(self):
        # Load deployed model (XGBoost)
        print("Loading deployed model from:", BEST_MODEL_PATH)
        self.model = joblib.load(BEST_MODEL_PATH)

        # Load preprocessing info
        print("Loading preprocessing from:", PREPROCESS_PATH)
        self.preprocessing = joblib.load(PREPROCESS_PATH)
        self.encoders = self.preprocessing["encoders"]
        self.year_min = self.preprocessing["year_min"]
        self.year_max = self.preprocessing["year_max"]
        self.y_mean = self.preprocessing["y_mean"]
        self.y_std = self.preprocessing["y_std"]
        self.deployed_model_name = self.preprocessing.get("deployed_model_name", "XGBoost")
        self.best_by_rmse = self.preprocessing.get("best_by_rmse", None)

        # Load state–district map
        print("Loading state–district map from:", STATE_DISTRICT_MAP_PATH)
        with open(STATE_DISTRICT_MAP_PATH, encoding="utf-8") as f:
            self.state_district_map = json.load(f)

        # Load district+season -> crops map
        print("Loading district–season–crops map from:", DISTRICT_SEASON_CROPS_PATH)
        with open(DISTRICT_SEASON_CROPS_PATH, encoding="utf-8") as f:
            self.district_season_crops = json.load(f)

        # Load algorithms report
        print("Loading algorithms report from:", ALGO_REPORT_PATH)
        with open(ALGO_REPORT_PATH, encoding="utf-8") as f:
            self.algo_performance = json.load(f)

        # Load district climate dataset
        print("Loading district climate data...")
        climate_path = os.path.join("data", "raw", "ne_district_climate.csv")
        self.climate_df = None
        if os.path.exists(climate_path):
            import pandas as pd
            self.climate_df = pd.read_csv(climate_path)
            self.climate_df["District_Name"] = self.climate_df["District_Name"].str.strip().str.upper()
    # ---------- helper data for frontend ----------

    def get_state_district_map(self):
        return self.state_district_map

    def get_options(self, param):
        if param == "Season":
            return sorted(list(self.encoders["Season"].classes_))
        if param == "Crop":
            return sorted(list(self.encoders["Crop"].classes_))
        return []


    def get_historical_climate(self, district):
        if self.climate_df is None:
            return 25.0, 1500.0
        row=self.climate_df[
            self.climate_df["District_Name"] == district.upper()
        ]

        if row.empty:
            return 25.0, 1500.0
        
        temp = float(row["Avg_Temperature"].values[0])
        rain = float(row["Total_Rainfall"].values[0])

        return temp, rain

    def get_algo_performance(self):
        return {
            "deployed_model_name": self.deployed_model_name,
            "best_by_rmse": self.best_by_rmse,
            "metrics": self.algo_performance,
        }

    # ---------- encoding/decoding helpers ----------

    def _encode_input(self, district, season, crop, year, temperature,rainfall):
        district_le = self.encoders["District_Name"]
        season_le = self.encoders["Season"]
        crop_le = self.encoders["Crop"]

        try:
            district_enc = district_le.transform([district])[0]
        except ValueError:
            raise ValueError(f"Unknown district: {district}")

        try:
            season_enc = season_le.transform([season])[0]
        except ValueError:
            raise ValueError(f"Unknown season: {season}")

        try:
            crop_enc = crop_le.transform([crop])[0]
        except ValueError:
            raise ValueError(f"Unknown crop: {crop}")

        year_scaled = (year - self.year_min) / (self.year_max - self.year_min)
        
       
        X = np.array([[
            district_enc, 
            season_enc, 
            crop_enc, 
            year_scaled, 
            temperature, 
            rainfall
        ]])
        return X

    def _decode_target(self, y_scaled):
        return y_scaled * self.y_std + self.y_mean

    # ---------- prediction methods ----------

    def predict_for_one_crop(self, district, season, crop, year,temperature,rainfall):

        f_temp = temperature
        f_rain = rainfall

        h_temp, h_rain = self.get_historical_climate(district)

        temperature = 0.6 * h_temp + 0.4 * f_temp
        rainfall = 0.75 * h_rain + 0.25 * f_rain

        X = self._encode_input(district, season, crop, year,temperature,rainfall)
        y_scaled = self.model.predict(X)[0]
        y_real = self._decode_target(y_scaled)
        y_real = max(0, y_real)  # Ensure non-negative yield
        return float(y_real)

    def predict_for_all_crops(self, district, season, year,temperature,rainfall):
        # Prefer crops actually grown in this district + season
        key = f"{district}||{season}"
        crops_for_combo = self.district_season_crops.get(key)

        
        if not crops_for_combo:
            return []

        results = []
       
        for crop in crops_for_combo:
            try:
                y = self.predict_for_one_crop(district, season, crop, year,temperature,rainfall)
                results.append([crop,y])
            except ValueError:
                continue  

        results.sort(key=lambda x: x[1], reverse=True)
        return results