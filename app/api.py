# app/api.py
from flask import Flask, render_template, jsonify, request

from app.model import CropYieldModel
from app.weather import get_weather_data

# Tell Flask where to find static and template folders
app = Flask(__name__, static_folder="static", template_folder="templates")

# Load our ML model wrapper
model = CropYieldModel()


@app.route("/")
def index():
    # We'll create index.html later
    return render_template("index.html")


@app.route("/stateDistrictMap")
def state_district_map():
    return jsonify({"result": model.get_state_district_map()})


@app.route("/options")
def options():
    param = request.args.get("param")
    result = model.get_options(param)
    return jsonify({"result": result})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    district = data.get("district")
    season = data.get("season")
    year = data.get("year")
    crop = data.get("crop")

    # basic input validation
    if not district:
        return jsonify({"error": "District is required"}), 400
    if not season:
        return jsonify({"error": "Season is required"}), 400
    if not year:
        return jsonify({"error": "Year is required"}), 400

    try:
        year = int(year)
    except ValueError:
        return jsonify({"error": "Year must be an integer"}), 400
    

    # fetch weather from API
    try:
        temperature, rainfall = get_weather_data(district)
    except Exception as e:
        print("Error fetching weather data:", e)
        temperature, rainfall = 25.0, 2000.0

    if temperature is None:
        temperature = 25.0
    if rainfall is None:
        rainfall = 2000.0

    print("Weather data:", temperature, rainfall)

    # If crop is given -> predict only for that crop
    if crop:
        try:
            y = model.predict_for_one_crop(district, season, crop, year,temperature,rainfall)
            return jsonify({
                "temperature": temperature,
                "rainfall": rainfall,
                "result": [[crop, y]]
                })
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
    else:
        # No crop specified -> predict for all crops
        try:
            results = model.predict_for_all_crops(district, season, year,temperature,rainfall)
            return jsonify({
                "temperature": temperature,
                "rainfall": rainfall,
                "result": results})
        except ValueError as e:
            return jsonify({"error": str(e)}), 400


@app.route("/algoperformance")
def algo_performance():
    return jsonify(model.get_algo_performance())


if __name__ == "__main__":
    # debug=True for development
    app.run(debug=True)