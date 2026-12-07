import json
import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load column names and model
with open("model/columns.json", "r") as f:
    data_columns = json.load(f)["data_columns"]

# First 3 columns are total_sqft, bath, bhk; remaining columns are locations
locations = sorted([loc.title() for loc in data_columns[3:]])

with open("model/bangalore_home_prices_model.pickle", "rb") as f:
    model = pickle.load(f)


def estimate_price(location: str, total_sqft: float, bhk: int, bath: int) -> float:
    x = np.zeros(len(data_columns))
    x[0] = total_sqft
    x[1] = bath
    x[2] = bhk

    loc_lower = location.strip().lower()
    if loc_lower in data_columns:
        loc_index = data_columns.index(loc_lower)
        x[loc_index] = 1

    prediction = model.predict([x])[0]
    return round(max(float(prediction), 0.0), 2)


@app.route("/")
def home():
    return render_template("index.html", locations=locations, total_locations=len(locations))


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        total_sqft = float(data["total_sqft"])
        bhk = int(data["bhk"])
        bath = int(data["bath"])
        location = str(data["location"])

        if total_sqft < 300:
            return jsonify({"error": "Total area should be at least 300 sq. ft."}), 400
        if bhk < 1 or bath < 1:
            return jsonify({"error": "BHK and Bathrooms must be at least 1."}), 400

        price = estimate_price(location, total_sqft, bhk, bath)
        price_per_sqft = round((price * 100000) / total_sqft)

        return jsonify({
            "estimated_price": price,
            "price_per_sqft": price_per_sqft
        })

    except (KeyError, ValueError, TypeError):
        return jsonify({"error": "Please enter valid numbers for all fields."}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=False)