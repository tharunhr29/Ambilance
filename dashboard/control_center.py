from flask import Flask, render_template, jsonify
import pandas as pd
import joblib
import os

app = Flask(__name__)

BASE_PATH = r"C:\Users\tharu\OneDrive\Desktop\ambulance-ai-system"

CSV_PATH = os.path.join(BASE_PATH, "traffic_data.csv")
MODEL_PATH = os.path.join(BASE_PATH, "traffic_rf_model.pkl")

model = joblib.load(MODEL_PATH)


# --------------------------------
# Dashboard page
# --------------------------------

@app.route("/")
def dashboard():
    return render_template("dashboard.html")


# --------------------------------
# Traffic Data API
# --------------------------------

@app.route("/traffic")
def traffic():

    df = pd.read_csv(CSV_PATH, on_bad_lines="skip")

    if df.empty:
        return jsonify({
            "cars": 0,
            "bikes": 0,
            "buses": 0,
            "trucks": 0,
            "density": "LOW",
            "ambulance": False
        })

    last = df.iloc[-1]

    return jsonify({

        "cars": int(last.get("cars", 0)),
        "bikes": int(last.get("bikes", 0)),
        "buses": int(last.get("buses", 0)),
        "trucks": int(last.get("trucks", 0)),
        "density": str(last.get("density", "LOW")),
        "ambulance": bool(last.get("ambulance", False))
    })


# --------------------------------
# AI Prediction API
# --------------------------------

@app.route("/prediction")
def prediction():

    df = pd.read_csv(CSV_PATH, on_bad_lines="skip")

    last = df.iloc[-1]

    cars = int(last.get("cars",0))
    bikes = int(last.get("bikes",0))
    buses = int(last.get("buses",0))
    trucks = int(last.get("trucks",0))
    total = int(last.get("total",cars+bikes+buses+trucks))

    X = pd.DataFrame([{
        "cars": cars,
        "bikes": bikes,
        "buses": buses,
        "trucks": trucks,
        "total": total
    }])

    pred = model.predict(X)[0]

    return jsonify({"prediction": str(pred)})
if __name__ == "__main__":

    print("🚦 Smart City Control Center Running")

    app.run(port=5001)