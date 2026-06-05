from flask import Flask, render_template, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("../traffic_rf_model.pkl")

# -----------------------------------
# Dashboard Page
# -----------------------------------

@app.route("/")
def home():
    return render_template("dashboard.html")


# -----------------------------------
# Traffic Data API
# -----------------------------------

@app.route("/traffic")
def traffic():

    df = pd.read_csv(
    r"C:\Users\tharu\OneDrive\Desktop\ambulance-ai-system\traffic_data.csv",
    on_bad_lines="skip"
)
    last = df.iloc[-1]

    data = {

        "cars": int(last["cars"]),
        "bikes": int(last["bikes"]),
        "buses": int(last["buses"]),
        "trucks": int(last["trucks"]),
        "total": int(last["total"]),
        "density": last["density"],
        "ambulance": bool(last["ambulance"])
    }

    return jsonify(data)


# -----------------------------------
# AI Prediction API
# -----------------------------------

@app.route("/prediction")
def prediction():

    df = pd.read_csv("../traffic_data.csv")

    last = df.iloc[-1]

    X = [[
        last["cars"],
        last["bikes"],
        last["buses"],
        last["trucks"],
        last["total"]
    ]]

    pred = model.predict(X)[0]

    return jsonify({"prediction": pred})


# -----------------------------------
# Start Server
# -----------------------------------

if __name__ == "__main__":

    print("🚦 Smart City Control Dashboard Running")

    app.run(port=5001, debug=True)