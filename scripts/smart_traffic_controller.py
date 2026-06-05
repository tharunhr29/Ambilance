import cv2  # type: ignore
from ultralytics import YOLO # type: ignore
import csv
import time
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib  # type: ignore
import networkx as nx


# =========================================================
# PART 1 — YOLO TRAFFIC MONITORING + DATASET GENERATION
# =========================================================

def traffic_monitoring():

    ambulance_model = YOLO("models/best.pt")
    vehicle_model = YOLO("models/yolov8n.pt")

    cap = cv2.VideoCapture("traffic.mp4")

    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    file_exists = os.path.isfile("traffic_data.csv")

    with open("traffic_data.csv", "a", newline="") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "cars",
                "bikes",
                "buses",
                "trucks",
                "total",
                "density",
                "ambulance"
            ])

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.resize(frame, (960,540))

        vehicle_results = vehicle_model(frame, conf=0.4)
        ambulance_results = ambulance_model(frame, conf=0.4)

        cars = bikes = buses = trucks = 0
        ambulance_detected = False

        for r in vehicle_results:
            for box in r.boxes:

                cls = int(box.cls[0])

                if cls == 2:
                    cars += 1
                elif cls == 3:
                    bikes += 1
                elif cls == 5:
                    buses += 1
                elif cls == 7:
                    trucks += 1

        for r in ambulance_results:
            for box in r.boxes:
                cls = int(box.cls[0])

                if cls == 0:
                    ambulance_detected = True

        total = cars + bikes + buses + trucks

        if total <= 5:
            density = "LOW"
        elif total <= 15:
            density = "MEDIUM"
        else:
            density = "HIGH"

        print(
            "Cars:", cars,
            "Bikes:", bikes,
            "Buses:", buses,
            "Trucks:", trucks,
            "Total:", total,
            "Density:", density,
            "Ambulance:", ambulance_detected
        )

        annotated_frame = vehicle_results[0].plot()
        annotated_frame = ambulance_results[0].plot(img=annotated_frame)

        if ambulance_detected:
            cv2.putText(
                annotated_frame,
                "AMBULANCE DETECTED - GREEN CORRIDOR",
                (200,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0,0,255),
                3
            )

        with open("traffic_data.csv", "a", newline="") as f:
            writer = csv.writer(f)

            writer.writerow([
                time.time(),
                cars,
                bikes,
                buses,
                trucks,
                total,
                density,
                ambulance_detected
            ])

        cv2.imshow("Smart Traffic Monitoring System", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# =========================================================
# PART 2 — TRAIN RANDOM FOREST MODEL
# =========================================================

def train_ml_model():

    data = pd.read_csv("traffic_data.csv", on_bad_lines="skip")

    data = data[data["cars"] != "cars"].copy()

    data["cars"] = pd.to_numeric(data["cars"])
    data["bikes"] = pd.to_numeric(data["bikes"])
    data["buses"] = pd.to_numeric(data["buses"])
    data["trucks"] = pd.to_numeric(data["trucks"])
    data["total"] = pd.to_numeric(data["total"])

    print("Dataset Preview:")
    print(data.head())

    X = data[["cars","bikes","buses","trucks"]]
    y = data["density"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("Model Accuracy:", accuracy)

    joblib.dump(model, "traffic_rf_model.pkl")
    print("Model saved successfully")


# =========================================================
# PART 3 — TRAFFIC LIGHT SIMULATION
# =========================================================

def traffic_light_simulation(green_time, is_ambulance=False):
    print("\n🚦 TRAFFIC SIGNAL CYCLE STARTED")

    if is_ambulance:
        print("🚑 EMERGENCY VEHICLE DETECTED - IMMEDIATE GREEN")
        print(f"🟢 GREEN LIGHT (EMERGENCY) for {green_time} seconds")
        time.sleep(green_time)
        print("🔴 EMERGENCY CYCLE COMPLETE\n")
    else:
        print("🔴 RED LIGHT (5s)")
        time.sleep(5)

        print(f"🟢 GREEN LIGHT for {green_time} seconds (DYNAMIC DENSITY)")
        time.sleep(green_time)

        print("🟡 YELLOW LIGHT (2s)")
        time.sleep(2)

        print("🔴 SIGNAL CYCLE COMPLETE\n")


# =========================================================
# PART 4 — ROAD NETWORK GRAPH
# =========================================================

def build_city_graph():

    G = nx.Graph()

    intersections = [
        "Hospital",
        "Junction_A",
        "Junction_B",
        "Junction_C",
        "Junction_D",
        "Accident_Location"
    ]

    for node in intersections:
        G.add_node(node)

    G.add_edge("Hospital", "Junction_A", weight=4)
    G.add_edge("Junction_A", "Junction_B", weight=2)
    G.add_edge("Junction_B", "Junction_C", weight=3)
    G.add_edge("Junction_C", "Accident_Location", weight=2)

    G.add_edge("Hospital", "Junction_D", weight=5)
    G.add_edge("Junction_D", "Junction_C", weight=2)

    return G


# =========================================================
# PART 5 — DIJKSTRA ROUTE OPTIMIZATION
# =========================================================

def compute_shortest_route():

    print("\n🚑 Computing fastest ambulance route...\n")

    G = build_city_graph()

    source = "Hospital"
    destination = "Accident_Location"

    route = nx.dijkstra_path(G, source, destination, weight="weight")

    distance = nx.dijkstra_path_length(G, source, destination, weight="weight")

    print("Fastest Route:")
    print(" → ".join(route))

    print("Total Distance:", distance)

    return route


# =========================================================
# PART 6 — GREEN CORRIDOR ACTIVATION
# =========================================================

def activate_green_corridor(route):

    print("\n🚦 Activating Green Corridor\n")

    for intersection in route:
        print("🟢 Green signal activated at:", intersection)
        time.sleep(1)

# =========================================================
# PART 7 — SMART TRAFFIC SIGNAL CONTROLLER
# =========================================================

def smart_signal_controller():

    ambulance_model = YOLO("models/best.pt")
    vehicle_model = YOLO("models/yolov8n.pt")

    rf_model = joblib.load("traffic_rf_model.pkl")

    cap = cv2.VideoCapture("traffic.mp4")

    while cap.isOpened():

        ret, frame = cap.read()
        if not ret:
            break

        ambulance_detected = False

        amb_results = ambulance_model(frame)

        for r in amb_results:
            for _ in r.boxes:
                ambulance_detected = True

        results = vehicle_model(frame)

        cars = bikes = buses = trucks = 0

        for r in results:
            for box in r.boxes:

                cls = int(box.cls[0])

                if cls == 2:
                    cars += 1
                elif cls == 3:
                    bikes += 1
                elif cls == 5:
                    buses += 1
                elif cls == 7:
                    trucks += 1

        total = cars + bikes + buses + trucks

        if ambulance_detected:

            print("\n🚑 Ambulance Detected!")
            route = compute_shortest_route()
            activate_green_corridor(route)
            green_time = 60
            traffic_light_simulation(green_time, is_ambulance=True)

        else:
            # Predict density using the trained Random Forest model
            input_features = pd.DataFrame([[cars, bikes, buses, trucks]], columns=["cars", "bikes", "buses", "trucks"])
            prediction = rf_model.predict(input_features)[0]

            # DYNAMIC DENSITY CALCULATION
            # Weighing vehicles: Cars(2), Bikes(1), Buses(3), Trucks(4)
            dynamic_offset = (cars * 2) + (bikes * 1) + (buses * 3) + (trucks * 4)

            if prediction == "LOW":
                green_time = 15 + dynamic_offset
            elif prediction == "MEDIUM":
                green_time = 30 + dynamic_offset
            else:
                green_time = 45 + dynamic_offset

            print(f"Traffic Level: {prediction}")
            print(f"Dynamic Signal Time: {green_time} seconds")
            traffic_light_simulation(green_time, is_ambulance=False)

        cv2.imshow("Traffic Monitoring", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    
# =========================================================
# MAIN PROGRAM
# =========================================================

if __name__ == "__main__":

    print("🚦 STARTING TRAFFIC MONITORING")
    traffic_monitoring()

    print("🤖 TRAINING ML MODEL")
    train_ml_model()

    print("🚦 STARTING SMART SIGNAL SYSTEM")
    smart_signal_controller()