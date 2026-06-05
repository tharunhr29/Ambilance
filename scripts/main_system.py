import cv2
from ultralytics import YOLO
import csv
import time
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import numpy as np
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

                cls = int(box.cls)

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
                cls = int(box.cls)

                if cls == 0:
                    ambulance_detected = True

        total = cars + bikes + buses + trucks

        if total <= 10:
            density = "LOW"
        elif total <= 25:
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

    data = data[data["cars"] != "cars"]

    data["cars"] = pd.to_numeric(data["cars"])
    data["bikes"] = pd.to_numeric(data["bikes"])
    data["buses"] = pd.to_numeric(data["buses"])
    data["trucks"] = pd.to_numeric(data["trucks"])
    data["total"] = pd.to_numeric(data["total"])

    print("Dataset Preview:")
    print(data.head())

    X = data[["cars","bikes","buses","trucks","total"]]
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

def traffic_light_simulation(green_time):

    print("\n🚦 TRAFFIC SIGNAL CYCLE STARTED")

    print("🔴 RED LIGHT")
    time.sleep(5)

    print("🟡 YELLOW LIGHT")
    time.sleep(2)

    print(f"🟢 GREEN LIGHT for {green_time} seconds")
    time.sleep(green_time)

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
            for box in r.boxes:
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

            green_time = 90

        else:

            X = np.array([[cars, bikes, buses, trucks, total]])

            prediction = rf_model.predict(X)[0]

            if prediction == "LOW":
                green_time = 20
            elif prediction == "MEDIUM":
                green_time = 40
            else:
                green_time = 60

            print("Traffic Level:", prediction)
            print("Green Signal Time:", green_time)

        traffic_light_simulation(green_time)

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



import osmnx as ox
import networkx as nx
import folium
import random
import time
from flask import Flask, request, jsonify


# =========================================================
# GLOBAL VARIABLES
# =========================================================

ambulances = []
traffic_data = []

app = Flask(__name__)


# =========================================================
# ROUTE OPTIMIZER
# =========================================================

class RouteOptimizer:

    def __init__(self, city="Mysuru, Karnataka, India"):

        print("🌍 Loading city road network...\n")

        self.graph = ox.graph_from_place(city, network_type="drive")

        print("✅ Road network loaded")
        print("Nodes:", len(self.graph.nodes))
        print("Edges:", len(self.graph.edges))


    def compute_route(self, start_coords, end_coords):

        origin = ox.nearest_nodes(
            self.graph,
            start_coords[1],
            start_coords[0]
        )

        destination = ox.nearest_nodes(
            self.graph,
            end_coords[1],
            end_coords[0]
        )

        route = nx.shortest_path(
            self.graph,
            origin,
            destination,
            weight="length"
        )

        print("✅ Shortest route calculated")

        return route


# =========================================================
# TRAFFIC SIGNAL SYSTEM
# =========================================================

class SignalSystem:

    def __init__(self, graph):
        self.graph = graph


    def generate_signals(self, route):

        signals = []

        for node in route[::5]:

            lat = self.graph.nodes[node]['y']
            lon = self.graph.nodes[node]['x']

            signals.append({
                "lat": lat,
                "lon": lon,
                "state": "GREEN"
            })

        return signals


# =========================================================
# VIRTUAL IOT TRAFFIC SIGNAL CONTROLLER
# =========================================================

class VirtualIoTSignalController:

    def __init__(self, graph):

        self.graph = graph
        self.virtual_signals = []


    def create_virtual_signals(self, route):

        self.virtual_signals = []

        for node in route[::5]:

            lat = self.graph.nodes[node]['y']
            lon = self.graph.nodes[node]['x']

            self.virtual_signals.append({
                "lat": lat,
                "lon": lon,
                "state": "RED"
            })

        print("🚦 Virtual IoT traffic signals created")

        return self.virtual_signals


    def activate_green_corridor(self):

        print("🚦 Activating Virtual IoT Green Corridor")

        for s in self.virtual_signals:

            s["state"] = "GREEN"

            print(f"🟢 Virtual Signal GREEN at ({s['lat']:.5f},{s['lon']:.5f})")


# =========================================================
# TRAFFIC HEATMAP
# =========================================================

def generate_traffic_heatmap(graph):

    heat = []

    nodes = list(graph.nodes)

    for _ in range(200):

        node = random.choice(nodes)

        lat = graph.nodes[node]['y']
        lon = graph.nodes[node]['x']

        density = random.randint(1,10)

        heat.append([lat, lon, density])

    return heat


# =========================================================
# CONTROL CENTER DASHBOARD
# =========================================================

class ControlCenterDashboard:

    def __init__(self, graph):
        self.graph = graph
        self.virtual_signals = []


    def create_map(self, route, signals):

        start = route[0]

        lat = self.graph.nodes[start]['y']
        lon = self.graph.nodes[start]['x']

        m = folium.Map(location=[lat, lon], zoom_start=14)

        route_coords = []

        for node in route:

            lat = self.graph.nodes[node]['y']
            lon = self.graph.nodes[node]['x']

            route_coords.append((lat, lon))


        # ROUTE
        folium.PolyLine(route_coords, color="red", weight=6).add_to(m)


        # TRAFFIC LIGHTS
        for s in signals:

            folium.CircleMarker(
                location=[s["lat"], s["lon"]],
                radius=6,
                color="green",
                fill=True
            ).add_to(m)


        # VIRTUAL IOT SIGNALS
        for s in self.virtual_signals:

            color = "red"

            if s["state"] == "GREEN":
                color = "green"

            folium.CircleMarker(
                location=[s["lat"], s["lon"]],
                radius=10,
                color=color,
                fill=True,
                fill_opacity=0.9
            ).add_to(m)


        # AMBULANCES
        for amb in ambulances:

            folium.Marker(
                location=[amb["lat"], amb["lon"]],
                popup="Ambulance",
                icon=folium.Icon(color="blue", icon="plus")
            ).add_to(m)


        # HEATMAP
        for h in traffic_data:

            folium.CircleMarker(
                location=[h[0],h[1]],
                radius=h[2],
                color="red",
                fill=True,
                fill_opacity=0.4
            ).add_to(m)


        m.save("control_center.html")

        print("📊 Dashboard updated → control_center.html")


# =========================================================
# MOBILE GPS API
# =========================================================

@app.route("/update_location", methods=["POST"])
def update_location():

    data = request.json

    ambulances.append({
        "lat": data["lat"],
        "lon": data["lon"]
    })

    return jsonify({"status":"updated"})


# =========================================================
# SIGNAL CONTROLLER
# =========================================================

class SignalController:

    def __init__(self, graph, route):

        self.graph = graph
        self.route = route


    def activate_green_corridor(self):

        print("🚦 Activating Green Corridor")

        for node in self.route:

            lat = self.graph.nodes[node]['y']
            lon = self.graph.nodes[node]['x']

            print(f"🟢 GREEN SIGNAL at ({lat:.5f},{lon:.5f})")

            time.sleep(0.5)


# =========================================================
# GPS SIMULATOR
# =========================================================

class AmbulanceGPS:

    def __init__(self, graph, route):

        self.graph = graph
        self.route = route


    def start_tracking(self):

        print("🚑 Ambulance GPS Tracking Started")

        for node in self.route:

            lat = self.graph.nodes[node]['y']
            lon = self.graph.nodes[node]['x']

            print(f"🚑 Location: {lat:.5f}, {lon:.5f}")

            time.sleep(1)


# =========================================================
# MAIN SYSTEM
# =========================================================

def main():

    router = RouteOptimizer()

    hospital = (12.2958,76.6394)
    accident = (12.3050,76.6550)

    route = router.compute_route(hospital, accident)

    signals = SignalSystem(router.graph).generate_signals(route)

    virtual_controller = VirtualIoTSignalController(router.graph)

    virtual_signals = virtual_controller.create_virtual_signals(route)

    virtual_controller.activate_green_corridor()

    global traffic_data
    traffic_data = generate_traffic_heatmap(router.graph)

    control_dashboard = ControlCenterDashboard(router.graph)

    control_dashboard.virtual_signals = virtual_signals

    control_dashboard.create_map(route, signals)

    signal_control = SignalController(router.graph, route)
    signal_control.activate_green_corridor()

    gps = AmbulanceGPS(router.graph, route)
    gps.start_tracking()


# =========================================================
# RUN SYSTEM
# =========================================================

if __name__ == "__main__":

    main()

    print("🚀 Starting GPS API server...")

    app.run(port=5000)
import osmnx as ox
import networkx as nx
import folium
import time


# ======================================
# ROUTE OPTIMIZER
# ======================================

class RouteOptimizer:

    def __init__(self, city="Mysuru, Karnataka, India"):

        print("🌍 Loading city road network...\n")

        self.graph = ox.graph_from_place(city, network_type="drive")

        print("✅ Road network loaded")
        print("Nodes:", len(self.graph.nodes))
        print("Edges:", len(self.graph.edges))


    def compute_route(self, start, end):

        origin = ox.nearest_nodes(self.graph, start[1], start[0])
        dest = ox.nearest_nodes(self.graph, end[1], end[0])

        route = nx.shortest_path(self.graph, origin, dest, weight="length")

        print("✅ Shortest route calculated")

        return route


# ======================================
# VIRTUAL SIGNAL CONTROLLER
# ======================================

class VirtualSignalController:

    def __init__(self, graph):

        self.graph = graph
        self.signals = []


    def create_signals(self, route):

        self.signals = []

        for node in route[::5]:

            lat = self.graph.nodes[node]['y']
            lon = self.graph.nodes[node]['x']

            self.signals.append({

                "lat": lat,
                "lon": lon,
                "state": "RED"

            })

        print("🚦 Traffic signals created")

        return self.signals


    def activate_green_corridor(self):

        print("🚦 Activating Green Corridor")

        for s in self.signals:

            s["state"] = "GREEN"

        print("🟢 All route signals turned GREEN")


# ======================================
# DASHBOARD
# ======================================

class Dashboard:

    def __init__(self, graph):

        self.graph = graph


    def create_dashboard(self, route, signals):

        start_node = route[0]

        lat = self.graph.nodes[start_node]['y']
        lon = self.graph.nodes[start_node]['x']

        m = folium.Map(location=[lat, lon], zoom_start=14)

        route_coords = []

        for node in route:

            lat = self.graph.nodes[node]['y']
            lon = self.graph.nodes[node]['x']

            route_coords.append((lat, lon))


        # Ambulance Route
        folium.PolyLine(
            route_coords,
            color="red",
            weight=5
        ).add_to(m)


        # Hospital marker
        folium.Marker(
            route_coords[0],
            popup="Hospital",
            icon=folium.Icon(color="green")
        ).add_to(m)


        # Accident marker
        folium.Marker(
            route_coords[-1],
            popup="Accident Location",
            icon=folium.Icon(color="red")
        ).add_to(m)


        # Traffic signals
        for s in signals:

            color = "red"

            if s["state"] == "GREEN":
                color = "green"

            if s["state"] == "YELLOW":
                color = "orange"


            folium.CircleMarker(
                location=[s["lat"], s["lon"]],
                radius=8,
                color=color,
                fill=True
            ).add_to(m)


        m.save("smart_city_dashboard.html")

        print("📊 Dashboard saved → smart_city_dashboard.html")


# ======================================
# AMBULANCE GPS SIMULATION
# ======================================

class AmbulanceGPS:

    def __init__(self, graph, route):

        self.graph = graph
        self.route = route


    def start_tracking(self):

        print("🚑 Ambulance GPS Tracking Started\n")

        for node in self.route:

            lat = self.graph.nodes[node]['y']
            lon = self.graph.nodes[node]['x']

            print(f"🚑 Ambulance Location: {lat:.5f}, {lon:.5f}")

            time.sleep(0.5)


# ======================================
# MAIN SYSTEM
# ======================================

def main():

    print("🚑 SMART CITY AMBULANCE TRAFFIC MANAGEMENT SYSTEM\n")

    hospital = (12.2958, 76.6394)
    accident = (12.3050, 76.6550)

    router = RouteOptimizer()

    route = router.compute_route(hospital, accident)


    # Create virtual signals
    signal_controller = VirtualSignalController(router.graph)

    signals = signal_controller.create_signals(route)


    # Activate green corridor
    signal_controller.activate_green_corridor()


    # Create dashboard
    dashboard = Dashboard(router.graph)

    dashboard.create_dashboard(route, signals)


    # Simulate ambulance movement
    gps = AmbulanceGPS(router.graph, route)

    gps.start_tracking()


    print("\n✅ System execution completed")


# ======================================
# RUN SYSTEM
# ======================================

if __name__ == "__main__":

    main()

