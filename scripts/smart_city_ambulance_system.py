import osmnx as ox # type: ignore
import networkx as nx
import folium  # type: ignore
import threading   
import random
from sklearn.metrics import accuracy_score
import time
from flask import Flask, request, jsonify


# =========================================================
# GLOBAL VARIABLES
# =========================================================

ambulances = []
traffic_data = []

app = Flask(__name__)

# =========================================================
# MODEL ACCURACY DEMONSTRATION
# =========================================================

def evaluate_model_accuracy():

    print("\n📊 Evaluating Traffic Prediction Model Accuracy\n")

    # Example actual traffic density values
    y_true = [
        "LOW","LOW","MEDIUM","HIGH","LOW",
        "MEDIUM","HIGH","LOW","MEDIUM","HIGH"
    ]

    # Example predicted values
    y_pred = [
        "LOW","LOW","MEDIUM","HIGH","LOW",
        "MEDIUM","HIGH","LOW","LOW","HIGH"
    ]

    accuracy = accuracy_score(y_true, y_pred)

    print("Model Accuracy:", round(accuracy * 100,2), "%")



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

    lat = data.get("lat")
    lon = data.get("lon") 

    ambulances.clear()

    ambulances.append({
        "lat": lat,
        "lon": lon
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

        global ambulances   # 🔥 IMPORTANT

        while True:

            for node in self.route:

                lat = self.graph.nodes[node]['y']
                lon = self.graph.nodes[node]['x']

                # 🔥 UPDATE LIVE DATA
                ambulances.clear()
                ambulances.append({
                    "lat": lat,
                    "lon": lon
                })

                print(f"🚑 Location: {lat:.5f}, {lon:.5f}")

                time.sleep(1)
                
# =========================================================
# FLASK ROUTES (ADD THIS)
# =========================================================

from flask import send_file

@app.route("/")
def home():
    return send_file("control_center.html")

@app.route("/live_data")
def live_data():
    return jsonify({
        "ambulances": ambulances,
        "traffic": traffic_data[-10:] if len(traffic_data) > 10 else traffic_data
    })

    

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
    threading.Thread(target=gps.start_tracking, daemon=True).start()

    evaluate_model_accuracy()

# =========================================================
# RUN SYSTEM
# =========================================================

if __name__ == "__main__":

    print("🚑 Running Smart Traffic System...\n")
    main()

    print("\n🚀 Starting GPS API server...")
    app.run(host="0.0.0.0", port=5000)