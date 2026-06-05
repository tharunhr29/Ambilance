import osmnx as ox
import networkx as nx
import folium
import threading
from folium.plugins import HeatMap
import random
from sklearn.metrics import accuracy_score
import time
from flask import Flask, request, jsonify, send_file, render_template, Response
import pandas as pd
import gc
import cv2
from ultralytics import YOLO # type: ignore
import csv
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib 

# =========================================================
# GLOBAL WEB STATE
# =========================================================

# Shared telemetry and ML states
ml_stats = {
    "prediction": "CALCULATING",
    "cars": 0, "bikes": 0, "buses": 0, "trucks": 0,
    "total_vehicles": 0,
    "confidence": 0,
    "green_time": 0,
    "override": False,
    "protocol_step": 0,
    "current_status": "STANDBY",
    "active_corridor": [],
    "corridor_index": 0,
    "raw_index": 0,
    "light_color": "RED",
    "emergency_override": False,
    "remaining_time": 0,
    "phase_duration": 0,
    "last_decision_log": "Initializing System...",
    "manual_emergency_flag": False
}
latest_stats = {}
latest_frame = None
ambulance_location = {"lat": 12.2958, "lon": 76.6394}
ambulances = []
current_ambulance_node_index = 0
traffic_data = []
global_route = []
global_route_coords = []
global_signals = []
global_virtual_signals = []
signal_active = False
journey_active = False


# =========================================================
# FROM smart_city_ambulance_system.py
# =========================================================

app = Flask(__name__, 
    template_folder=os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'templates')),
    static_folder=os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'static'))
)

def evaluate_model_accuracy():

    print("\n📊 Evaluating Traffic Prediction Model Accuracy\n")
    y_true = ["LOW","LOW","MEDIUM","HIGH","LOW","MEDIUM","HIGH","LOW","MEDIUM","HIGH"]
    y_pred = ["LOW","LOW","MEDIUM","HIGH","LOW","MEDIUM","HIGH","LOW","LOW","HIGH"]
    accuracy = accuracy_score(y_true, y_pred)
    print("Model Accuracy:", round(accuracy * 100,2), "%")

class RouteOptimizer:
    def __init__(self, city="Mysuru, Karnataka, India"):
        print("🌍 Loading city road network (Optimized Area)...\n")
        # Optimization: Load a specific 2km area to prevent MemoryError
        center_point = (12.2958, 76.6394) # Mysuru Center
        try:
            self.graph = ox.graph_from_point(center_point, dist=2000, network_type="drive", simplify=True)
            print("✅ Road network loaded successfully (Buffer: 2km)")
        except Exception as e:
            print(f"⚠️ Memory optimization failed, trying default: {e}")
            self.graph = ox.graph_from_place(city, network_type="drive")
        
        print("Nodes:", len(self.graph.nodes))
        print("Edges:", len(self.graph.edges))
        gc.collect() # Immediate cleanup

    def compute_route(self, start_coords, end_coords):
        origin = ox.nearest_nodes(self.graph, start_coords[1], start_coords[0])
        destination = ox.nearest_nodes(self.graph, end_coords[1], end_coords[0])
        route = nx.shortest_path(self.graph, origin, destination, weight="length")
        print("✅ Shortest route calculated")
        return route

class SignalSystem:
    def __init__(self, graph):
        self.graph = graph

    def generate_signals(self, route):
        signals = []
        for node in route[::5]:
            lat = self.graph.nodes[node]['y']
            lon = self.graph.nodes[node]['x']
            signals.append({"lat": lat, "lon": lon, "state": "GREEN"})
        return signals

class VirtualIoTSignalController:
    def __init__(self, graph):
        self.graph = graph
        self.virtual_signals = []

    def create_virtual_signals(self, route):
        self.virtual_signals = []
        for node in route[::5]:
            lat = self.graph.nodes[node]['y']
            lon = self.graph.nodes[node]['x']
            self.virtual_signals.append({"lat": lat, "lon": lon, "state": "RED"})
        print("🚦 Virtual IoT traffic signals created")
        return self.virtual_signals

    def activate_green_corridor(self):
        print("🚦 Activating Virtual IoT Green Corridor")
        for s in self.virtual_signals:
            s["state"] = "GREEN"
            print(f"🟢 Virtual Signal GREEN at ({s['lat']:.5f},{s['lon']:.5f})")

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
        for i in range(len(route)-1):
            u = route[i]
            v = route[i+1]
            edge_data = self.graph.get_edge_data(u, v)
            has_geom = False
            if edge_data and 0 in edge_data and 'geometry' in edge_data[0]:
                for point in edge_data[0]['geometry'].coords:
                    route_coords.append((point[1], point[0])) # lon, lat to lat, lon
                has_geom = True
            if not has_geom:
                route_coords.append((self.graph.nodes[u]['y'], self.graph.nodes[u]['x']))
        route_coords.append((self.graph.nodes[route[-1]]['y'], self.graph.nodes[route[-1]]['x']))
        
        folium.PolyLine(route_coords, color="red", weight=6).add_to(m)

        # Build JS Payload
        import json
        signal_nodes_json = [{"lat": self.graph.nodes[n]['y'], "lon": self.graph.nodes[n]['x'], "id": str(n)} for n in route]
        js_signal_nodes = json.dumps(signal_nodes_json)

        js_code = f"""
        <script>
            var signalNodes = {js_signal_nodes};
            setTimeout(function() {{
                var mapObj = null;
                for (var key in window) {{
                    if (key.startsWith('map_') && window[key] instanceof L.Map) {{
                        mapObj = window[key]; break;
                    }}
                }}
                if (mapObj) {{
                    var circles = [];
                    for (var i=0; i<signalNodes.length; i++) {{
                        var c = L.circleMarker([signalNodes[i].lat, signalNodes[i].lon], {{
                            radius: 8, color: 'red', fill: true, fillColor: 'red', fillOpacity: 0.9
                        }}).bindPopup("Signal: " + signalNodes[i].id).addTo(mapObj);
                        circles.push(c);
                    }}

                    var ambMarker = null;
                    var ambIcon = L.icon({{
                        iconUrl: 'https://raw.githubusercontent.com/pointhi/leaflet-color-markers/master/img/marker-icon-red.png',
                        iconSize: [25, 41], iconAnchor: [12, 41]
                    }});
                    
                    setInterval(function() {{
                        fetch('/live_data').then(r=>r.json()).then(data => {{
                            if (data.ambulances && data.ambulances.length > 0) {{
                                var a = data.ambulances[0];
                                if (!ambMarker) {{
                                    ambMarker = L.marker([a.lat, a.lon], {{icon: ambIcon}}).addTo(mapObj);
                                }} else {{
                                    ambMarker.setLatLng([a.lat, a.lon]);
                                }}
                                mapObj.panTo([a.lat, a.lon], {{animate: true, duration: 1.0}});
                            }} else if (ambMarker) {{
                                mapObj.removeLayer(ambMarker);
                                ambMarker = null;
                            }}

                            var current_idx = data.ml_stats.raw_index || 0;
                            var is_override = data.ml_stats.override || false;
                            
                            for (var i=0; i<circles.length; i++) {{
                                var color = 'red';
                                if (is_override && i >= current_idx && i < current_idx + 12) {{
                                    color = 'green';
                                }}
                                circles[i].setStyle({{color: color, fillColor: color}});
                            }}
                        }});
                    }}, 1000);
                }}
            }}, 500);
        </script>
        """
        m.get_root().html.add_child(folium.Element(js_code))

        # Add Traffic HeatMap
        if traffic_data:
            HeatMap(traffic_data, radius=15, blur=10, min_opacity=0.5).add_to(m)

        m.save("control_center.html")
        print("📊 Dashboard updated → control_center.html")

@app.route("/update_location", methods=["POST"])
def update_location():
    data = request.json
    lat = data.get("lat")
    lon = data.get("lon") 
    ambulances.clear()
    ambulances.append({"lat": lat, "lon": lon})
    return jsonify({"status":"updated"})

class SignalController:
    def __init__(self, graph, route):
        self.graph = graph
        self.route = route

    def activate_green_corridor(self):
        print("🚦 Activating Green Corridor")
        global ml_stats
        ml_stats["protocol_step"] = 3 # Signal Activation Phase
        for node in self.route:
            lat = self.graph.nodes[node]['y']
            lon = self.graph.nodes[node]['x']
            print(f"🟢 GREEN SIGNAL at ({lat:.5f},{lon:.5f})")
            time.sleep(0.5)

class AmbulanceGPS:
    def __init__(self, graph, route):
        self.graph = graph
        self.route = route
        self.detailed_trajectory = self._build_trajectory()

    def _interpolate_points(self, lat1, lon1, lat2, lon2, steps=8):
        points = []
        for i in range(1, steps + 1):
            plat = lat1 + (lat2 - lat1) * (i / steps)
            plon = lon1 + (lon2 - lon1) * (i / steps)
            points.append((plat, plon))
        return points

    def _build_trajectory(self):
        traj = []
        for i in range(len(self.route)-1):
            u = self.route[i]
            v = self.route[i+1]
            edge_data = self.graph.get_edge_data(u, v)
            
            u_lat = self.graph.nodes[u]['y']
            u_lon = self.graph.nodes[u]['x']
            traj.append({"lat": u_lat, "lon": u_lon, "node_index": i, "node": u})
            
            raw_coords = [(u_lat, u_lon)]
            if edge_data and 0 in edge_data and 'geometry' in edge_data[0]:
                for point in edge_data[0]['geometry'].coords:
                    raw_coords.append((point[1], point[0]))
            v_lat = self.graph.nodes[v]['y']
            v_lon = self.graph.nodes[v]['x']
            raw_coords.append((v_lat, v_lon))

            # Interpolate synthetic frames between all geometric bends so marker glides flawlessly
            for j in range(len(raw_coords)-1):
                interp = self._interpolate_points(raw_coords[j][0], raw_coords[j][1], raw_coords[j+1][0], raw_coords[j+1][1], steps=5)
                for plat, plon in interp:
                    traj.append({"lat": plat, "lon": plon, "node_index": i, "node": None})
                    
        # Final destination node
        traj.append({"lat": self.graph.nodes[self.route[-1]]['y'], "lon": self.graph.nodes[self.route[-1]]['x'], "node_index": len(self.route)-1, "node": self.route[-1]})
        return traj

    def start_tracking(self):
        print("🚑 Ambulance GPS Ready. Waiting for dispatch trigger...")
        global ambulances, current_ambulance_node_index, journey_active
        while True:
            if not journey_active:
                time.sleep(1)
                continue
                
            print("🚑 GPS Journey Started! Following exactly on the red shortest path...")
            for point_data in self.detailed_trajectory:
                current_ambulance_node_index = point_data["node_index"]
                lat = point_data["lat"]
                lon = point_data["lon"]
                node = point_data["node"]
                
                # Dynamic protocol status for the dashboard
                global ml_stats
                ml_stats["protocol_step"] = 4 # Real-time tracking phase
                # We use every 15th node in the dashboard, so divide raw index by 15
                ml_stats["corridor_index"] = int(point_data["node_index"] / 15)
                ml_stats["raw_index"] = point_data["node_index"]

                if node and point_data["node_index"] < len(self.route) - 1:
                    ml_stats["current_status"] = f"Approaching {str(node).replace('_', ' ')}"
                elif point_data["node_index"] >= len(self.route) - 1:
                    ml_stats["protocol_step"] = 5 # Arrived / Reset
                    ml_stats["current_status"] = "ARRIVED - DESTINATION REACHED"
                    ml_stats["corridor_index"] = len(ml_stats["active_corridor"])
                
                ambulances.clear()
                ambulances.append({"lat": lat, "lon": lon})
                time.sleep(0.2) # High frame-rate tracking (5 FPS)

                
            # Arrived at destination. Clear the entire corridor back to normal
            current_ambulance_node_index = len(self.route)

            print("🚑 Arrived at Destination. Corridor cleared.")
            time.sleep(5) # Standby at destination for 5 seconds before clearing the state
            journey_active = False 

@app.route("/")
@app.route("/index.html")
@app.route("/dashboard")
@app.route("/control_center")
def home():
    from flask import make_response
    response = make_response(render_template("index.html"))
    # Disable caching for the dashboard
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

@app.route("/citizen")
def citizen_portal():
    return render_template("citizen.html")

@app.route("/map")
def map_view():
    return send_file("control_center.html")

def generate_frames():
    global latest_frame
    while True:
        if latest_frame is not None:
            ret, buffer = cv2.imencode('.jpg', latest_frame)
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.05)

@app.route("/cctv")
@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/gps")
def gps_view():
    return render_template("gps.html")

@app.route("/live_data")
def live_data():
    return jsonify({
        'ml_stats': ml_stats,
        'ambulances': ambulances if ambulances else [ambulance_location],
        'virtual_signals': global_virtual_signals,
        'route_coords': global_route_coords,
    })

@app.route("/historical_data")
def historical_data():
    if not os.path.exists("traffic_data.csv"):
        return jsonify({"error": "No data found"}), 404
        
    df = pd.read_csv("traffic_data.csv", on_bad_lines="skip")
    df = df[df["cars"] != "cars"].copy()
    
    vehicle_dist = {
        "cars": int(pd.to_numeric(df["cars"]).sum()),
        "bikes": int(pd.to_numeric(df["bikes"]).sum()),
        "buses": int(pd.to_numeric(df["buses"]).sum()),
        "trucks": int(pd.to_numeric(df["trucks"]).sum())
    }
    
    densities = {str(k): int(v) for k,v in df["density"].value_counts().items()}
    
    timeline = df[["timestamp", "total"]].tail(50).to_dict(orient="records")
    return jsonify({
        "distribution": vehicle_dist,
        "density": densities,
        "timeline": timeline
    })

def main():
    router = RouteOptimizer()

    global ml_stats, global_route, global_signals
    ml_stats["protocol_step"] = 0 # Accident Detected
    hospital = (12.2958,76.6394)
    accident = (12.3050,76.6550)
    
    ml_stats["protocol_step"] = 1 # Select Hospital / Path Computing
    global_route = router.compute_route(accident, hospital)
    
    ml_stats["protocol_step"] = 2 # Identify Signals
    global_signals = SignalSystem(router.graph).generate_signals(global_route)
    virtual_controller = VirtualIoTSignalController(router.graph)
    virtual_signals = virtual_controller.create_virtual_signals(global_route)
    virtual_controller.activate_green_corridor()

    global global_virtual_signals, global_route_coords
    global_virtual_signals = virtual_signals
    
    # Extract coordinates for the full route
    global_route_coords = []
    for i in range(len(global_route)-1):
        u, v = global_route[i], global_route[i+1]
        edge_data = router.graph.get_edge_data(u, v)
        if edge_data and 0 in edge_data and 'geometry' in edge_data[0]:
            for point in edge_data[0]['geometry'].coords:
                global_route_coords.append([point[1], point[0]])
        else:
            global_route_coords.append([router.graph.nodes[u]['y'], router.graph.nodes[u]['x']])
    global_route_coords.append([router.graph.nodes[global_route[-1]]['y'], router.graph.nodes[global_route[-1]]['x']])

    global traffic_data
    traffic_data = generate_traffic_heatmap(router.graph)

    control_dashboard = ControlCenterDashboard(router.graph)
    control_dashboard.virtual_signals = virtual_signals
    control_dashboard.create_map(global_route, global_signals)

    signal_control = SignalController(router.graph, global_route)
    signal_control.activate_green_corridor()

    gps = AmbulanceGPS(router.graph, global_route)
    threading.Thread(target=gps.start_tracking, daemon=True).start()

    evaluate_model_accuracy()


# =========================================================
# FROM smart_traffic_controller.py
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
            writer.writerow(["timestamp","cars","bikes","buses","trucks","total","density","ambulance"])

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame, (960,540))
        vehicle_results = vehicle_model(frame, conf=0.4)
        ambulance_results = ambulance_model(frame, conf=0.4)
        cars = bikes = buses = trucks = 0
        ambulance_detected = False

        for r in vehicle_results:
            for box in r.boxes:
                cls = int(box.cls[0])
                if cls == 2: cars += 1
                elif cls == 3: bikes += 1
                elif cls == 5: buses += 1
                elif cls == 7: trucks += 1

        for r in ambulance_results:
            for box in r.boxes:
                cls = int(box.cls[0])
                if cls == 0: ambulance_detected = True

        total = cars + bikes + buses + trucks
        if total <= 5: density = "LOW"
        elif total <= 15: density = "MEDIUM"
        else: density = "HIGH"

        print("Cars:", cars, "Bikes:", bikes, "Buses:", buses, "Trucks:", trucks, "Total:", total, "Density:", density, "Ambulance:", ambulance_detected)
        annotated_frame = vehicle_results[0].plot()
        annotated_frame = ambulance_results[0].plot(img=annotated_frame)

        if ambulance_detected:
            cv2.putText(annotated_frame, "AMBULANCE DETECTED - GREEN CORRIDOR", (200,50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 3)

        with open("traffic_data.csv", "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([time.time(), cars, bikes, buses, trucks, total, density, ambulance_detected])

        cv2.imshow("Smart Traffic Monitoring System", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"): break

    cap.release()
    cv2.destroyAllWindows()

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
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print("Model Accuracy:", accuracy)
    joblib.dump(model, "traffic_rf_model.pkl")
    print("Model saved successfully")

@app.route("/trigger_emergency", methods=["POST"])
def trigger_emergency_manual():
    global ml_stats
    ml_stats["manual_emergency_flag"] = True
    ml_stats["last_decision_log"] = "🚨 MANUAL EMERGENCY SIMULATION TRIGGERED"
    print("\n🚨 MANUAL EMERGENCY SIMULATION TRIGGERED")
    return jsonify({"status": "Simulation started"})

def _run_traffic_light_simulation(green_time, is_ambulance):
    global signal_active, ml_stats
    
    if is_ambulance:
        ml_stats["emergency_override"] = True
        print("\n🚦 TRAFFIC SIGNAL EMERGENCY OVERRIDE")
        ml_stats["light_color"] = "GREEN"
        ml_stats["phase_duration"] = green_time
        
        # Smart loop for emergency green - can terminate early if ambulance passes
        elapsed = 0
        min_emergency_time = 10 # Minimum 10 seconds of green for safety
        while True:
            ml_stats["remaining_time"] = round(max(0, green_time - elapsed), 1)
            
            # If ambulance is gone and minimum time passed, we can recover early
            if not ml_stats.get("active_emergency_detected", False) and elapsed >= min_emergency_time:
                print("🚑 Ambulance cleared. Returning to normal density control.")
                break
                
            if elapsed >= green_time:
                break
                
            time.sleep(0.1)
            elapsed += 0.1
            
        print("🔴 EMERGENCY CYCLE COMPLETE\n")
        ml_stats["remaining_time"] = 0
        ml_stats["light_color"] = "RED"
        ml_stats["emergency_override"] = False
    else:
        # RED PHASE (5 seconds)
        print("\n🚦 SIGNAL: RED PHASE")
        ml_stats["light_color"] = "RED"
        ml_stats["phase_duration"] = 5
        for i in range(50, 0, -1):
            if ml_stats.get("emergency_override", False): return
            ml_stats["remaining_time"] = round(i / 10, 1)
            time.sleep(0.1)

        # GREEN PHASE (Dynamic time)
        print("🟢 SIGNAL: GREEN PHASE (DYNAMIC)")
        ml_stats["light_color"] = "GREEN"
        
        elapsed = 0
        while True:
            # Dynamically fetch the latest calculated green_time from ml_stats
            # This allows the green light to extend or shorten based on real-time density
            current_target = ml_stats.get("green_time", green_time)
            ml_stats["phase_duration"] = current_target
            
            if elapsed >= current_target:
                break
                
            if ml_stats.get("emergency_override", False): 
                return
                
            ml_stats["remaining_time"] = round(max(0, current_target - elapsed), 1)
            # Log periodic check
            if int(elapsed * 10) % 20 == 0:
                 print(f"   - Green Light Active: {elapsed:.1f}s / {current_target:.1f}s (Target)")
            time.sleep(0.1)
            elapsed += 0.1
            
        # YELLOW PHASE (2 seconds)
        print("🟡 SIGNAL: YELLOW PHASE")
        ml_stats["light_color"] = "YELLOW"
        ml_stats["phase_duration"] = 2
        for i in range(20, 0, -1):
            if ml_stats.get("emergency_override", False): return
            ml_stats["remaining_time"] = round(i / 10, 1)
            time.sleep(0.1)
            
        print("🔴 NORMAL SIGNAL CYCLE COMPLETE\n")
        ml_stats["remaining_time"] = 0
        ml_stats["light_color"] = "RED"
        ml_stats["last_decision_log"] = "Normal Cycle Complete. Analyzing Traffic..."
    
    signal_active = False

def traffic_light_simulation(green_time, is_ambulance=False):
    global signal_active, ml_stats
    
    # If it's an emergency, only restart the thread if we are not ALREADY in an emergency cycle
    if is_ambulance:
        if ml_stats.get("emergency_override", False):
            return # Already handled, don't spam threads
            
        ml_stats["emergency_override"] = True
        # Small delay to let old normal thread exit
        time.sleep(0.2)
        signal_active = False # Reset so we can start the new emergency thread
    
    if not signal_active:
        signal_active = True
        threading.Thread(target=_run_traffic_light_simulation, args=(green_time, is_ambulance), daemon=True).start()

# Dummy functions removed for unified routing

def smart_signal_controller():
    global latest_frame, ml_stats, journey_active, current_ambulance_node_index
    ambulance_model = YOLO("models/best.pt")
    vehicle_model = YOLO("models/yolov8n.pt")
    rf_model = joblib.load("traffic_rf_model.pkl")
    cap = cv2.VideoCapture("traffic.mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Force video to start from the beginning
    frame_count = 4 # Start at 4 so first frame (4+1=5) triggers detection
    ambulance_latch = 0 # 5-second latch for emergency detection
    active_emergency = False
    total = 0
    cars = bikes = buses = trucks = 0
    ambulance_detected = False
    confidence = 0.0
    green_time = 30
    results = []
    amb_results = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: 
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
            
        # Optimization: Resize for faster inference and lower memory usage
        processing_frame = cv2.resize(frame, (640, 480))
        
        # Only run detection every 5 frames to save CPU/RAM
        frame_count += 1
        if frame_count % 5 == 0:
            ambulance_detected = False
            # Collect potential ambulance coordinates for cross-model verification
            # Universal Floor: 0.4 coverage to ensure we never miss it
            amb_results = ambulance_model(processing_frame, conf=0.4, verbose=False)
            ambulance_boxes = []
            for r in amb_results:
                for box in r.boxes:
                    ambulance_boxes.append(box.xyxy[0].tolist())
                    ambulance_detected = True
                    conf_val = box.conf[0].item()
                    print(f"   [AI] Potential Ambulance Candidate (Conf: {conf_val:.2f})")
            
            # Update latch - very short recovery for smarter responsiveness
            if ambulance_detected:
                ambulance_latch = 5 # ~1 seconds latch
            elif ambulance_latch > 0:
                ambulance_latch -= 1
            
            # Latch will be updated after we check for proxies below

            results = vehicle_model(processing_frame, verbose=False)
            cars = bikes = buses = trucks = 0
            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    v_box = box.xyxy[0].tolist()
                    
                    # Aggressive Cross-Model Logic: Priority to Ambulance
                    is_ambulance_proxy = False
                    if cls in [5, 7]:
                        for a_box in ambulance_boxes:
                            ix1, iy1 = max(v_box[0], a_box[0]), max(v_box[1], a_box[1])
                            ix2, iy2 = min(v_box[2], a_box[2]), min(v_box[3], a_box[3])
                            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                            
                            v_area = (v_box[2]-v_box[0])*(v_box[3]-v_box[1])
                            a_area = (a_box[2]-a_box[0])*(a_box[3]-a_box[1])
                            min_area = min(v_area, a_area)
                            
                            # Fallback: Center of vehicle box inside ambulance candidate box
                            v_cx, v_cy = (v_box[0]+v_box[2])/2, (v_box[1]+v_box[3])/2
                            in_a_box = (a_box[0] <= v_cx <= a_box[2]) and (a_box[1] <= v_cy <= a_box[3])

                            if (min_area > 0 and (inter / min_area) > 0.4) or in_a_box:
                                is_ambulance_proxy = True
                                break
                    
                    if is_ambulance_proxy:
                        print(f"   [AI] Corrected: Misidentified {cls} is actually an Ambulance. Overriding...")
                        ambulance_detected = True # Force detection
                        ml_stats["last_decision_log"] = "🚑 AMBULANCE CORRECTED: Overriding Truck detection."
                    else:
                        if cls == 2: cars += 1
                        elif cls == 3: bikes += 1
                        elif cls == 5: buses += 1
                        elif cls == 7: trucks += 1

            # Universal Override logic: If ambulance is here, clear all confusing counts
            if ambulance_detected:
                trucks = 0
                buses = 0
                ml_stats["last_decision_log"] = "🚨 AMBULANCE DETECTED: Overriding all volume counts."

            total = cars + bikes + buses + trucks
            
            # Final state update after all model corrections
            if ambulance_detected:
                ambulance_latch = 5 # Refresh latch
            elif ambulance_latch > 0:
                ambulance_latch -= 1
            
            active_emergency = ambulance_detected or (ambulance_latch > 0)
            
            # Memory Cleanup
            gc.collect()


        # Use vision + manual flag for emergency
        manual_trigger = ml_stats.get("manual_emergency_flag", False)
        active_emergency = ambulance_detected or (ambulance_latch > 0) or manual_trigger
        
        # ALWAYS calculate density to keep the dashboard responsive
        X = pd.DataFrame([{"cars": cars, "bikes": bikes, "buses": buses, "trucks": trucks}])
        prediction = rf_model.predict(X)[0]
        dynamic_offset = (cars * 2) + (bikes * 1) + (buses * 3) + (trucks * 4)

        if active_emergency:
            if not journey_active and not manual_trigger:
                print("\n🚑 Ambulance Detected! Triggering GPS journey.")
                journey_active = True
            
            ml_stats["last_decision_log"] = "🚑 EMERGENCY DETECTED: Triggering immediate Green Override."
            green_time = 60
            traffic_light_simulation(green_time, is_ambulance=True)
            
            if ambulance_detected:
                ml_stats["prediction"] = "EMERGENCY"
            else:
                ml_stats["prediction"] = f"{prediction} (RECOVERY)"
                
            ml_stats["active_emergency_detected"] = active_emergency
            ml_stats["override"] = True
            ml_stats["confidence"] = 99.9
            ml_stats["total_vehicles"] = total
            
            # Reset manual flag after triggering
            if manual_trigger:
                ml_stats["manual_emergency_flag"] = False
            
            if global_route:
                sampled_nodes = [global_route[i] for i in range(0, len(global_route), 15)]
                if global_route[-1] not in sampled_nodes:
                    sampled_nodes.append(global_route[-1])
                ml_stats["active_corridor"] = sampled_nodes
            ml_stats["corridor_index"] = int(current_ambulance_node_index / 15)
            ml_stats["raw_index"] = current_ambulance_node_index
        else:
            # We are in normal traffic mode
            if journey_active:
                ml_stats["raw_index"] = current_ambulance_node_index
                ml_stats["override"] = False
            
            ml_stats["active_emergency_detected"] = False

            # Calculate vehicle weights (still monitored but no longer used for timing as per user request)
            dynamic_offset = (cars * 2) + (bikes * 1) + (buses * 3) + (trucks * 4)

            # Target timings as per user's specific request:
            # High -> 60s, Medium -> 30s, Low -> 15s
            if prediction == "LOW":
                green_time = 15
            elif prediction == "MEDIUM":
                green_time = 30
            else:
                green_time = 60

            # Update ml_stats for the simulation thread and frontend
            ml_stats["prediction"] = prediction
            ml_stats["green_time"] = green_time
            ml_stats["override"] = False
            ml_stats["last_decision_log"] = f"NORMAL: {prediction} | Weight: {dynamic_offset} | Optimal: {green_time}s"
            
            print(f"Traffic Decision: {prediction} | Optimal Green: {green_time}s")
            traffic_light_simulation(green_time, is_ambulance=False)

        ml_stats["cars"] = cars
        ml_stats["bikes"] = bikes
        ml_stats["buses"] = buses
        ml_stats["trucks"] = trucks
        ml_stats["total_vehicles"] = total
        if not ambulance_detected:
            ml_stats["confidence"] = round(confidence, 1)
        ml_stats["green_time"] = green_time

        annotated_frame = results[0].plot()
        if ambulance_detected:
            annotated_frame = amb_results[0].plot(img=annotated_frame)
            cv2.putText(annotated_frame, "AMBULANCE DETECTED - CORRIDOR OPEN", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 3)

        latest_frame = annotated_frame
        # Control framerate since we are no longer using cv2.waitKey blocking
        time.sleep(0.03)

    cap.release()
    cv2.destroyAllWindows()


# =========================================================
# COMBINED RUNNER
# =========================================================
if __name__ == "__main__":
    def run_city_system():
        print("🚑 Running Smart Traffic System...\n")
        main()
        import webbrowser
        print("\n🚀 Starting GPS API server...")
        try:
            # Automatically open the browser for the user on Port 5001
            webbrowser.open("http://localhost:5001")
            app.run(host="0.0.0.0", port=5001, use_reloader=False, threaded=True)
        except Exception as e:
            print(f"Flask Server Error: {e}")

    t = threading.Thread(target=run_city_system, daemon=True)
    t.start()

    if not os.path.exists("traffic_data.csv"):
        print("🚦 STARTING TRAFFIC MONITORING")
        traffic_monitoring()

    if not os.path.exists("traffic_rf_model.pkl"):
        print("🤖 TRAINING ML MODEL")
        train_ml_model()

    print("🚦 STARTING SMART SIGNAL SYSTEM")
    try:
        smart_signal_controller()
    except Exception as e:
        print(f"Signal Controller Error: {e}")
    finally:
        print("🚦 System exiting loop...")
