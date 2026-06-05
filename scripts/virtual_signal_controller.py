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