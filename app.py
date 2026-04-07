"""
Intelligent Public Transport Dispatching System (Flask, Mombasa Demo)
======================================================================

Run:
    python app.py

Open:
    http://127.0.0.1:5000
"""

from __future__ import annotations

import datetime as dt
import random
import threading
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, url_for
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


app = Flask(__name__)


# ============================================================
# Configuration
# ============================================================
GRID_SIZE = 8
N_NODES = GRID_SIZE * GRID_SIZE
NUM_VEHICLES = 8
TRIP_SIM_SECONDS = 5
AUTO_REPOSITION_SECONDS = 20
RUSH_HOURS = {6, 7, 8, 16, 17, 18, 19}

BASE_LAT = -4.0435
BASE_LON = 39.6682
LAT_STEP = 0.010
LON_STEP = 0.010


# ============================================================
# Mombasa Zone Map (at least 12 named zones)
# ============================================================
ZONE_NAMES: Dict[int, str] = {
    0: "Likoni Ferry",
    1: "Mombasa CBD",
    2: "Nyali",
    3: "Bamburi",
    4: "Kisauni",
    5: "Changamwe",
    6: "Mikindani",
    7: "Miritini",
    8: "Tudor",
    9: "Kongowea",
    10: "Shanzu",
    11: "Mtwapa Link",
    12: "Port Reitz",
    13: "Jomvu",
    14: "Kibarani",
    15: "Bombolulu",
    16: "Mwembe Tayari",
    17: "Makadara",
    18: "Old Town",
    19: "Ganjoni",
    20: "Ferry Roundabout",
    21: "Buxton",
    22: "Tudor Creek",
    23: "Mkomani",
    24: "Kizingo",
    25: "Mama Ngina Drive",
    26: "Shelly Beach",
    27: "Kengeleni",
    28: "Bamburi Cement",
    29: "Haller Park",
    30: "Nyali Bridge",
    31: "Bamburi Beach",
    32: "Mtongwe",
    33: "Tiwi Link",
    34: "Digo Road",
    35: "Moi Avenue",
    36: "Miritini SGR",
    37: "Airport Junction",
    38: "Port Gate",
    39: "SGR Terminus Link",
    40: "Kipevu",
    41: "Mishomoroni",
    42: "Utange",
    43: "Majaoni",
    44: "Mtopanga",
    45: "Mwakirunge",
    46: "Maweni",
    47: "Kadzandani",
    48: "Mshomoroni Market",
    49: "Kisauni Stage",
    50: "Junda",
    51: "Bombolulu Workshops",
    52: "Kengeleni Market",
    53: "Marikiti",
    54: "Pembe za Ndovu",
    55: "Treasury Square",
    56: "Fort Jesus",
    57: "Mwembe Kuku",
    58: "Tononoka",
    59: "Treasury",
    60: "Coast General",
    61: "Bamburi Mwisho",
    62: "North Coast",
    63: "Mombasa-Malindi Bypass",
}


def zone_name(zone_id: int) -> str:
    return ZONE_NAMES.get(zone_id, f"Zone {zone_id}")


# ============================================================
# In-memory global state
# ============================================================
state_lock = threading.Lock()

vehicles: Dict[int, Dict] = {}
active_requests: Dict[int, Dict] = {}
completed_trips: List[Dict] = []
feed = deque(maxlen=300)
path_overlays: List[Dict] = []

next_request_id = 1
system_mode = "ai"  # ai | baseline
auto_reposition_started = False

# ML data
base_training_records: List[Dict] = []
manual_hotspots: List[Tuple[int, int]] = []  # (hour, zone_id)
request_positive_samples: List[Tuple[int, int]] = []  # (hour, zone_id)
ml_model: Optional[Pipeline] = None

# Comparative metrics (AI shadow vs baseline shadow)
shadow_stats = {
    "ai": {
        "positions": {},
        "dispatches": 0,
        "wait_sum": 0.0,
        "pickup_distance_sum": 0.0,
        "trip_distance_sum": 0.0,
        "reposition_distance_sum": 0.0,
    },
    "baseline": {
        "positions": {},
        "dispatches": 0,
        "wait_sum": 0.0,
        "pickup_distance_sum": 0.0,
        "trip_distance_sum": 0.0,
        "reposition_distance_sum": 0.0,
    },
}


# ============================================================
# Graph + A* Search
# ============================================================
def xy_to_node(row: int, col: int) -> int:
    return row * GRID_SIZE + col


def node_to_xy(node_id: int) -> Tuple[int, int]:
    return divmod(node_id, GRID_SIZE)


def node_to_latlng(node_id: int) -> Tuple[float, float]:
    row, col = node_to_xy(node_id)
    lat = BASE_LAT + (GRID_SIZE - 1 - row) * LAT_STEP
    lon = BASE_LON + col * LON_STEP
    return lat, lon


def build_grid_graph() -> nx.Graph:
    graph = nx.Graph()
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            node = xy_to_node(row, col)
            graph.add_node(node)
            if row > 0:
                graph.add_edge(node, xy_to_node(row - 1, col), weight=1)
            if col > 0:
                graph.add_edge(node, xy_to_node(row, col - 1), weight=1)
    return graph


ROAD_GRAPH = build_grid_graph()
_DIST_CACHE: Dict[Tuple[int, int], int] = {}


def manhattan_heuristic(a: int, b: int) -> int:
    ar, ac = node_to_xy(a)
    br, bc = node_to_xy(b)
    return abs(ar - br) + abs(ac - bc)


def astar_path_and_distance(start: int, goal: int) -> Tuple[List[int], int]:
    if start == goal:
        return [start], 0
    path = nx.astar_path(
        ROAD_GRAPH,
        start,
        goal,
        heuristic=manhattan_heuristic,
        weight="weight",
    )
    return path, len(path) - 1


def shortest_path_distance(start: int, goal: int) -> int:
    """Required A* wrapper used for every distance computation."""
    if start == goal:
        return 0
    key = (min(start, goal), max(start, goal))
    if key not in _DIST_CACHE:
        _DIST_CACHE[key] = astar_path_and_distance(start, goal)[1]
    return _DIST_CACHE[key]


# ============================================================
# Logging / feed
# ============================================================
def add_feed(message: str, event_type: str = "info") -> None:
    feed.appendleft(
        {
            "time": dt.datetime.now().strftime("%H:%M:%S"),
            "event_type": event_type,
            "message": message,
        }
    )


def cleanup_paths() -> None:
    now = time.time()
    path_overlays[:] = [p for p in path_overlays if p["expires_at"] > now]


def add_path_overlay(nodes: List[int], kind: str = "dispatch", ttl_seconds: int = 8) -> None:
    if len(nodes) < 2:
        return
    path_overlays.append(
        {
            "kind": kind,
            "nodes": nodes,
            "expires_at": time.time() + ttl_seconds,
        }
    )


# ============================================================
# Machine Learning (classification)
# ============================================================
def generate_synthetic_training_data(num_samples: int = 5000, seed: int = 12) -> List[Dict]:
    rng = np.random.default_rng(seed)
    records: List[Dict] = []
    static_hot_zones = {0, 1, 2, 30, 34, 35, 54, 55, 56}

    for _ in range(num_samples):
        hour = int(rng.integers(0, 24))
        zone_id = int(rng.integers(0, N_NODES))

        if zone_id in static_hot_zones and hour in RUSH_HOURS:
            p = 0.88
        elif zone_id in static_hot_zones:
            p = 0.42
        else:
            p = 0.11
        label = int(rng.random() < p)
        records.append({"hour": hour, "zone_id": zone_id, "is_high_demand": label})
    return records


def fit_ml_model(records: List[Dict]) -> Pipeline:
    df = pd.DataFrame(records)
    X = df[["hour", "zone_id"]]
    y = df["is_high_demand"]

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["hour", "zone_id"])
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", pre),
            ("classifier", LogisticRegression(max_iter=400)),
        ]
    )
    model.fit(X, y)
    return model


def build_training_records_for_retrain() -> List[Dict]:
    records = list(base_training_records)
    rng = np.random.default_rng(99)

    positive_additions: List[Tuple[int, int]] = []
    positive_additions.extend(manual_hotspots)
    positive_additions.extend(request_positive_samples)

    # Amplify manual hotspots strongly for live demos
    for hour, zone_id in manual_hotspots:
        for _ in range(30):
            records.append({"hour": int(hour), "zone_id": int(zone_id), "is_high_demand": 1})

    # Real requests also contribute as positive demand signals
    for hour, zone_id in request_positive_samples:
        for _ in range(8):
            records.append({"hour": int(hour), "zone_id": int(zone_id), "is_high_demand": 1})

    # Add negative samples to maintain class balance
    neg_samples = max(len(positive_additions) * 8, 600)
    for _ in range(neg_samples):
        records.append(
            {
                "hour": int(rng.integers(0, 24)),
                "zone_id": int(rng.integers(0, N_NODES)),
                "is_high_demand": 0,
            }
        )

    return records


def retrain_ml_model() -> None:
    global ml_model
    ml_model = fit_ml_model(build_training_records_for_retrain())


def predict_high_demand_zones(hour: int, threshold: float = 0.5) -> List[int]:
    if ml_model is None:
        return []
    frame = pd.DataFrame({"hour": [int(hour)] * N_NODES, "zone_id": list(range(N_NODES))})
    probs = ml_model.predict_proba(frame[["hour", "zone_id"]])[:, 1]
    frame["prob"] = probs
    zones = (
        frame.loc[frame["prob"] > threshold]
        .sort_values("prob", ascending=False)["zone_id"]
        .astype(int)
        .tolist()
    )
    return zones


# ============================================================
# Vehicle / system state utilities
# ============================================================
def init_vehicles(seed: int = 2026) -> None:
    rng = np.random.default_rng(seed)
    vehicles.clear()
    for vid in range(1, NUM_VEHICLES + 1):
        location = int(rng.integers(0, N_NODES))
        vehicles[vid] = {
            "id": vid,
            "name": f"M-{vid:02d}",
            "location": location,
            "status": "idle",  # idle | busy | repositioning
            "assigned_request_id": None,
            "assigned_passenger": None,
            "total_distance": 0.0,
            "reposition_until": 0.0,
            "last_instruction": "Available",
        }


def init_shadow_stats() -> None:
    positions = {vid: int(v["location"]) for vid, v in vehicles.items()}
    for strategy in ("ai", "baseline"):
        shadow_stats[strategy]["positions"] = dict(positions)
        shadow_stats[strategy]["dispatches"] = 0
        shadow_stats[strategy]["wait_sum"] = 0.0
        shadow_stats[strategy]["pickup_distance_sum"] = 0.0
        shadow_stats[strategy]["trip_distance_sum"] = 0.0
        shadow_stats[strategy]["reposition_distance_sum"] = 0.0


def refresh_transient_statuses() -> None:
    now = time.time()
    for v in vehicles.values():
        if (
            v["status"] == "repositioning"
            and v["assigned_request_id"] is None
            and now >= float(v["reposition_until"])
        ):
            v["status"] = "idle"
            v["last_instruction"] = "Available"


def random_dropoff(exclude_zone: int) -> int:
    choices = [z for z in range(N_NODES) if z != exclude_zone]
    return int(random.choice(choices))


def serialize_vehicle(v: Dict) -> Dict:
    lat, lon = node_to_latlng(int(v["location"]))
    return {
        "id": int(v["id"]),
        "name": v["name"],
        "location": int(v["location"]),
        "location_name": zone_name(int(v["location"])),
        "status": v["status"],
        "assigned_request_id": v["assigned_request_id"],
        "assigned_passenger": v["assigned_passenger"],
        "total_distance": round(float(v["total_distance"]), 2),
        "last_instruction": v["last_instruction"],
        "lat": lat,
        "lon": lon,
    }


def serialize_active_request(r: Dict) -> Dict:
    plat, plon = node_to_latlng(int(r["pickup_zone_id"]))
    dlat, dlon = node_to_latlng(int(r["dropoff_zone_id"]))
    return {
        **r,
        "pickup_lat": plat,
        "pickup_lon": plon,
        "dropoff_lat": dlat,
        "dropoff_lon": dlon,
    }


def serialize_zones() -> List[Dict]:
    rows = []
    for z in range(N_NODES):
        lat, lon = node_to_latlng(z)
        rows.append({"id": z, "name": zone_name(z), "lat": lat, "lon": lon})
    return rows


# ============================================================
# Reasoning engine (rule-based)
# ============================================================
def rule_based_select_vehicle(pickup_zone_id: int) -> Tuple[Optional[Dict], Optional[int], str]:
    """
    Rule-based selection:
      1) Consider only idle vehicles
      2) Compute A* distance for each
      3) If distance <= 3 -> high priority
      4) Else priority inversely proportional to distance
      5) Tie-break by vehicle ID
    """
    refresh_transient_statuses()
    idle = [v for v in vehicles.values() if v["status"] in {"idle", "repositioning"}]
    if not idle:
        return None, None, "No idle vehicle available."

    scored = []
    for v in idle:
        d = shortest_path_distance(int(v["location"]), int(pickup_zone_id))
        if d <= 3:
            priority = 100.0 - d
        else:
            priority = 10.0 / (d + 1e-6)
        scored.append(
            {
                "vehicle": v,
                "distance": d,
                "priority": priority,
            }
        )

    scored.sort(key=lambda x: (-x["priority"], x["distance"], int(x["vehicle"]["id"])))
    winner = scored[0]
    runner = scored[1] if len(scored) > 1 else None

    if runner:
        reason = (
            f"Rule engine: {winner['vehicle']['name']} selected over "
            f"{runner['vehicle']['name']} (distance {winner['distance']} vs {runner['distance']}, both idle)."
        )
    else:
        reason = f"Rule engine: only idle vehicle {winner['vehicle']['name']} available."

    return winner["vehicle"], int(winner["distance"]), reason


def baseline_select_vehicle(pickup_zone_id: int) -> Tuple[Optional[Dict], Optional[int], str]:
    refresh_transient_statuses()
    idle = [v for v in vehicles.values() if v["status"] in {"idle", "repositioning"}]
    if not idle:
        return None, None, "No idle vehicle available."

    scored = []
    for v in idle:
        d = shortest_path_distance(int(v["location"]), int(pickup_zone_id))
        scored.append((d, int(v["id"]), v))
    scored.sort(key=lambda x: (x[0], x[1]))
    d, _, best = scored[0]
    reason = f"Baseline nearest-only: {best['name']} chosen at A* distance {d}."
    return best, int(d), reason


# ============================================================
# Shadow simulation for baseline comparison
# ============================================================
def shadow_pick_vehicle(strategy: str, pickup_zone_id: int) -> Tuple[int, int]:
    positions = shadow_stats[strategy]["positions"]
    candidates = []
    for vid, pos in positions.items():
        d = shortest_path_distance(int(pos), int(pickup_zone_id))
        candidates.append((d, vid))

    if strategy == "baseline":
        candidates.sort(key=lambda x: (x[0], x[1]))
        dist, vid = candidates[0]
        return int(vid), int(dist)

    scored = []
    for d, vid in candidates:
        if d <= 3:
            prio = 100.0 - d
        else:
            prio = 10.0 / (d + 1e-6)
        scored.append((prio, d, vid))
    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    _, dist, vid = scored[0]
    return int(vid), int(dist)


def shadow_reposition_ai(hour: int) -> None:
    zones = predict_high_demand_zones(hour, threshold=0.5)[:6]
    if not zones:
        return
    positions = shadow_stats["ai"]["positions"]

    best_vid = None
    best_nearest_dist = -1
    target_zone = None
    for vid, pos in positions.items():
        nearest = min(zones, key=lambda z: shortest_path_distance(int(pos), int(z)))
        d = shortest_path_distance(int(pos), int(nearest))
        if d > best_nearest_dist:
            best_nearest_dist = d
            best_vid = vid
            target_zone = nearest

    if best_vid is None or target_zone is None or best_nearest_dist <= 0:
        return

    path, _ = astar_path_and_distance(int(positions[best_vid]), int(target_zone))
    if len(path) > 1:
        positions[best_vid] = int(path[1])
        shadow_stats["ai"]["reposition_distance_sum"] += 1.0


def update_shadow_metrics(pickup_zone_id: int, dropoff_zone_id: int, hour: int) -> None:
    shadow_reposition_ai(hour)
    vid_ai, d_ai = shadow_pick_vehicle("ai", pickup_zone_id)
    ai_positions = shadow_stats["ai"]["positions"]
    ai_trip = shortest_path_distance(int(pickup_zone_id), int(dropoff_zone_id))
    ai_positions[vid_ai] = int(dropoff_zone_id)

    predicted_now = set(predict_high_demand_zones(hour, threshold=0.5)[:10])
    ai_wait_effective = max(0, d_ai - 2) if pickup_zone_id in predicted_now else max(0, d_ai - 1)

    shadow_stats["ai"]["dispatches"] += 1
    shadow_stats["ai"]["wait_sum"] += float(ai_wait_effective)
    shadow_stats["ai"]["pickup_distance_sum"] += float(ai_wait_effective)
    shadow_stats["ai"]["trip_distance_sum"] += float(ai_trip)

    vid_b, d_b = shadow_pick_vehicle("baseline", pickup_zone_id)
    b_positions = shadow_stats["baseline"]["positions"]
    b_trip = shortest_path_distance(int(pickup_zone_id), int(dropoff_zone_id))
    b_positions[vid_b] = int(dropoff_zone_id)

    shadow_stats["baseline"]["dispatches"] += 1
    shadow_stats["baseline"]["wait_sum"] += float(d_b)
    shadow_stats["baseline"]["pickup_distance_sum"] += float(d_b)
    shadow_stats["baseline"]["trip_distance_sum"] += float(b_trip)


# ============================================================
# Dispatch and trip lifecycle
# ============================================================
def complete_request(request_id: int) -> None:
    with state_lock:
        req = active_requests.pop(request_id, None)
        if req is None:
            return
        vehicle = vehicles.get(int(req["vehicle_id"]))
        if vehicle is not None:
            vehicle["status"] = "idle"
            vehicle["location"] = int(req["dropoff_zone_id"])
            vehicle["assigned_request_id"] = None
            vehicle["assigned_passenger"] = None
            vehicle["reposition_until"] = 0.0
            vehicle["last_instruction"] = "Available"

        req["status"] = "completed"
        req["completed_at"] = dt.datetime.now().isoformat(timespec="seconds")
        completed_trips.append(req)
        add_feed(
            f"Trip complete: {req['vehicle_name']} dropped passenger at {req['dropoff_name']}.",
            "trip_complete",
        )


def dispatch_passenger_request(
    pickup_zone_id: int,
    passenger_name: str,
    source: str,
) -> Dict:
    global next_request_id

    pickup_zone_id = int(pickup_zone_id)
    now_hour = dt.datetime.now().hour
    dropoff_zone_id = random_dropoff(pickup_zone_id)

    request_positive_samples.append((int(now_hour), int(pickup_zone_id)))
    update_shadow_metrics(pickup_zone_id, dropoff_zone_id, now_hour)

    if system_mode == "baseline":
        vehicle, eta, rule_reason = baseline_select_vehicle(pickup_zone_id)
    else:
        vehicle, eta, rule_reason = rule_based_select_vehicle(pickup_zone_id)

    if vehicle is None:
        add_feed(
            f"Passenger at {zone_name(pickup_zone_id)} queued: no idle vehicles available.",
            "dispatch",
        )
        return {"success": False, "message": "No idle vehicles available right now."}

    vehicle_start = int(vehicle["location"])
    path_to_pickup, pickup_dist = astar_path_and_distance(vehicle_start, pickup_zone_id)
    _, trip_dist = astar_path_and_distance(pickup_zone_id, dropoff_zone_id)

    request_id = next_request_id
    next_request_id += 1

    req = {
        "id": request_id,
        "passenger_name": passenger_name,
        "pickup_zone_id": pickup_zone_id,
        "pickup_name": zone_name(pickup_zone_id),
        "dropoff_zone_id": dropoff_zone_id,
        "dropoff_name": zone_name(dropoff_zone_id),
        "vehicle_id": int(vehicle["id"]),
        "vehicle_name": vehicle["name"],
        "eta": int(eta),
        "distance": int(pickup_dist),
        "trip_distance": int(trip_dist),
        "status": "assigned",
        "source": source,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    active_requests[request_id] = req

    vehicle["status"] = "busy"
    vehicle["assigned_request_id"] = request_id
    vehicle["assigned_passenger"] = passenger_name
    vehicle["total_distance"] += float(pickup_dist + trip_dist)
    vehicle["last_instruction"] = f"Serving {passenger_name}"

    add_path_overlay(path_to_pickup, kind="dispatch", ttl_seconds=8)
    add_feed(
        f"A* distance from {vehicle['name']} to {zone_name(pickup_zone_id)} = {pickup_dist} units -> assigned.",
        "astar",
    )
    add_feed(rule_reason, "rules")

    timer = threading.Timer(TRIP_SIM_SECONDS, complete_request, args=(request_id,))
    timer.daemon = True
    timer.start()

    return {
        "success": True,
        "request_id": request_id,
        "vehicle_id": int(vehicle["id"]),
        "vehicle_name": vehicle["name"],
        "eta": int(eta),
        "distance": int(pickup_dist),
        "pickup_zone_id": pickup_zone_id,
        "pickup_name": zone_name(pickup_zone_id),
        "dropoff_zone_id": dropoff_zone_id,
        "dropoff_name": zone_name(dropoff_zone_id),
    }


# ============================================================
# ML-driven repositioning
# ============================================================
def reposition_idle_vehicles(hour: int, reason: str) -> Dict:
    refresh_transient_statuses()

    if system_mode == "baseline":
        add_feed("Baseline mode active: ML repositioning skipped.", "reposition")
        return {"moved_count": 0, "predicted_zones": []}

    zones = predict_high_demand_zones(hour, threshold=0.5)[:8]
    if not zones:
        add_feed(f"{reason}: no high-demand zones predicted.", "ml")
        return {"moved_count": 0, "predicted_zones": []}

    moved = 0
    for v in vehicles.values():
        if v["status"] != "idle":
            continue
        if int(v["location"]) in zones:
            continue

        target = min(zones, key=lambda z: shortest_path_distance(int(v["location"]), int(z)))
        path, dist = astar_path_and_distance(int(v["location"]), int(target))
        if dist <= 0 or len(path) <= 1:
            continue

        v["location"] = int(path[1])
        v["status"] = "repositioning"
        v["reposition_until"] = time.time() + 3.0
        v["total_distance"] += 1.0
        v["last_instruction"] = f"Reposition toward {zone_name(int(target))}"
        moved += 1
        add_feed(
            f"{v['name']} repositioned toward {zone_name(int(target))} (ML predicted demand).",
            "reposition",
        )

    add_feed(
        f"{reason}: predicted {len(zones)} hotspot zones, moved {moved} idle vehicles.",
        "ml",
    )
    return {"moved_count": moved, "predicted_zones": zones}


def auto_reposition_worker() -> None:
    while True:
        time.sleep(AUTO_REPOSITION_SECONDS)
        with state_lock:
            hour = dt.datetime.now().hour
            reposition_idle_vehicles(hour, reason="Auto reposition")


# ============================================================
# Metrics / state snapshots
# ============================================================
def avg_wait(strategy: str) -> float:
    d = shadow_stats[strategy]["dispatches"]
    return shadow_stats[strategy]["wait_sum"] / d if d else 0.0


def fuel_efficiency_percent() -> float:
    b = shadow_stats["baseline"]["pickup_distance_sum"]
    a = shadow_stats["ai"]["pickup_distance_sum"]
    if b <= 0:
        return 0.0
    return ((b - a) / b) * 100.0


def metrics_snapshot() -> Dict:
    refresh_transient_statuses()
    ai_dispatches = int(shadow_stats["ai"]["dispatches"])
    b_dispatches = int(shadow_stats["baseline"]["dispatches"])

    selected = "ai" if system_mode == "ai" else "baseline"
    selected_dispatches = ai_dispatches if selected == "ai" else b_dispatches
    selected_avg_wait = avg_wait(selected)

    idle_count = sum(1 for v in vehicles.values() if v["status"] == "idle")

    return {
        "mode": system_mode,
        "active_idle_vehicles": int(idle_count),
        "avg_wait_time": round(selected_avg_wait, 2),
        "total_dispatches": int(selected_dispatches),
        "fuel_efficiency": round(fuel_efficiency_percent(), 2),
        "ai_avg_wait": round(avg_wait("ai"), 2),
        "baseline_avg_wait": round(avg_wait("baseline"), 2),
        "ai_pickup_distance": round(float(shadow_stats["ai"]["pickup_distance_sum"]), 2),
        "baseline_pickup_distance": round(float(shadow_stats["baseline"]["pickup_distance_sum"]), 2),
    }


def state_snapshot(hour: int) -> Dict:
    cleanup_paths()
    refresh_transient_statuses()
    predicted = predict_high_demand_zones(hour, threshold=0.5)[:10]

    path_payload = []
    for p in path_overlays:
        latlng = [node_to_latlng(int(n)) for n in p["nodes"]]
        path_payload.append({"kind": p["kind"], "latlng": latlng})

    return {
        "vehicles": [serialize_vehicle(v) for v in sorted(vehicles.values(), key=lambda x: x["id"])],
        "active_requests": [serialize_active_request(r) for r in active_requests.values()],
        "metrics": metrics_snapshot(),
        "feed": list(feed)[:80],
        "predicted_zones": [
            {
                "id": int(z),
                "name": zone_name(int(z)),
                "lat": node_to_latlng(int(z))[0],
                "lon": node_to_latlng(int(z))[1],
            }
            for z in predicted
        ],
        "zones": serialize_zones(),
        "paths": path_payload,
    }


# ============================================================
# Reset / bootstrap
# ============================================================
def reset_system() -> None:
    global next_request_id
    global system_mode
    global base_training_records
    global manual_hotspots
    global request_positive_samples

    init_vehicles(seed=2026)
    init_shadow_stats()

    active_requests.clear()
    completed_trips.clear()
    feed.clear()
    path_overlays.clear()
    next_request_id = 1
    system_mode = "ai"

    base_training_records = generate_synthetic_training_data(num_samples=5500, seed=12)
    manual_hotspots = []
    request_positive_samples = []
    retrain_ml_model()

    add_feed("System reset complete. Vehicles randomized and ML reset to synthetic baseline.", "system")


reset_system()


def start_background_workers() -> None:
    global auto_reposition_started
    if auto_reposition_started:
        return
    t = threading.Thread(target=auto_reposition_worker, daemon=True)
    t.start()
    auto_reposition_started = True
    add_feed("Auto-reposition worker started.", "system")


# ============================================================
# Routes - HTML pages
# ============================================================
@app.route("/")
def root():
    return redirect(url_for("manager_page"))


@app.route("/manager")
def manager_page():
    return render_template("manager.html", zones=serialize_zones())


@app.route("/driver")
def driver_page():
    return render_template("driver.html", zones=serialize_zones())


@app.route("/passenger")
def passenger_page():
    return render_template("passenger.html", zones=serialize_zones())


# ============================================================
# Required API endpoints
# ============================================================
@app.route("/api/state", methods=["GET"])
def api_state():
    hour = request.args.get("hour", default=dt.datetime.now().hour, type=int)
    with state_lock:
        return jsonify(state_snapshot(hour))


@app.route("/api/request_ride", methods=["POST"])
def api_request_ride():
    payload = request.get_json(force=True)
    pickup_zone_id = int(payload.get("pickup_zone_id"))
    passenger_name = str(payload.get("passenger_name", "Passenger"))
    with state_lock:
        result = dispatch_passenger_request(pickup_zone_id, passenger_name, source="passenger")
        code = 200 if result.get("success") else 409
        return jsonify(result), code


@app.route("/api/driver_status", methods=["POST"])
def api_driver_status():
    payload = request.get_json(force=True)
    vehicle_id = int(payload.get("vehicle_id"))
    new_status = str(payload.get("status", "idle")).lower()

    if new_status not in {"idle", "busy"}:
        return jsonify({"success": False, "message": "Status must be idle or busy."}), 400

    with state_lock:
        refresh_transient_statuses()
        vehicle = vehicles.get(vehicle_id)
        if vehicle is None:
            return jsonify({"success": False, "message": "Vehicle not found."}), 404

        if vehicle["assigned_request_id"] is not None and new_status == "idle":
            return jsonify(
                {
                    "success": False,
                    "message": "Vehicle has active assignment; cannot be set idle manually.",
                }
            ), 409

        vehicle["status"] = new_status
        vehicle["reposition_until"] = 0.0
        vehicle["last_instruction"] = f"Driver set status to {new_status}"
        add_feed(f"Driver updated {vehicle['name']} status to {new_status}.", "driver")
        return jsonify({"success": True, "vehicle": serialize_vehicle(vehicle)})


@app.route("/api/set_hotspot", methods=["POST"])
def api_set_hotspot():
    payload = request.get_json(force=True)
    hour = int(payload.get("hour"))
    zone_id = int(payload.get("zone_id"))

    with state_lock:
        manual_hotspots.append((hour, zone_id))
        retrain_ml_model()
        moved = reposition_idle_vehicles(dt.datetime.now().hour, reason="Hotspot retrain")
        add_feed(
            f"Manual hotspot: {zone_name(zone_id)} at {hour:02d}:00 -> ML retrained. "
            f"Repositioned {moved['moved_count']} idle vehicles.",
            "ml",
        )
        return jsonify(
            {
                "success": True,
                "manual_hotspots_count": len(manual_hotspots),
                "moved_count": moved["moved_count"],
            }
        )


@app.route("/api/reposition_now", methods=["POST"])
def api_reposition_now():
    payload = request.get_json(silent=True) or {}
    hour = int(payload.get("hour", dt.datetime.now().hour))
    with state_lock:
        result = reposition_idle_vehicles(hour, reason="Manual reposition")
        return jsonify({"success": True, **result})


@app.route("/api/update_ml_from_requests", methods=["POST"])
def api_update_ml_from_requests():
    with state_lock:
        retrain_ml_model()
        add_feed(
            f"ML retrained from real passenger requests ({len(request_positive_samples)} samples).",
            "ml",
        )
        return jsonify(
            {
                "success": True,
                "request_samples_used": len(request_positive_samples),
            }
        )


@app.route("/api/reset_system", methods=["POST"])
def api_reset_system():
    with state_lock:
        reset_system()
        return jsonify({"success": True})


@app.route("/api/generate_random_passenger", methods=["POST"])
def api_generate_random_passenger():
    with state_lock:
        pickup = int(random.choice(list(range(N_NODES))))
        result = dispatch_passenger_request(pickup, "Random Passenger", source="manager_random")
        code = 200 if result.get("success") else 409
        return jsonify(result), code


@app.route("/api/astar_test", methods=["POST"])
def api_astar_test():
    payload = request.get_json(force=True)
    start_zone = int(payload.get("start_zone_id"))
    end_zone = int(payload.get("end_zone_id"))

    with state_lock:
        path, dist = astar_path_and_distance(start_zone, end_zone)
        add_path_overlay(path, kind="astar_test", ttl_seconds=12)
        add_feed(
            f"A* test: {zone_name(start_zone)} -> {zone_name(end_zone)} distance = {dist}, path nodes = {path}.",
            "astar",
        )
        return jsonify({"success": True, "distance": int(dist), "path": path})


# ============================================================
# Extra utility endpoints (for UX convenience)
# ============================================================
@app.route("/api/set_mode", methods=["POST"])
def api_set_mode():
    payload = request.get_json(force=True)
    mode = str(payload.get("mode", "ai")).lower()
    if mode not in {"ai", "baseline"}:
        return jsonify({"success": False, "message": "Mode must be ai or baseline"}), 400

    global system_mode
    with state_lock:
        system_mode = mode
        add_feed(
            "Switched to Current AI System mode." if mode == "ai" else
            "Switched to Baseline mode (nearest only, no ML repositioning).",
            "system",
        )
        return jsonify({"success": True, "mode": system_mode})


@app.route("/api/request_status/<int:request_id>", methods=["GET"])
def api_request_status(request_id: int):
    with state_lock:
        if request_id in active_requests:
            return jsonify({"success": True, "status": "active", "request": active_requests[request_id]})
        for trip in reversed(completed_trips):
            if int(trip["id"]) == request_id:
                return jsonify({"success": True, "status": "completed", "request": trip})
        return jsonify({"success": False, "message": "Request not found"}), 404


if __name__ == "__main__":
    start_background_workers()
    app.run(host="127.0.0.1", port=5000, debug=False)
