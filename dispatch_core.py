"""Core logic for an intelligent public transport dispatch system.

This module powers:
- Search with A* on a 10x10 city grid.
- Rule-based reasoning for vehicle assignment.
- ML-based high-demand prediction for proactive repositioning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


GRID_SIZE = 10
N_NODES = GRID_SIZE * GRID_SIZE
RUSH_HOURS = {7, 8, 9, 17, 18, 19}
CENTRAL_ZONES = {44, 45, 46, 54, 55, 56}
MID_RING_ZONES = {34, 35, 36, 43, 47, 53, 57, 64, 65, 66}

_ASTAR_CACHE: Dict[Tuple[int, int, int], int] = {}


def node_to_xy(node_id: int, grid_size: int = GRID_SIZE) -> Tuple[int, int]:
    return divmod(node_id, grid_size)


def xy_to_node(x: int, y: int, grid_size: int = GRID_SIZE) -> int:
    return x * grid_size + y


def create_city_graph(grid_size: int = GRID_SIZE) -> nx.Graph:
    graph = nx.Graph()
    for x in range(grid_size):
        for y in range(grid_size):
            node = xy_to_node(x, y, grid_size)
            graph.add_node(node)
            if x > 0:
                graph.add_edge(node, xy_to_node(x - 1, y, grid_size), weight=1)
            if y > 0:
                graph.add_edge(node, xy_to_node(x, y - 1, grid_size), weight=1)
    return graph


def generate_demand_data(num_samples: int = 8000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hours = rng.integers(0, 24, size=num_samples)
    zones = rng.integers(0, N_NODES, size=num_samples)

    labels: List[int] = []
    for hour, zone in zip(hours, zones):
        if zone in CENTRAL_ZONES and hour in RUSH_HOURS:
            p_high = 0.90
        elif zone in MID_RING_ZONES and hour in RUSH_HOURS:
            p_high = 0.70
        elif zone in CENTRAL_ZONES:
            p_high = 0.42
        else:
            p_high = 0.10
        labels.append(int(rng.random() < p_high))

    return pd.DataFrame(
        {
            "hour": hours.astype(int),
            "zone_id": zones.astype(int),
            "is_high_demand": np.array(labels, dtype=int),
        }
    )


def train_demand_model(seed: int = 11) -> Tuple[Pipeline, Dict[str, str]]:
    demand_df = generate_demand_data()
    X = demand_df[["hour", "zone_id"]]
    y = demand_df["is_high_demand"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                ["hour", "zone_id"],
            )
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=400)),
        ]
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics = {
        "accuracy": f"{accuracy_score(y_test, pred):.4f}",
        "classification_report": classification_report(y_test, pred),
    }
    return model, metrics


def predict_high_demand_zones(
    current_hour: int,
    model: Pipeline,
    threshold: float = 0.60,
    top_k: int = 18,
) -> List[int]:
    frame = pd.DataFrame(
        {"hour": [int(current_hour)] * N_NODES, "zone_id": list(range(N_NODES))}
    )
    frame["prob"] = model.predict_proba(frame[["hour", "zone_id"]])[:, 1]
    zones = (
        frame.loc[frame["prob"] >= threshold]
        .sort_values("prob", ascending=False)["zone_id"]
        .astype(int)
        .tolist()
    )
    return zones[:top_k]


def manhattan_heuristic(a: int, b: int) -> int:
    ax, ay = node_to_xy(a)
    bx, by = node_to_xy(b)
    return abs(ax - bx) + abs(ay - by)


def astar_distance(graph: nx.Graph, start: int, goal: int) -> int:
    if start == goal:
        return 0
    key = (id(graph), min(start, goal), max(start, goal))
    if key not in _ASTAR_CACHE:
        path = nx.astar_path(
            graph, start, goal, heuristic=manhattan_heuristic, weight="weight"
        )
        _ASTAR_CACHE[key] = len(path) - 1
    return _ASTAR_CACHE[key]


def _vehicle_get(vehicle, key: str):
    if isinstance(vehicle, dict):
        return vehicle[key]
    return getattr(vehicle, key)


def select_vehicle(
    passenger_loc: int,
    available_vehicles: Sequence,
    graph: nx.Graph,
    predicted_high_demand_zones: Optional[Sequence[int]] = None,
    rng: Optional[np.random.Generator] = None,
) -> Optional[int]:
    idle = [v for v in available_vehicles if _vehicle_get(v, "status") == "idle"]
    if not idle:
        return None
    if rng is None:
        rng = np.random.default_rng(0)

    hot_set = set(predicted_high_demand_zones or [])

    best_id: Optional[int] = None
    best_score = -math.inf
    for vehicle in idle:
        vid = int(_vehicle_get(vehicle, "id"))
        vloc = int(_vehicle_get(vehicle, "location"))
        distance = astar_distance(graph, vloc, passenger_loc)

        # Primary rules: short pickups get strong priority.
        if distance <= 5:
            score = 10 - distance
        else:
            score = 5.0 / (distance + 1e-6)

        # Context rules: keep hotspot coverage while still serving demand.
        if hot_set:
            nearest_hotspot = min(astar_distance(graph, vloc, z) for z in hot_set)
            if passenger_loc in hot_set:
                score += max(0, 2 - nearest_hotspot) * 0.20
            else:
                score -= max(0, 2 - nearest_hotspot) * 0.15

        score += float(rng.uniform(0, 1e-6))

        if score > best_score:
            best_score = score
            best_id = vid

    return best_id


def select_nearest_vehicle(
    passenger_loc: int,
    available_vehicles: Sequence,
    graph: nx.Graph,
) -> Optional[int]:
    idle = [v for v in available_vehicles if _vehicle_get(v, "status") == "idle"]
    if not idle:
        return None
    chosen = min(idle, key=lambda v: astar_distance(graph, _vehicle_get(v, "location"), passenger_loc))
    return int(_vehicle_get(chosen, "id"))


@dataclass
class Vehicle:
    id: int
    location: int
    status: str = "idle"
    total_distance: float = 0.0
    completed_trips: int = 0
    current_request_id: Optional[int] = None


@dataclass
class PassengerRequest:
    request_id: int
    passenger_id: str
    pickup_location: int
    dropoff_location: int
    timestamp: int
    status: str = "pending"
    assigned_vehicle_id: Optional[int] = None
    waiting_distance: float = 0.0
    trip_distance: float = 0.0


@dataclass
class ScenarioRequest:
    pickup_location: int
    dropoff_location: int
    timestamp: int


def generate_scenario_requests(num_requests: int = 140, seed: int = 123) -> List[ScenarioRequest]:
    rng = np.random.default_rng(seed)
    high_pool = np.array(sorted(CENTRAL_ZONES | MID_RING_ZONES))
    scenario: List[ScenarioRequest] = []

    for _ in range(num_requests):
        if rng.random() < 0.68:
            hour = int(rng.choice(sorted(list(RUSH_HOURS))))
        else:
            hour = int(rng.integers(0, 24))

        if hour in RUSH_HOURS and rng.random() < 0.74:
            pickup = int(rng.choice(high_pool))
        else:
            pickup = int(rng.integers(0, N_NODES))
        dropoff = int(rng.integers(0, N_NODES))
        scenario.append(ScenarioRequest(pickup, dropoff, hour))

    return scenario


def initialize_vehicle_locations(num_vehicles: int = 10, seed: int = 999) -> List[int]:
    rng = np.random.default_rng(seed)
    return [int(x) for x in rng.integers(0, N_NODES, size=num_vehicles)]


def reposition_idle_vehicles(
    graph: nx.Graph,
    vehicles: List[Vehicle],
    high_demand_zones: Sequence[int],
    max_step: int = 1,
    max_moves_per_cycle: int = 1,
    desired_coverage: int = 1,
    coverage_radius: int = 1,
) -> float:
    if not high_demand_zones:
        return 0.0

    idle = [v for v in vehicles if v.status == "idle"]
    if not idle:
        return 0.0

    hotspot_list = list(high_demand_zones)

    def nearest_hotspot_distance(vehicle: Vehicle) -> int:
        return min(astar_distance(graph, vehicle.location, z) for z in hotspot_list)

    coverage = sum(nearest_hotspot_distance(v) <= coverage_radius for v in idle)

    moved_distance = 0.0
    moves_done = 0
    while coverage < desired_coverage and moves_done < max_moves_per_cycle:
        candidates = [v for v in idle if nearest_hotspot_distance(v) > coverage_radius]
        if not candidates:
            break

        vehicle = max(candidates, key=nearest_hotspot_distance)
        nearest_zone = min(hotspot_list, key=lambda z: astar_distance(graph, vehicle.location, z))
        distance = astar_distance(graph, vehicle.location, nearest_zone)
        if distance == 0:
            break

        path = nx.astar_path(
            graph,
            vehicle.location,
            nearest_zone,
            heuristic=manhattan_heuristic,
            weight="weight",
        )
        step = min(max_step, distance)
        vehicle.location = int(path[step])
        vehicle.total_distance += step
        moved_distance += step
        moves_done += 1
        coverage = sum(nearest_hotspot_distance(v) <= coverage_radius for v in idle)

    return moved_distance


class IntelligentDispatcher:
    """Live dispatcher used by the web app."""

    def __init__(
        self,
        model: Pipeline,
        num_vehicles: int = 10,
        seed: int = 2026,
        strategy: str = "full",
    ) -> None:
        self.model = model
        self.graph = create_city_graph()
        self.rng = np.random.default_rng(seed)
        self.strategy = strategy
        self.reposition_every = 12
        self.reposition_threshold = 0.60

        initial_locations = initialize_vehicle_locations(num_vehicles=num_vehicles, seed=seed)
        self.vehicles: List[Vehicle] = [Vehicle(id=i, location=loc) for i, loc in enumerate(initial_locations)]
        self.vehicle_index = {v.id: v for v in self.vehicles}

        self.requests: List[PassengerRequest] = []
        self.assignment_log: List[Dict[str, object]] = []
        self.processed_counter = 0
        self.last_predicted_zones: List[int] = []

    def reset(self, seed: int = 2026) -> None:
        new_locations = initialize_vehicle_locations(num_vehicles=len(self.vehicles), seed=seed)
        self.vehicles = [Vehicle(id=i, location=loc) for i, loc in enumerate(new_locations)]
        self.vehicle_index = {v.id: v for v in self.vehicles}
        self.requests = []
        self.assignment_log = []
        self.processed_counter = 0
        self.last_predicted_zones = []

    def _predict_zones(self, hour: int) -> List[int]:
        zones = predict_high_demand_zones(
            current_hour=hour,
            model=self.model,
            threshold=self.reposition_threshold,
            top_k=18,
        )
        self.last_predicted_zones = zones
        return zones

    def submit_request(
        self,
        passenger_id: str,
        pickup_location: int,
        dropoff_location: int,
        timestamp: int,
        strategy: Optional[str] = None,
    ) -> PassengerRequest:
        active_strategy = (strategy or self.strategy).lower()
        request = PassengerRequest(
            request_id=len(self.requests) + 1,
            passenger_id=passenger_id.strip() or "anonymous",
            pickup_location=int(pickup_location),
            dropoff_location=int(dropoff_location),
            timestamp=int(timestamp),
        )

        predicted = []
        if active_strategy == "full":
            predicted = self._predict_zones(request.timestamp)

        if active_strategy == "baseline":
            chosen_id = select_nearest_vehicle(request.pickup_location, self.vehicles, self.graph)
        else:
            chosen_id = select_vehicle(
                passenger_loc=request.pickup_location,
                available_vehicles=self.vehicles,
                graph=self.graph,
                predicted_high_demand_zones=predicted,
                rng=self.rng,
            )

        if chosen_id is None:
            request.status = "pending"
            self.requests.append(request)
            return request

        vehicle = self.vehicle_index[chosen_id]
        vehicle.status = "busy"
        vehicle.current_request_id = request.request_id

        waiting_distance = astar_distance(self.graph, vehicle.location, request.pickup_location)
        trip_distance = astar_distance(self.graph, request.pickup_location, request.dropoff_location)

        vehicle.total_distance += waiting_distance + trip_distance
        vehicle.location = request.dropoff_location
        vehicle.status = "idle"
        vehicle.current_request_id = None
        vehicle.completed_trips += 1

        request.waiting_distance = float(waiting_distance)
        request.trip_distance = float(trip_distance)
        request.assigned_vehicle_id = vehicle.id
        request.status = "completed"
        self.requests.append(request)

        self.assignment_log.append(
            {
                "request_id": request.request_id,
                "hour": request.timestamp,
                "passenger_id": request.passenger_id,
                "pickup": request.pickup_location,
                "dropoff": request.dropoff_location,
                "assigned_vehicle": vehicle.id,
                "waiting_distance": waiting_distance,
                "trip_distance": trip_distance,
                "strategy": active_strategy,
            }
        )

        self.processed_counter += 1
        if (
            active_strategy == "full"
            and self.processed_counter % self.reposition_every == 0
            and request.timestamp in RUSH_HOURS
        ):
            reposition_idle_vehicles(
                graph=self.graph,
                vehicles=self.vehicles,
                high_demand_zones=predicted,
                max_step=1,
                max_moves_per_cycle=1,
                desired_coverage=1,
                coverage_radius=1,
            )

        return request

    def manual_reposition(self, current_hour: int) -> float:
        predicted = self._predict_zones(current_hour)
        moved = reposition_idle_vehicles(
            graph=self.graph,
            vehicles=self.vehicles,
            high_demand_zones=predicted,
            max_step=1,
            max_moves_per_cycle=2,
            desired_coverage=2,
            coverage_radius=1,
        )
        return moved

    def get_manager_metrics(self) -> Dict[str, float]:
        completed = [r for r in self.requests if r.status == "completed"]
        avg_wait = (
            float(np.mean([r.waiting_distance for r in completed])) if completed else 0.0
        )
        total_distance = float(sum(v.total_distance for v in self.vehicles))
        total_requests = len(self.requests)
        completion_rate = float((len(completed) / total_requests) * 100) if total_requests else 0.0
        return {
            "avg_waiting_time": avg_wait,
            "total_distance": total_distance,
            "total_requests": float(total_requests),
            "completed_requests": float(len(completed)),
            "completion_rate_pct": completion_rate,
        }

    def vehicles_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "vehicle_id": v.id,
                    "location": v.location,
                    "status": v.status,
                    "total_distance": round(v.total_distance, 2),
                    "completed_trips": v.completed_trips,
                    "current_request_id": v.current_request_id,
                }
                for v in self.vehicles
            ]
        ).sort_values("vehicle_id")

    def requests_df(self, limit: int = 50) -> pd.DataFrame:
        frame = pd.DataFrame(
            [
                {
                    "request_id": r.request_id,
                    "passenger_id": r.passenger_id,
                    "pickup": r.pickup_location,
                    "dropoff": r.dropoff_location,
                    "hour": r.timestamp,
                    "status": r.status,
                    "vehicle_id": r.assigned_vehicle_id,
                    "waiting_distance": r.waiting_distance,
                    "trip_distance": r.trip_distance,
                }
                for r in self.requests
            ]
        )
        if frame.empty:
            return frame
        return frame.sort_values("request_id", ascending=False).head(limit)

    def assignment_log_df(self, limit: int = 100) -> pd.DataFrame:
        frame = pd.DataFrame(self.assignment_log)
        if frame.empty:
            return frame
        return frame.sort_values("request_id", ascending=False).head(limit)


def _run_scenario(
    requests: Sequence[ScenarioRequest],
    initial_locations: Sequence[int],
    model: Pipeline,
    strategy: str,
    rng_seed: int,
) -> Dict[str, float]:
    graph = create_city_graph()
    rng = np.random.default_rng(rng_seed)
    vehicles = [Vehicle(id=i, location=int(loc)) for i, loc in enumerate(initial_locations)]
    vehicle_index = {v.id: v for v in vehicles}

    waiting: List[float] = []
    processed = 0
    for req in requests:
        predicted = []
        if strategy == "full":
            predicted = predict_high_demand_zones(
                current_hour=req.timestamp,
                model=model,
                threshold=0.60,
                top_k=18,
            )

        if strategy == "baseline":
            chosen_id = select_nearest_vehicle(req.pickup_location, vehicles, graph)
        else:
            chosen_id = select_vehicle(
                passenger_loc=req.pickup_location,
                available_vehicles=vehicles,
                graph=graph,
                predicted_high_demand_zones=predicted,
                rng=rng,
            )

        if chosen_id is None:
            continue

        vehicle = vehicle_index[chosen_id]
        vehicle.status = "busy"
        pickup_distance = astar_distance(graph, vehicle.location, req.pickup_location)
        trip_distance = astar_distance(graph, req.pickup_location, req.dropoff_location)
        vehicle.total_distance += pickup_distance + trip_distance
        vehicle.location = req.dropoff_location
        vehicle.completed_trips += 1
        vehicle.status = "idle"
        waiting.append(float(pickup_distance))
        processed += 1

        if strategy == "full" and processed % 12 == 0 and req.timestamp in RUSH_HOURS:
            reposition_idle_vehicles(
                graph=graph,
                vehicles=vehicles,
                high_demand_zones=predicted,
                max_step=1,
                max_moves_per_cycle=1,
                desired_coverage=1,
                coverage_radius=1,
            )

    return {
        "avg_waiting_time": float(np.mean(waiting)) if waiting else 0.0,
        "total_distance": float(sum(v.total_distance for v in vehicles)),
    }


def evaluate_baseline_vs_full(
    model: Pipeline,
    num_episodes: int = 30,
    num_requests: int = 140,
    base_seed: int = 2026,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(base_seed)
    rows: List[Dict[str, object]] = []

    for episode in range(num_episodes):
        req_seed = int(rng.integers(0, 1_000_000))
        veh_seed = int(rng.integers(0, 1_000_000))
        sim_seed = int(rng.integers(0, 1_000_000))

        requests = generate_scenario_requests(num_requests=num_requests, seed=req_seed)
        initial_locations = initialize_vehicle_locations(num_vehicles=10, seed=veh_seed)

        baseline = _run_scenario(requests, initial_locations, model, "baseline", sim_seed)
        full = _run_scenario(requests, initial_locations, model, "full", sim_seed)

        rows.append(
            {
                "episode": episode,
                "strategy": "baseline",
                "avg_waiting_time": baseline["avg_waiting_time"],
                "total_distance": baseline["total_distance"],
            }
        )
        rows.append(
            {
                "episode": episode,
                "strategy": "full",
                "avg_waiting_time": full["avg_waiting_time"],
                "total_distance": full["total_distance"],
            }
        )

    details = pd.DataFrame(rows)
    summary = (
        details.groupby("strategy")[["avg_waiting_time", "total_distance"]]
        .mean()
        .reset_index()
    )
    return details, summary

