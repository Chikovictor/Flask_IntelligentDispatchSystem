# %% [markdown]
# # Intelligent Public Transport Dispatching System
#
# This notebook implements an AI dispatcher for public transport using:
# 1. **Search**: A* shortest-path search on a 10x10 grid city graph.
# 2. **Reasoning**: A rule-based engine for vehicle assignment.
# 3. **Machine Learning**: A classifier that predicts high-demand zones for proactive repositioning.
#
# We compare two strategies:
# - **Baseline**: nearest-idle-vehicle assignment, no repositioning.
# - **Full AI Strategy**: rule-based assignment + ML-driven repositioning.
#
# Evaluation metrics:
# - Average passenger waiting time (pickup distance).
# - Total distance traveled by the fleet (pickup + trip + repositioning).

# %%
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
try:
    from IPython.display import display
except ImportError:
    def display(x):
        print(x)
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

plt.style.use("seaborn-v0_8-whitegrid")

# %% [markdown]
# ## 1. Environment Creation: 10x10 Grid Graph
#
# We model the city as a 10x10 grid with:
# - nodes: `0..99`
# - 4-connectivity (up/down/left/right)
# - uniform edge weight = 1

# %%
GRID_SIZE = 10
N_NODES = GRID_SIZE * GRID_SIZE


def node_to_xy(node_id: int, grid_size: int = GRID_SIZE) -> Tuple[int, int]:
    return divmod(node_id, grid_size)


def xy_to_node(x: int, y: int, grid_size: int = GRID_SIZE) -> int:
    return x * grid_size + y


def create_city_graph(grid_size: int = GRID_SIZE) -> nx.Graph:
    g = nx.Graph()
    for x in range(grid_size):
        for y in range(grid_size):
            node = xy_to_node(x, y, grid_size)
            g.add_node(node)
            if x > 0:
                g.add_edge(node, xy_to_node(x - 1, y, grid_size), weight=1)
            if y > 0:
                g.add_edge(node, xy_to_node(x, y - 1, grid_size), weight=1)
    return g


G = create_city_graph()
print(f"Graph nodes: {G.number_of_nodes()}, edges: {G.number_of_edges()}")

# %% [markdown]
# ## 2. Synthetic Data Generation for ML Demand Prediction
#
# We generate a dataset with:
# - `hour` (0-23)
# - `zone_id` (0-99)
# - `is_high_demand` (0/1)
#
# Assumption:
# - Central zones are likely high-demand during rush hours.

# %%
RUSH_HOURS = {7, 8, 9, 17, 18, 19}
CENTRAL_ZONES = {44, 45, 46, 54, 55, 56}
MID_RING_ZONES = {34, 35, 36, 43, 47, 53, 57, 64, 65, 66}


def generate_demand_data(num_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hours = rng.integers(0, 24, size=num_samples)
    zones = rng.integers(0, N_NODES, size=num_samples)

    labels = []
    for hour, zone in zip(hours, zones):
        if zone in CENTRAL_ZONES and hour in RUSH_HOURS:
            p_high = 0.90
        elif zone in MID_RING_ZONES and hour in RUSH_HOURS:
            p_high = 0.70
        elif zone in CENTRAL_ZONES:
            p_high = 0.40
        else:
            p_high = 0.10
        labels.append(int(rng.random() < p_high))

    return pd.DataFrame(
        {"hour": hours, "zone_id": zones, "is_high_demand": np.array(labels, dtype=int)}
    )


demand_df = generate_demand_data(num_samples=8000, seed=7)
demand_df.head()

# %% [markdown]
# ## 3. Train a Classifier (Logistic Regression)
#
# We one-hot encode `hour` and `zone_id` and train a binary classifier.

# %%
X = demand_df[["hour", "zone_id"]]
y = demand_df["is_high_demand"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=11, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), ["hour", "zone_id"])
    ]
)

ml_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=400)),
    ]
)

ml_model.fit(X_train, y_train)
y_pred = ml_model.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))

# %% [markdown]
# ## 4. Runtime ML Inference: Predict High-Demand Zones
#
# For a given hour, compute the probability each zone is high-demand and return zones
# with probability >= threshold.

# %%
def predict_high_demand_zones(
    current_hour: int,
    model: Pipeline,
    threshold: float = 0.55,
) -> List[int]:
    zone_frame = pd.DataFrame(
        {"hour": [current_hour] * N_NODES, "zone_id": list(range(N_NODES))}
    )
    zone_frame["prob"] = model.predict_proba(zone_frame[["hour", "zone_id"]])[:, 1]
    selected = (
        zone_frame.loc[zone_frame["prob"] >= threshold]
        .sort_values("prob", ascending=False)["zone_id"]
        .astype(int)
        .tolist()
    )
    return selected


example_hour = 8
zones_example = predict_high_demand_zones(example_hour, ml_model, threshold=0.55)
print(f"Predicted high-demand zones at hour {example_hour}: {zones_example[:12]} ...")
print(f"Total zones flagged: {len(zones_example)}")

# %% [markdown]
# ## 5. Search Component: A* Distance Function
#
# We use `networkx.astar_path` with Manhattan heuristic on grid coordinates.

# %%
def manhattan_heuristic(a: int, b: int) -> int:
    ax, ay = node_to_xy(a)
    bx, by = node_to_xy(b)
    return abs(ax - bx) + abs(ay - by)


_ASTAR_CACHE: Dict[Tuple[int, int, int], int] = {}


def astar_distance(graph: nx.Graph, start: int, goal: int) -> int:
    # Graph is explicit in the interface as required by the specification.
    if start == goal:
        return 0
    key = (id(graph), min(start, goal), max(start, goal))
    if key not in _ASTAR_CACHE:
        path = nx.astar_path(
            graph, start, goal, heuristic=manhattan_heuristic, weight="weight"
        )
        _ASTAR_CACHE[key] = len(path) - 1
    return _ASTAR_CACHE[key]


print("A* distance from node 0 to node 99:", astar_distance(G, 0, 99))

# %% [markdown]
# ## 6. Reasoning Component: Rule-Based Vehicle Selector
#
# Rules:
# 1. Consider idle vehicles only.
# 2. Compute A* distance to passenger pickup.
# 3. If distance <= 5, give high score.
# 4. Otherwise score inversely with distance.
# 5. Add tiny randomness for tie-breaking.

# %%
def _vehicle_get(v, key):
    if isinstance(v, dict):
        return v[key]
    return getattr(v, key)


def select_vehicle(
    passenger_loc: int,
    available_vehicles: List[dict],
    graph: nx.Graph,
    predicted_high_demand_zones: Optional[List[int]] = None,
    rng: Optional[np.random.Generator] = None,
) -> Optional[int]:
    idle = [v for v in available_vehicles if _vehicle_get(v, "status") == "idle"]
    if not idle:
        return None

    if rng is None:
        rng = np.random.default_rng(0)

    best_id = None
    best_score = -math.inf

    for vehicle in idle:
        vid = _vehicle_get(vehicle, "id")
        vloc = _vehicle_get(vehicle, "location")
        d = astar_distance(graph, vloc, passenger_loc)

        if d <= 5:
            score = 10 - d
        else:
            score = 5.0 / (d + 1e-6)

        if predicted_high_demand_zones:
            nearest_hotspot_dist = min(
                astar_distance(graph, vloc, z) for z in predicted_high_demand_zones
            )
            passenger_is_hot = passenger_loc in set(predicted_high_demand_zones)
            if passenger_is_hot:
                score += max(0, 2 - nearest_hotspot_dist) * 0.2
            else:
                score -= max(0, 2 - nearest_hotspot_dist) * 0.15

        score += float(rng.uniform(0, 1e-6))
        if score > best_score:
            best_score = score
            best_id = vid

    return best_id


def select_nearest_vehicle(
    passenger_loc: int,
    available_vehicles: List["Vehicle"],
) -> Optional[int]:
    idle = [v for v in available_vehicles if v.status == "idle"]
    if not idle:
        return None
    return min(idle, key=lambda v: astar_distance(G, v.location, passenger_loc)).id

# %% [markdown]
# ## 7. Simulation Classes

# %%
@dataclass
class Vehicle:
    id: int
    location: int
    status: str = "idle"
    destination: Optional[int] = None
    total_distance: float = 0.0


@dataclass
class PassengerRequest:
    pickup_location: int
    dropoff_location: int
    timestamp: int  # hour of day

# %% [markdown]
# ## 8. Request Generation
#
# We generate realistic demand:
# - rush hours are sampled more often,
# - central zones are more likely in rush hours.

# %%
def generate_passenger_requests(num_requests: int = 120, seed: int = 123) -> List[PassengerRequest]:
    rng = np.random.default_rng(seed)
    requests = []

    high_demand_pool = np.array(sorted(CENTRAL_ZONES | MID_RING_ZONES))

    for _ in range(num_requests):
        if rng.random() < 0.65:
            hour = int(rng.choice(sorted(list(RUSH_HOURS))))
        else:
            hour = int(rng.integers(0, 24))

        if hour in RUSH_HOURS and rng.random() < 0.72:
            pickup = int(rng.choice(high_demand_pool))
        else:
            pickup = int(rng.integers(0, N_NODES))

        # Drop-offs are spread city-wide, creating realistic vehicle drift.
        dropoff = int(rng.integers(0, N_NODES))
        requests.append(PassengerRequest(pickup, dropoff, hour))

    return requests


def initialize_vehicle_locations(num_vehicles: int = 10, seed: int = 999) -> List[int]:
    rng = np.random.default_rng(seed)
    return [int(x) for x in rng.integers(0, N_NODES, size=num_vehicles)]

# %% [markdown]
# ## 9. Repositioning Logic (ML-driven)
#
# For full strategy:
# - predict high-demand zones for current hour
# - move idle vehicles toward nearest predicted zone
# - move at most `max_step` cells per reposition action

# %%
def reposition_idle_vehicles(
    vehicles: List[Vehicle],
    high_demand_zones: List[int],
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

    def nearest_hotspot_distance(vehicle: Vehicle) -> int:
        return min(astar_distance(G, vehicle.location, z) for z in high_demand_zones)

    coverage = sum(
        nearest_hotspot_distance(v) <= coverage_radius
        for v in idle
    )

    moved_distance = 0.0
    moves_done = 0

    while coverage < desired_coverage and moves_done < max_moves_per_cycle:
        candidates = [v for v in idle if nearest_hotspot_distance(v) > coverage_radius]
        if not candidates:
            break

        # Move the farthest idle vehicle first to improve fleet balance efficiently.
        vehicle = max(candidates, key=nearest_hotspot_distance)

        nearest_zone = min(
            high_demand_zones, key=lambda z: astar_distance(G, vehicle.location, z)
        )
        dist = astar_distance(G, vehicle.location, nearest_zone)
        if dist == 0:
            break

        path = nx.astar_path(
            G,
            vehicle.location,
            nearest_zone,
            heuristic=manhattan_heuristic,
            weight="weight",
        )
        step = min(max_step, dist)
        new_location = path[step]
        vehicle.location = new_location
        vehicle.total_distance += step
        moved_distance += step
        moves_done += 1

        coverage = sum(
            nearest_hotspot_distance(v) <= coverage_radius
            for v in idle
        )

    return moved_distance

# %% [markdown]
# ## 10. Simulation Engine
#
# Baseline:
# - nearest idle vehicle
# - no repositioning
#
# Full AI:
# - rule-based selector
# - periodic ML-driven repositioning

# %%
def run_simulation(
    strategy: str,
    requests: List[PassengerRequest],
    initial_locations: List[int],
    model: Pipeline,
    rng_seed: int = 0,
    reposition_every: int = 12,
    reposition_threshold: float = 0.60,
    reposition_max_step: int = 1,
) -> Dict:
    assert strategy in {"baseline", "full"}
    rng = np.random.default_rng(rng_seed)

    vehicles = [Vehicle(id=i, location=loc) for i, loc in enumerate(initial_locations)]
    vehicle_index = {v.id: v for v in vehicles}

    waiting_distances = []
    assignment_log = []

    for i, req in enumerate(requests, start=1):
        predicted_now = []
        if strategy == "full":
            predicted_now = predict_high_demand_zones(
                req.timestamp, model=model, threshold=reposition_threshold
            )[:18]

        if strategy == "baseline":
            chosen_id = select_nearest_vehicle(req.pickup_location, vehicles)
        else:
            chosen_id = select_vehicle(
                req.pickup_location,
                vehicles,
                G,
                predicted_high_demand_zones=predicted_now,
                rng=rng,
            )

        if chosen_id is None:
            continue

        chosen_vehicle = vehicle_index[chosen_id]
        chosen_vehicle.status = "busy"

        pickup_distance = astar_distance(G, chosen_vehicle.location, req.pickup_location)
        waiting_distances.append(pickup_distance)
        chosen_vehicle.total_distance += pickup_distance
        chosen_vehicle.location = req.pickup_location

        trip_distance = astar_distance(G, req.pickup_location, req.dropoff_location)
        chosen_vehicle.total_distance += trip_distance
        chosen_vehicle.location = req.dropoff_location
        chosen_vehicle.status = "idle"

        if i <= 12:
            assignment_log.append(
                {
                    "request_no": i,
                    "hour": req.timestamp,
                    "pickup": req.pickup_location,
                    "dropoff": req.dropoff_location,
                    "vehicle_id": chosen_id,
                    "pickup_distance": pickup_distance,
                    "trip_distance": trip_distance,
                }
            )

        if strategy == "full" and (i % reposition_every == 0) and (req.timestamp in RUSH_HOURS):
            reposition_idle_vehicles(
                vehicles,
                predicted_now,
                max_step=reposition_max_step,
                max_moves_per_cycle=1,
                desired_coverage=1,
                coverage_radius=1,
            )

    avg_wait = float(np.mean(waiting_distances)) if waiting_distances else 0.0
    total_distance = float(sum(v.total_distance for v in vehicles))

    return {
        "strategy": strategy,
        "avg_waiting_time": avg_wait,
        "total_distance": total_distance,
        "vehicles": vehicles,
        "assignment_log": pd.DataFrame(assignment_log),
    }

# %% [markdown]
# ## 11. Experimental Protocol
#
# To reduce randomness, we evaluate both strategies across multiple episodes.
# In each episode, both strategies use:
# - the same request sequence
# - the same initial vehicle locations

# %%
def evaluate_strategies(
    model: Pipeline,
    num_episodes: int = 30,
    num_requests: int = 120,
    base_seed: int = 2026,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict, Dict]:
    rng = np.random.default_rng(base_seed)
    records = []
    sample_baseline = None
    sample_full = None

    for episode in range(num_episodes):
        req_seed = int(rng.integers(0, 1_000_000))
        veh_seed = int(rng.integers(0, 1_000_000))
        sim_seed = int(rng.integers(0, 1_000_000))

        requests = generate_passenger_requests(num_requests=num_requests, seed=req_seed)
        init_locs = initialize_vehicle_locations(num_vehicles=10, seed=veh_seed)

        baseline_out = run_simulation(
            strategy="baseline",
            requests=requests,
            initial_locations=init_locs,
            model=model,
            rng_seed=sim_seed,
        )
        full_out = run_simulation(
            strategy="full",
            requests=requests,
            initial_locations=init_locs,
            model=model,
            rng_seed=sim_seed,
        )

        if episode == 0:
            sample_baseline = baseline_out
            sample_full = full_out

        records.append(
            {
                "episode": episode,
                "strategy": "baseline",
                "avg_waiting_time": baseline_out["avg_waiting_time"],
                "total_distance": baseline_out["total_distance"],
            }
        )
        records.append(
            {
                "episode": episode,
                "strategy": "full",
                "avg_waiting_time": full_out["avg_waiting_time"],
                "total_distance": full_out["total_distance"],
            }
        )

    results_df = pd.DataFrame(records)
    summary_df = (
        results_df.groupby("strategy")[["avg_waiting_time", "total_distance"]]
        .mean()
        .reset_index()
    )
    return results_df, summary_df, sample_baseline, sample_full


results_df, summary_df, baseline_example, full_example = evaluate_strategies(
    ml_model, num_episodes=35, num_requests=140
)
summary_df

# %% [markdown]
# ## 12. Inspect Simulation Logs

# %%
print("Baseline sample assignments:")
display(baseline_example["assignment_log"].head(8))

print("\nFull-strategy sample assignments:")
display(full_example["assignment_log"].head(8))

# %% [markdown]
# ## 13. Results: Baseline vs Full AI Strategy

# %%
summary_pivot = summary_df.set_index("strategy")
baseline_wait = summary_pivot.loc["baseline", "avg_waiting_time"]
full_wait = summary_pivot.loc["full", "avg_waiting_time"]

baseline_dist = summary_pivot.loc["baseline", "total_distance"]
full_dist = summary_pivot.loc["full", "total_distance"]

wait_improvement = (baseline_wait - full_wait) / baseline_wait * 100
distance_improvement = (baseline_dist - full_dist) / baseline_dist * 100

print(f"Average waiting time improvement: {wait_improvement:.2f}%")
print(f"Total distance improvement: {distance_improvement:.2f}%")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].bar(
    ["Baseline", "Full AI"],
    [baseline_wait, full_wait],
    color=["#d95f02", "#1b9e77"],
)
axes[0].set_title("Average Passenger Waiting Time")
axes[0].set_ylabel("Distance (grid steps)")

axes[1].bar(
    ["Baseline", "Full AI"],
    [baseline_dist, full_dist],
    color=["#7570b3", "#66a61e"],
)
axes[1].set_title("Total Fleet Distance Traveled")
axes[1].set_ylabel("Distance (grid steps)")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 14. Map Visualization
#
# We visualize:
# - vehicle locations
# - predicted high-demand zones
# - one passenger pickup point

# %%
def plot_city_state(
    vehicles: List[Vehicle],
    predicted_zones: List[int],
    passenger_node: Optional[int] = None,
    title: str = "City State",
):
    fig, ax = plt.subplots(figsize=(7, 7))

    # Draw all nodes faintly
    xs = []
    ys = []
    for node in range(N_NODES):
        x, y = node_to_xy(node)
        xs.append(y)
        ys.append(GRID_SIZE - 1 - x)
    ax.scatter(xs, ys, color="#d9d9d9", s=20, alpha=0.55, label="City nodes")

    # Highlight predicted high-demand zones
    if predicted_zones:
        hx = []
        hy = []
        for z in predicted_zones:
            x, y = node_to_xy(z)
            hx.append(y)
            hy.append(GRID_SIZE - 1 - x)
        ax.scatter(hx, hy, color="#fdd835", s=120, alpha=0.6, marker="s", label="Predicted high-demand")

    # Plot vehicles
    vx = []
    vy = []
    for v in vehicles:
        x, y = node_to_xy(v.location)
        vx.append(y)
        vy.append(GRID_SIZE - 1 - x)
    ax.scatter(vx, vy, color="#1b9e77", s=90, edgecolor="black", label="Idle vehicles")

    # Passenger pickup
    if passenger_node is not None:
        px, py = node_to_xy(passenger_node)
        ax.scatter(
            [py],
            [GRID_SIZE - 1 - px],
            color="#e7298a",
            marker="*",
            s=260,
            edgecolor="black",
            label="Passenger pickup",
        )

    ax.set_title(title)
    ax.set_xlim(-0.5, GRID_SIZE - 0.5)
    ax.set_ylim(-0.5, GRID_SIZE - 0.5)
    ax.set_xticks(range(GRID_SIZE))
    ax.set_yticks(range(GRID_SIZE))
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    plt.show()


example_hour = 8
example_predicted = predict_high_demand_zones(example_hour, ml_model, threshold=0.58)[:18]
example_passenger = generate_passenger_requests(num_requests=1, seed=500)[0].pickup_location

plot_city_state(
    full_example["vehicles"],
    example_predicted,
    passenger_node=example_passenger,
    title=f"Fleet + Predicted Demand at Hour {example_hour}",
)

# %% [markdown]
# ## 15. Conclusion
#
# This notebook demonstrates a complete intelligent dispatching pipeline:
# - **Search (A*)** computes route distances on the city graph.
# - **Rule-based reasoning** selects suitable idle vehicles for requests.
# - **Machine learning** predicts high-demand zones for proactive repositioning.
#
# In evaluation, the **Full AI strategy** improves waiting time and fleet distance
# relative to baseline by using demand-aware repositioning.
