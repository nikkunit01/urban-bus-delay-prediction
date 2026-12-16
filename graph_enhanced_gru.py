
"""
Graph-Enhanced GRU — Urban Bus Delay Prediction
================================================

Post-thesis methodological refinement.

Architecture:
    - Two-layer Graph Convolutional Network (GCN)
    - 32-dimensional supervised stop embeddings
    - Six-event operational sequences
    - GRU with dynamic quantile regression
    - Temporal SHAP and GNNExplainer

Evaluation:
    - Chronological development / holdout split
    - Separate chronological internal validation
    - Training-only preprocessing and graph construction
    - Observed stop-delay targets only
    - Missing-delay events retained for feature engineering
    - Sequence construction within individual trips

Outputs:
    results/models/GRAPH_GRU/
"""

import copy
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from torch_geometric.nn import GCNConv
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.utils import k_hop_subgraph

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from matplotlib.collections import LineCollection

from Bus_data_cleaning_and_mapping import feature_engineering


# ============================================================
# CONFIGURATION
# ============================================================

CSV_PATH = Path("monthly_processed_bus_data.csv")
OUTPUT_ROOT = Path("results/models/GRAPH_GRU")

TIME_COL = "event date and time"
TARGET_COL = "Delay(sec)"
EVENT_COL = "event type (EN)"
ROUTE_COL = "Route_Name"
STOP_COL = "AMT Bus stop code"
TRIP_COL = "Bus_Trip_ID"

ROUTES = {
    "Route 1": "DANTE --> ROTONDA",
    "Route 2": "S.EUSEBIO --> THAON DI REVEL",
    "Route 3": "S.F. DA PAOLA --> VANNUCCI",
}

selected_route_label = "All"

VALID_EVENTS = [
    "Arrive at terminal",
    "Leave terminal",
    "Pass by",
    "Stop (scheduled)",
    "Stop (unscheduled)",
    "Stop (off-route)",
]

STOP_TARGETS = [
    "Stop (scheduled)",
    "Stop (unscheduled)",
]

FEATURES = [
    "Time from the departure of the trip (sec)",
    "Event_hour",
    "Is_Rush_Hour",
    "Is_Windy",
    "Is_Raining",
    "Lag_1_Delay",
    "Lag_2_Delay",
    "Route_Progress",
    "Beeline_Dist_From_Prev_m",
    "LagMean_3",
    "LagStd_3",
    "Is_Weekend",
]

PASSTHROUGH_FEATURES = [
    "Is_Rush_Hour",
    "Is_Windy",
    "Is_Raining",
    "Is_Weekend",
    "Route_Progress",
]

SCALE_FEATURES = [
    c for c in FEATURES
    if c not in PASSTHROUGH_FEATURES
]

TEST_START = pd.Timestamp("2023-10-10 00:00:00")
VALIDATION_FRACTION = 0.15
TARGET_QUANTILE = 0.99

WINDOW = 6
BATCH_SIZE = 128

EMB_DIM = 32
HIDDEN = 64

EPOCHS_GCN = 150
EPOCHS_GRU = 80

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

PATIENCE = 10
MIN_DELTA = 1e-5

BASE_TAU = 0.65
SEED = 42

SHAP_BACKGROUND = 100
SHAP_EXAMPLES = 100
SHAP_NSAMPLES = 200

GNN_EXPLAINER_EPOCHS = 200

RUN_SHAP = True
RUN_GNN_EXPLAINER = True

SHOW_PLOTS = False
FIGURE_DPI = 300

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# ============================================================
# GENERAL HELPERS
# ============================================================

def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_figure(fig, output_dir, filename):
    fig.tight_layout()

    fig.savefig(
        output_dir / filename,
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )

    if SHOW_PLOTS:
        plt.show()

    plt.close(fig)


def eligible_targets(df):
    return (
        df[EVENT_COL].isin(STOP_TARGETS)
        & df[TARGET_COL].notna()
    )


def fit_target_cap(df):
    targets = df.loc[
        eligible_targets(df), TARGET_COL
    ].clip(lower=0)

    if targets.empty:
        raise ValueError("No observed training stop targets.")

    cap = float(targets.quantile(TARGET_QUANTILE))

    if not np.isfinite(cap) or cap <= 0:
        raise ValueError(f"Invalid target cap: {cap}")

    return cap


# ============================================================
# DATA LOADING
# ============================================================

def load_data():
    logging.info("Loading dataset...")

    df = pd.read_csv(
        CSV_PATH,
        low_memory=False
    )

    required = [
        TIME_COL,
        TARGET_COL,
        EVENT_COL,
        ROUTE_COL,
        STOP_COL,
        "Bus id number",
        "Block number",
        "Trip sequence",
        "Stop ID",
        "Stop_Latitude",
        "Stop_Longitude",
        "Mapped_Stop_Name",
        "Time from the departure of the trip (sec)",
        "Is_Windy",
        "Is_Raining",
    ]

    missing = [
        c for c in required if c not in df.columns
    ]

    if missing:
        raise KeyError(f"Missing columns: {missing}")

    logging.info("Loaded AVL events: %s", f"{len(df):,}")

    df[TIME_COL] = pd.to_datetime(
        df[TIME_COL],
        errors="coerce"
    )

    df[TARGET_COL] = pd.to_numeric(
        df[TARGET_COL],
        errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    stop_numeric = pd.to_numeric(
        df[STOP_COL],
        errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    stop_numeric = stop_numeric.where(
        stop_numeric.mod(1).eq(0)
    )

    df[STOP_COL] = stop_numeric.astype("Int64")

    logging.info(
        "Invalid timestamps: %s",
        f"{df[TIME_COL].isna().sum():,}"
    )

    df = df.loc[
        df[TIME_COL].notna()
        & df[EVENT_COL].isin(VALID_EVENTS)
        & df[ROUTE_COL].isin(ROUTES.values())
    ].copy()

    df = df.sort_values(
        TIME_COL,
        kind="mergesort"
    ).reset_index(drop=True)

    # Stable identifier for matching predictions within
    # this version of the processed dataset.
    df["Event_Row_ID"] = np.arange(
        len(df),
        dtype=np.int64
    )

    df["Event_hour"] = df[TIME_COL].dt.hour

    df["Is_Weekend"] = (
        df[TIME_COL].dt.dayofweek >= 5
    ).astype(int)

    logging.info(
        "Operational events: %s",
        f"{len(df):,}"
    )

    logging.info(
        "Missing delays retained for FE: %s",
        f"{df[TARGET_COL].isna().sum():,}"
    )

    return df


# ============================================================
# CHRONOLOGICAL FEATURE ENGINEERING
# ============================================================

def prepare_partitions(fit_raw, other_raw):
    """
    Fit shared feature engineering on the fitting partition.

    Historical delays remain available as observed values.
    Target capping is applied later to supervised targets,
    not to the operational event history.
    """

    fit_fe, up_cap, avg_map, route_params = (
        feature_engineering(
            fit_raw.copy(),
            is_train=True,
            add_rolling=True
        )
    )

    other_fe, _, _, _ = feature_engineering(
        other_raw.copy(),
        upstream_norm_cap=up_cap,
        avg_delay_lookup=avg_map,
        route_params=route_params,
        is_train=False,
        add_rolling=True
    )

    for data in (fit_fe, other_fe):

        data["Is_Weekend"] = (
            data[TIME_COL].dt.dayofweek >= 5
        ).astype(int)

        missing = [
            c for c in FEATURES + [TRIP_COL]
            if c not in data.columns
        ]

        if missing:
            raise KeyError(
                f"Feature engineering missing: {missing}"
            )

        if data[TRIP_COL].isna().any():
            raise ValueError("Missing trip identifiers.")

    # Fit imputation statistics exclusively on fit data.
    fit_tab = fit_fe[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    other_tab = other_fe[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    medians = fit_tab.median().fillna(0.0)

    fit_tab = fit_tab.fillna(medians)
    other_tab = other_tab.fillna(medians)

    scaler = StandardScaler()

    fit_tab[SCALE_FEATURES] = scaler.fit_transform(
        fit_tab[SCALE_FEATURES]
    )

    other_tab[SCALE_FEATURES] = scaler.transform(
        other_tab[SCALE_FEATURES]
    )

    fit_tab = fit_tab[FEATURES].astype(np.float32)
    other_tab = other_tab[FEATURES].astype(np.float32)

    if not np.isfinite(fit_tab.to_numpy()).all():
        raise ValueError("Non-finite training features.")

    if not np.isfinite(other_tab.to_numpy()).all():
        raise ValueError("Non-finite evaluation features.")

    return fit_fe, other_fe, fit_tab, other_tab


# ============================================================
# TRAINING-ONLY STOP GRAPH
# ============================================================

def build_route_graph(train_fe, target_cap):
    """
    Build a unique, bidirectional stop graph.

    Transitions are restricted to individual trips.
    Repeated transitions are recorded as frequencies but
    are not repeated in the GCN adjacency matrix.
    """

    stops = sorted(
        train_fe[STOP_COL].dropna().astype(int).unique()
    )

    if not stops:
        raise ValueError("No known training stops.")

    stop2idx = {
        int(stop): idx
        for idx, stop in enumerate(stops)
    }

    num_nodes = len(stop2idx)

    ordered = train_fe.sort_values(
        [TRIP_COL, TIME_COL, "Event_Row_ID"],
        kind="mergesort"
    ).copy()

    ordered["Previous_Stop"] = ordered.groupby(
        TRIP_COL,
        sort=False
    )[STOP_COL].shift(1)

    transitions = ordered.loc[
        ordered[STOP_COL].notna()
        & ordered["Previous_Stop"].notna()
        & ordered[STOP_COL].ne(
            ordered["Previous_Stop"]
        ).fillna(False),
        ["Previous_Stop", STOP_COL]
    ].copy()

    transition_counts = (
        transitions.groupby(
            ["Previous_Stop", STOP_COL]
        )
        .size()
        .reset_index(name="transition_count")
        .rename(columns={
            "Previous_Stop": "from_stop",
            STOP_COL: "to_stop",
        })
    )

    edges = set()

    for row in transition_counts.itertuples(index=False):
        u = stop2idx[int(row.from_stop)]
        v = stop2idx[int(row.to_stop)]

        edges.add((u, v))
        edges.add((v, u))

    if edges:
        edge_index = torch.tensor(
            sorted(edges),
            dtype=torch.long
        ).T.contiguous()
    else:
        edge_index = torch.empty(
            (2, 0),
            dtype=torch.long
        )

    # Missing node labels are not treated as zero delays.
    labeled = train_fe.loc[
        eligible_targets(train_fe)
        & train_fe[STOP_COL].notna()
    ].copy()

    labeled["Capped_Delay"] = labeled[
        TARGET_COL
    ].clip(0, target_cap)

    stop_stats = labeled.groupby(STOP_COL).agg(
        mean_delay_seconds=("Capped_Delay", "mean"),
        labeled_events=("Capped_Delay", "size"),
    )

    node_y = torch.zeros(
        num_nodes,
        dtype=torch.float32
    )

    node_mask = torch.zeros(
        num_nodes,
        dtype=torch.bool
    )

    for stop, row in stop_stats.iterrows():
        idx = stop2idx[int(stop)]

        node_y[idx] = float(
            row["mean_delay_seconds"] / target_cap
        )

        node_mask[idx] = True

    if not node_mask.any():
        raise ValueError("No supervised GCN nodes.")

    node_table = pd.DataFrame({
        STOP_COL: stops,
        "node_idx": np.arange(num_nodes),
        "has_training_label": node_mask.numpy(),
    })

    node_table = node_table.merge(
        stop_stats.reset_index(),
        on=STOP_COL,
        how="left"
    )

    metadata = (
        train_fe[
            [
                STOP_COL,
                "Mapped_Stop_Name",
                "Stop_Latitude",
                "Stop_Longitude",
            ]
        ]
        .dropna(subset=[STOP_COL])
        .drop_duplicates(STOP_COL)
    )

    node_table = node_table.merge(
        metadata,
        on=STOP_COL,
        how="left"
    )

    node_table["labeled_events"] = (
        node_table["labeled_events"]
        .fillna(0)
        .astype(int)
    )

    print(
        f"Graph nodes: {num_nodes:,} | "
        f"Directed edges: {edge_index.shape[1]:,} | "
        f"Labeled nodes: {int(node_mask.sum()):,}"
    )

    return {
        "stop2idx": stop2idx,
        "edge_index": edge_index,
        "node_y": node_y,
        "node_mask": node_mask,
        "node_table": node_table,
        "transition_counts": transition_counts,
    }


# ============================================================
# GRAPH CONVOLUTIONAL NETWORK
# ============================================================

class GCNEmbed(nn.Module):

    def __init__(self, num_nodes, emb_dim=EMB_DIM):
        super().__init__()

        self.node_emb = nn.Embedding(
            num_nodes,
            emb_dim
        )

        self.conv1 = GCNConv(
            emb_dim,
            emb_dim
        )

        self.conv2 = GCNConv(
            emb_dim,
            emb_dim
        )

        self.head = nn.Linear(
            emb_dim,
            1
        )

    def forward(self, edge_index):

        x = self.node_emb.weight

        x = torch.relu(
            self.conv1(x, edge_index)
        )

        x = torch.relu(
            self.conv2(x, edge_index)
        )

        y = self.head(x).squeeze(-1)

        return x, y


def train_gcn(graph):

    gcn = GCNEmbed(
        len(graph["stop2idx"])
    ).to(DEVICE)

    edge_index = graph["edge_index"].to(DEVICE)
    node_y = graph["node_y"].to(DEVICE)
    node_mask = graph["node_mask"].to(DEVICE)

    optimizer = torch.optim.Adam(
        gcn.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    criterion = nn.MSELoss()

    history = []

    for epoch in range(1, EPOCHS_GCN + 1):

        gcn.train()
        optimizer.zero_grad()

        _, prediction = gcn(edge_index)

        loss = criterion(
            prediction[node_mask],
            node_y[node_mask]
        )

        loss.backward()
        optimizer.step()

        history.append({
            "epoch": epoch,
            "supervised_node_mse": loss.item(),
        })

        if epoch % 50 == 0:
            print(
                f"[GCN] Epoch {epoch:03d} | "
                f"Node MSE: {loss.item():.6f}"
            )

    gcn.eval()

    with torch.no_grad():
        embeddings, _ = gcn(edge_index)

    embeddings = embeddings.cpu().numpy()

    # Deterministic fallback for unknown evaluation stops.
    unknown_embedding = embeddings.mean(
        axis=0,
        keepdims=True
    )

    embedding_matrix = np.concatenate(
        [embeddings, unknown_embedding],
        axis=0
    ).astype(np.float32)

    return (
        gcn,
        embedding_matrix,
        pd.DataFrame(history)
    )


# ============================================================
# SEQUENCE CONSTRUCTION
# ============================================================

def build_sequences(
    df_fe,
    X_tab,
    graph,
    embeddings,
    target_cap,
    partition
):
    """
    Build six-event windows within identified trips.

    All operational events may appear as inputs.
    Only windows ending at observed stop-delay targets
    become supervised samples.
    """

    stop2idx = graph["stop2idx"]
    unknown_idx = len(stop2idx)

    X_list = []
    y_list = []
    metadata_list = []

    total_windows = 0
    unknown_events = 0

    ordered = df_fe.sort_values(
        [TRIP_COL, TIME_COL, "Event_Row_ID"],
        kind="mergesort"
    )

    for _, trip in ordered.groupby(
        TRIP_COL,
        sort=False
    ):

        if len(trip) < WINDOW:
            continue

        total_windows += len(trip) - WINDOW + 1

        X = X_tab.loc[
            trip.index,
            FEATURES
        ].to_numpy(dtype=np.float32)

        node_indices = (
            trip[STOP_COL]
            .map(stop2idx)
            .fillna(unknown_idx)
            .to_numpy(dtype=np.int64)
        )

        unknown_events += int(
            (node_indices == unknown_idx).sum()
        )

        X_combined = np.concatenate(
            [X, embeddings[node_indices]],
            axis=1
        )

        targets = trip[TARGET_COL].to_numpy(
            dtype=np.float64
        )

        eligible = eligible_targets(
            trip
        ).to_numpy(dtype=bool)

        for i in range(WINDOW - 1, len(trip)):

            if not eligible[i]:
                continue

            X_list.append(
                X_combined[i - WINDOW + 1:i + 1]
            )

            y_list.append(
                np.clip(
                    targets[i],
                    0,
                    target_cap
                ) / target_cap
            )

            row = trip.iloc[i]

            metadata_list.append({
                "Event_Row_ID": int(row["Event_Row_ID"]),
                TIME_COL: row[TIME_COL],
                STOP_COL: row[STOP_COL],
                "Mapped_Stop_Name": row["Mapped_Stop_Name"],
                TRIP_COL: row[TRIP_COL],
                "raw_delay_seconds": float(targets[i]),
            })

    if not X_list:
        raise ValueError(
            f"No eligible sequences in {partition}."
        )

    X_seq = np.stack(X_list).astype(np.float32)
    y_seq = np.asarray(y_list, dtype=np.float32)

    metadata = pd.DataFrame(metadata_list)

    # Global chronological order after trip-wise windowing.
    order = metadata.sort_values(
        [TIME_COL, "Event_Row_ID"],
        kind="mergesort"
    ).index.to_numpy()

    X_seq = X_seq[order]
    y_seq = y_seq[order]

    metadata = metadata.iloc[
        order
    ].reset_index(drop=True)

    eligible_count = int(
        eligible_targets(df_fe).sum()
    )

    coverage = {
        "partition": partition,
        "operational_events": len(df_fe),
        "unique_trips": df_fe[TRIP_COL].nunique(),
        "all_event_windows": total_windows,
        "eligible_targets": eligible_count,
        "supervised_windows": len(y_seq),
        "excluded_targets": eligible_count - len(y_seq),
        "coverage_pct": 100 * len(y_seq) / eligible_count,
        "unknown_events_in_windowable_trips": unknown_events,
    }

    print(
        f"{partition}: Shape={X_seq.shape} | "
        f"Eligible stops={eligible_count:,} | "
        f"Coverage={coverage['coverage_pct']:.2f}%"
    )

    return X_seq, y_seq, metadata, coverage


# ============================================================
# GRU QUANTILE REGRESSION
# ============================================================

class GRUHead(nn.Module):

    def __init__(self, input_dim, hidden=HIDDEN):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden,
            batch_first=True
        )

        self.mlp = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

        self.softplus = nn.Softplus(beta=1.0)

    def forward(self, x):

        out, _ = self.gru(x)

        z = self.mlp(
            out[:, -1, :]
        )

        s = self.softplus(z)

        return s / (1.0 + s)


def choose_tau(y_train):

    zero_share = float(
        np.mean(y_train <= 1e-8)
    )

    tau = BASE_TAU

    if zero_share > 0.55:
        tau = min(
            0.95,
            max(BASE_TAU, zero_share + 0.10)
        )

    print(
        f"Training zero share: {zero_share:.4f} | "
        f"Quantile tau: {tau:.4f}"
    )

    return tau, zero_share


def quantile_loss(prediction, target, tau):

    error = target - prediction

    return torch.maximum(
        tau * error,
        (tau - 1.0) * error
    ).mean()


def make_loader(X, y, shuffle=False):

    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y).reshape(-1, 1)
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0
    )


def train_gru(
    X_train,
    y_train,
    tau,
    epochs,
    X_val=None,
    y_val=None,
    fixed_lr_schedule=None
):

    model = GRUHead(
        X_train.shape[-1]
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-5
    )

    train_loader = make_loader(
        X_train,
        y_train,
        shuffle=False
    )

    use_validation = (
        X_val is not None
        and y_val is not None
    )

    if use_validation:
        val_loader = make_loader(
            X_val,
            y_val
        )

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    patience_counter = 0

    history = []

    for epoch in range(1, epochs + 1):

        if fixed_lr_schedule is not None:
            for group in optimizer.param_groups:
                group["lr"] = fixed_lr_schedule[epoch - 1]

        current_lr = optimizer.param_groups[0]["lr"]

        model.train()

        train_sum = 0.0
        train_count = 0

        for xb, yb in train_loader:

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()

            prediction = model(xb)

            loss = quantile_loss(
                prediction,
                yb,
                tau
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0
            )

            optimizer.step()

            train_sum += loss.item() * len(xb)
            train_count += len(xb)

        train_loss = train_sum / train_count

        val_loss = np.nan

        if use_validation:

            model.eval()

            val_sum = 0.0
            val_count = 0

            with torch.no_grad():

                for xb, yb in val_loader:

                    xb = xb.to(DEVICE)
                    yb = yb.to(DEVICE)

                    prediction = model(xb)

                    loss = quantile_loss(
                        prediction,
                        yb,
                        tau
                    )

                    val_sum += loss.item() * len(xb)
                    val_count += len(xb)

            val_loss = val_sum / val_count

            scheduler.step(val_loss)

            if val_loss < best_loss - MIN_DELTA:

                best_loss = val_loss
                best_epoch = epoch

                best_state = copy.deepcopy(
                    model.state_dict()
                )

                patience_counter = 0

            else:
                patience_counter += 1

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "learning_rate": current_lr,
        })

        if use_validation:
            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"Train={train_loss:.6f} | "
                f"Val={val_loss:.6f} | "
                f"LR={current_lr:.6f}"
            )
        elif epoch == 1 or epoch % 10 == 0:
            print(
                f"Refit epoch {epoch:03d}/{epochs} | "
                f"Train={train_loss:.6f}"
            )

        if (
            use_validation
            and patience_counter >= PATIENCE
        ):
            print(f"Early stopping at epoch {epoch}.")
            break

    if use_validation:

        if best_state is None:
            raise RuntimeError(
                "No valid GRU checkpoint selected."
            )

        model.load_state_dict(best_state)

    else:
        best_epoch = epochs

    model.eval()

    return (
        model,
        pd.DataFrame(history),
        best_epoch,
        best_loss
    )


# ============================================================
# PREDICTION
# ============================================================

def predict_sequences(model, X, target_cap):

    predictions = []

    model.eval()

    with torch.no_grad():

        for start in range(0, len(X), BATCH_SIZE):

            xb = torch.from_numpy(
                X[start:start + BATCH_SIZE]
            ).to(DEVICE)

            pred = model(xb).squeeze(-1)

            predictions.append(
                pred.cpu().numpy()
            )

    return (
        np.concatenate(predictions)
        * target_cap
    )


# ============================================================
# PERFORMANCE FIGURES
# ============================================================

def performance_figures(
    route_label,
    output_dir,
    history,
    best_epoch,
    actual,
    predicted,
    tau
):

    errors = predicted - actual
    abs_errors = np.abs(errors)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        history["epoch"],
        history["train_loss"],
        label="Training"
    )

    ax.plot(
        history["epoch"],
        history["validation_loss"],
        label="Validation"
    )

    ax.axvline(
        best_epoch,
        color="red",
        linestyle="--",
        label=f"Selected epoch = {best_epoch}"
    )

    ax.set_title(
        f"Graph-Enhanced GRU — {route_label}\n"
        "Chronological Training and Validation"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel(
        f"Quantile Loss (Normalized Target, τ={tau:.2f})"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig, output_dir, "01_training_curve.png"
    )

    # Predicted versus actual.
    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(
        actual,
        predicted,
        s=14,
        alpha=0.45
    )

    maximum = max(
        float(actual.max()),
        float(predicted.max())
    )

    ax.plot(
        [0, maximum],
        [0, maximum],
        "r--",
        label="Perfect prediction"
    )

    ax.set_title(
        f"Graph-Enhanced GRU — {route_label}\n"
        "Predicted vs. Actual Delay"
    )

    ax.set_xlabel("Actual delay (sec)")
    ax.set_ylabel("Predicted delay (sec)")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig, output_dir, "02_predicted_vs_actual.png"
    )

    # Signed prediction errors.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        errors,
        bins=60,
        edgecolor="white"
    )

    ax.axvline(
        0,
        color="red",
        linestyle="--"
    )

    ax.set_title(
        f"Graph-Enhanced GRU — {route_label}\n"
        "Signed Prediction Errors"
    )

    ax.set_xlabel(
        "Prediction error (predicted − actual, sec)"
    )

    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig, output_dir, "03_error_distribution.png"
    )

    # Absolute prediction errors.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        abs_errors,
        bins=60,
        edgecolor="white"
    )

    ax.set_title(
        f"Graph-Enhanced GRU — {route_label}\n"
        "Absolute Prediction Errors"
    )

    ax.set_xlabel("Absolute error (sec)")
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "04_absolute_error_distribution.png"
    )

    # Zoomed absolute errors.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        abs_errors[abs_errors <= 600],
        bins=60,
        range=(0, 600),
        edgecolor="white"
    )

    ax.set_title(
        f"Graph-Enhanced GRU — {route_label}\n"
        "Absolute Errors (0–600 sec)"
    )

    ax.set_xlabel("Absolute error (sec)")
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "05_error_distribution_600s.png"
    )


# ============================================================
# GCN EMBEDDING VISUALIZATION
# ============================================================

def plot_embeddings(
    graph,
    embeddings,
    route_label,
    output_dir
):

    # Exclude artificial fallback embedding from PCA.
    known_embeddings = embeddings[:-1]

    if len(known_embeddings) < 2:
        print("PCA skipped: insufficient graph nodes.")
        return

    if np.allclose(
        known_embeddings.std(axis=0),
        0
    ):
        print("PCA skipped: no embedding variance.")
        return

    pca = PCA(
        n_components=2,
        random_state=SEED
    )

    coordinates = pca.fit_transform(
        known_embeddings
    )

    node_table = graph["node_table"].copy()

    node_table["PC1"] = coordinates[:, 0]
    node_table["PC2"] = coordinates[:, 1]

    node_table.to_csv(
        output_dir / "gcn_embedding_pca.csv",
        index=False
    )

    labeled = node_table[
        "has_training_label"
    ].to_numpy(dtype=bool)

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(
        coordinates[~labeled, 0],
        coordinates[~labeled, 1],
        color="lightgray",
        edgecolors="gray",
        s=45,
        label="Unlabelled training stops"
    )

    scatter = ax.scatter(
        coordinates[labeled, 0],
        coordinates[labeled, 1],
        c=node_table.loc[
            labeled,
            "mean_delay_seconds"
        ],
        cmap="viridis",
        s=75,
        edgecolors="black",
        linewidths=0.4,
        label="Supervised training stops"
    )

    fallback = pca.transform(
        embeddings[-1:]
    )

    ax.scatter(
        fallback[0, 0],
        fallback[0, 1],
        marker="X",
        color="red",
        s=90,
        label="Unknown-stop fallback"
    )

    fig.colorbar(
        scatter,
        ax=ax,
        label="Mean training delay (sec)"
    )

    ax.set_title(
        f"GCN Stop Embeddings — {route_label}"
    )

    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "06_gcn_embedding_pca.png"
    )


# ============================================================
# TEMPORAL SHAP
# ============================================================

def temporal_shap(
    model,
    X_train,
    X_test,
    target_cap,
    route_label,
    output_dir
):

    import shap

    print("\nRunning temporal SHAP...")

    rng = np.random.default_rng(SEED)

    bg_indices = rng.choice(
        len(X_train),
        size=min(SHAP_BACKGROUND, len(X_train)),
        replace=False
    )

    exp_indices = rng.choice(
        len(X_test),
        size=min(SHAP_EXAMPLES, len(X_test)),
        replace=False
    )

    model_cpu = copy.deepcopy(
        model
    ).cpu().eval()

    background = torch.from_numpy(
        X_train[bg_indices]
    )

    examples = torch.from_numpy(
        X_test[exp_indices]
    )

    explainer = shap.GradientExplainer(
        model_cpu,
        background
    )

    values = explainer.shap_values(
        examples,
        nsamples=SHAP_NSAMPLES,
        rseed=SEED
    )

    if isinstance(values, list):
        values = values[0]

    values = np.asarray(values)

    if (
        values.ndim == 4
        and values.shape[-1] == 1
    ):
        values = values[..., 0]

    if values.shape != tuple(examples.shape):
        raise ValueError(
            f"Unexpected SHAP shape: {values.shape}"
        )

    # Convert normalized attribution values into seconds.
    values = values * target_cap

    tabular = values[:, :, :len(FEATURES)]
    embedding = values[:, :, len(FEATURES):]

    # Sum signed embedding attributions before taking
    # absolute values for grouped net contribution.
    grouped_embedding = embedding.sum(
        axis=2,
        keepdims=True
    )

    grouped = np.concatenate(
        [tabular, grouped_embedding],
        axis=2
    )

    names = FEATURES + ["GCN embedding (grouped)"]

    importance = pd.DataFrame({
        "feature": names,
        "mean_abs_shap_seconds": np.abs(
            grouped
        ).mean(axis=(0, 1)),
    }).sort_values(
        "mean_abs_shap_seconds",
        ascending=False
    )

    importance.to_csv(
        output_dir / "shap_feature_importance.csv",
        index=False
    )

    print(importance.to_string(index=False))

    # Feature importance.
    plot_data = importance.sort_values(
        "mean_abs_shap_seconds"
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.barh(
        plot_data["feature"],
        plot_data["mean_abs_shap_seconds"]
    )

    ax.set_title(
        f"Graph-Enhanced GRU — {route_label}\n"
        "Temporal SHAP Feature Importance"
    )

    ax.set_xlabel("Mean |SHAP| (sec)")
    ax.grid(axis="x", alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "07_shap_feature_importance.png"
    )

    # Timestep importance.
    timestep_importance = np.abs(
        grouped
    ).sum(axis=2).mean(axis=0)

    timestep_labels = [
        f"t-{WINDOW - 1 - i}"
        if i < WINDOW - 1 else "t"
        for i in range(WINDOW)
    ]

    pd.DataFrame({
        "timestep": timestep_labels,
        "mean_total_abs_shap_seconds": timestep_importance,
    }).to_csv(
        output_dir / "shap_timestep_importance.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        timestep_labels,
        timestep_importance
    )

    ax.set_title(
        f"Graph-Enhanced GRU — {route_label}\n"
        "SHAP Importance by Timestep"
    )

    ax.set_xlabel("Sequence timestep")
    ax.set_ylabel("Mean total |SHAP| (sec)")
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "08_shap_timestep_importance.png"
    )

    # Local explanation.
    local = grouped[0].T

    local_df = pd.DataFrame(
        local,
        index=names,
        columns=timestep_labels
    )

    local_df.to_csv(
        output_dir / "shap_local_example.csv"
    )

    vmax = max(
        float(np.abs(local).max()),
        1e-8
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    heatmap = ax.imshow(
        local,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax
    )

    ax.set_xticks(
        np.arange(WINDOW),
        timestep_labels
    )

    ax.set_yticks(
        np.arange(len(names)),
        names
    )

    ax.set_title(
        f"Graph-Enhanced GRU — {route_label}\n"
        "Local Temporal SHAP Explanation"
    )

    fig.colorbar(
        heatmap,
        ax=ax,
        label="SHAP contribution (sec)"
    )

    save_figure(
        fig,
        output_dir,
        "09_shap_local_heatmap.png"
    )

    # Individual embedding dimensions.
    embedding_importance = np.abs(
        embedding
    ).mean(axis=(0, 1))

    embedding_df = pd.DataFrame({
        "embedding_dimension": np.arange(EMB_DIM),
        "mean_abs_shap_seconds": embedding_importance,
    }).sort_values(
        "mean_abs_shap_seconds",
        ascending=False
    )

    embedding_df.to_csv(
        output_dir / "shap_embedding_dimensions.csv",
        index=False
    )

    top = embedding_df.head(10).sort_values(
        "mean_abs_shap_seconds"
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.barh(
        [
            f"Embedding {i}"
            for i in top["embedding_dimension"]
        ],
        top["mean_abs_shap_seconds"]
    )

    ax.set_title(
        f"GCN Embedding Contributions — {route_label}"
    )

    ax.set_xlabel("Mean |SHAP| (sec)")

    save_figure(
        fig,
        output_dir,
        "10_shap_embedding_components.png"
    )


# ============================================================
# GNNEXPLAINER
# ============================================================

class GCNExplanationWrapper(nn.Module):

    def __init__(self, gcn):
        super().__init__()
        self.gcn = gcn

    def forward(self, x, edge_index):

        _, prediction = self.gcn(
            edge_index
        )

        return prediction


def explain_graph(
    gcn,
    graph,
    route_label,
    output_dir
):

    print("\nRunning GNNExplainer...")

    node_table = graph["node_table"].copy()

    supervised = node_table.loc[
        node_table["has_training_label"]
    ]

    center = int(
        supervised.loc[
            supervised[
                "mean_delay_seconds"
            ].idxmax(),
            "node_idx"
        ]
    )

    center_stop = int(
        node_table.loc[
            node_table["node_idx"].eq(center),
            STOP_COL
        ].iloc[0]
    )

    edge_index = graph["edge_index"].to(DEVICE)

    if edge_index.shape[1] == 0:
        print("GNNExplainer skipped: no graph edges.")
        return

    wrapper = GCNExplanationWrapper(
        gcn
    ).to(DEVICE).eval()

    x_dummy = torch.zeros(
        (len(node_table), 1),
        dtype=torch.float32,
        device=DEVICE
    )

    explainer = Explainer(
        model=wrapper,
        algorithm=GNNExplainer(
            epochs=GNN_EXPLAINER_EPOCHS
        ),
        explanation_type="model",
        model_config=dict(
            mode="regression",
            task_level="node",
            return_type="raw"
        ),
        node_mask_type=None,
        edge_mask_type="object"
    )

    explanation = explainer(
        x_dummy,
        edge_index,
        index=center
    )

    edge_mask = (
        explanation.edge_mask
        .detach()
        .cpu()
        .numpy()
    )

    subset, _, _, sub_edge_mask = k_hop_subgraph(
        center,
        num_hops=2,
        edge_index=graph["edge_index"],
        relabel_nodes=False
    )

    selected_edges = graph[
        "edge_index"
    ][:, sub_edge_mask].numpy().T

    selected_weights = edge_mask[
        sub_edge_mask.numpy()
    ]

    lookup = node_table.set_index("node_idx")

    edge_rows = []

    for (u, v), weight in zip(
        selected_edges,
        selected_weights
    ):

        u = int(u)
        v = int(v)

        if u == v:
            continue

        from_row = lookup.loc[u]
        to_row = lookup.loc[v]

        edge_rows.append({
            "from_node": u,
            "to_node": v,
            "from_stop": int(from_row[STOP_COL]),
            "to_stop": int(to_row[STOP_COL]),
            "from_name": from_row["Mapped_Stop_Name"],
            "to_name": to_row["Mapped_Stop_Name"],
            "importance": float(weight),
        })

    if not edge_rows:
        print("No explainable neighboring edges.")
        return

    edge_df = pd.DataFrame(
        edge_rows
    ).sort_values(
        "importance",
        ascending=False
    )

    edge_df.to_csv(
        output_dir / "gnn_explainer_edges.csv",
        index=False
    )

    explained_nodes = node_table.loc[
        node_table["node_idx"].isin(
            subset.numpy()
        )
    ].copy()

    explained_nodes["is_explained_stop"] = (
        explained_nodes["node_idx"].eq(center)
    )

    explained_nodes.to_csv(
        output_dir / "gnn_explainer_nodes.csv",
        index=False
    )

    print(f"Explained stop: {center_stop}")

    print(
        edge_df[
            [
                "from_stop",
                "to_stop",
                "importance",
            ]
        ].head(10).to_string(index=False)
    )

    # Combine opposite directions by mean importance.
    # This avoids inflating scores through summation.
    pair_df = edge_df.copy()

    pair_df["node_a"] = np.minimum(
        pair_df["from_node"],
        pair_df["to_node"]
    )

    pair_df["node_b"] = np.maximum(
        pair_df["from_node"],
        pair_df["to_node"]
    )

    pairs = pair_df.groupby(
        ["node_a", "node_b"],
        as_index=False
    ).agg(
        importance=("importance", "mean")
    )

    pairs["stop_a"] = pairs["node_a"].map(
        lookup[STOP_COL]
    )

    pairs["stop_b"] = pairs["node_b"].map(
        lookup[STOP_COL]
    )

    pairs = pairs.sort_values(
        "importance",
        ascending=False
    )

    pairs.to_csv(
        output_dir / "graph_corridors_ranked.csv",
        index=False
    )

    # --------------------------------------------------------
    # Topological subgraph
    # --------------------------------------------------------

    G = nx.Graph()

    G.add_nodes_from(
        explained_nodes["node_idx"].tolist()
    )

    for row in pairs.itertuples(index=False):

        G.add_edge(
            int(row.node_a),
            int(row.node_b),
            weight=float(row.importance)
        )

    pos = nx.spring_layout(
        G,
        seed=SEED
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    weights = [
        G[u][v]["weight"]
        for u, v in G.edges()
    ]

    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        edge_color=weights,
        edge_cmap=plt.cm.viridis,
        edge_vmin=0,
        edge_vmax=1,
        width=[
            1 + 5 * w for w in weights
        ]
    )

    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_color=[
            "salmon" if n == center
            else "lightblue"
            for n in G.nodes()
        ],
        node_size=350,
        edgecolors="black"
    )

    nx.draw_networkx_labels(
        G,
        pos,
        labels={
            n: str(int(lookup.loc[n, STOP_COL]))
            for n in G.nodes()
        },
        font_size=8,
        ax=ax
    )

    scalar = plt.cm.ScalarMappable(
        cmap="viridis",
        norm=plt.Normalize(0, 1)
    )

    fig.colorbar(
        scalar,
        ax=ax,
        label="Mean edge-mask importance"
    )

    ax.set_title(
        f"GCN Encoder Explanation — {route_label}\n"
        f"Two-hop neighborhood of stop {center_stop}"
    )

    ax.axis("off")

    save_figure(
        fig,
        output_dir,
        "11_gnn_explainer_subgraph.png"
    )

    # --------------------------------------------------------
    # Geographical graph connections
    # --------------------------------------------------------

    segments = []
    importance = []

    for row in pairs.itertuples(index=False):

        a = lookup.loc[int(row.node_a)]
        b = lookup.loc[int(row.node_b)]

        coords = np.array([
            [
                a["Stop_Longitude"],
                a["Stop_Latitude"],
            ],
            [
                b["Stop_Longitude"],
                b["Stop_Latitude"],
            ],
        ], dtype=float)

        if not np.isfinite(coords).all():
            continue

        segments.append(coords)
        importance.append(float(row.importance))

    if not segments:
        print("Geographical map skipped: no valid coordinates.")
        return

    fig, ax = plt.subplots(figsize=(10, 8))

    collection = LineCollection(
        segments,
        cmap="viridis",
        norm=plt.Normalize(0, 1),
        linewidths=[
            1.5 + 6 * w for w in importance
        ],
        alpha=0.9
    )

    collection.set_array(
        np.asarray(importance)
    )

    ax.add_collection(collection)

    geo = explained_nodes.dropna(
        subset=[
            "Stop_Longitude",
            "Stop_Latitude",
        ]
    )

    ax.scatter(
        geo["Stop_Longitude"],
        geo["Stop_Latitude"],
        s=45,
        color="lightblue",
        edgecolors="black",
        zorder=3
    )

    center_geo = geo.loc[
        geo["node_idx"].eq(center)
    ]

    if not center_geo.empty:

        ax.scatter(
            center_geo["Stop_Longitude"],
            center_geo["Stop_Latitude"],
            s=110,
            color="salmon",
            edgecolors="black",
            zorder=4,
            label="Explained stop"
        )

        ax.legend()

    top_pairs = pairs.head(6)

    important_nodes = set(
        top_pairs["node_a"]
    ) | set(
        top_pairs["node_b"]
    )

    important_nodes.add(center)

    for row in geo.iterrows():

        record = row[1]

        if record["node_idx"] not in important_nodes:
            continue

        ax.annotate(
            str(int(record[STOP_COL])),
            (
                record["Stop_Longitude"],
                record["Stop_Latitude"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    ax.autoscale()

    mean_lat = geo["Stop_Latitude"].mean()

    if np.isfinite(mean_lat):
        ax.set_aspect(
            1 / np.cos(np.radians(mean_lat))
        )

    fig.colorbar(
        collection,
        ax=ax,
        label="Mean edge-mask importance"
    )

    ax.set_title(
        f"Important GCN Connections — {route_label}\n"
        "Straight-line stop connections, not road trajectories"
    )

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "12_graph_corridor_map.png"
    )


# ============================================================
# ROUTE TRAINING AND EVALUATION
# ============================================================

def run_route(base_data, route_label):

    set_seed()

    route_name = ROUTES[route_label]

    output_dir = OUTPUT_ROOT / (
        route_label.upper().replace(" ", "_")
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 70)
    print(f"GRAPH-ENHANCED GRU — {route_label}")
    print(route_name)
    print("=" * 70)

    route_data = base_data.loc[
        base_data[ROUTE_COL].eq(route_name)
    ].copy()

    route_data = route_data.sort_values(
        TIME_COL,
        kind="mergesort"
    )

    development = route_data.loc[
        route_data[TIME_COL] < TEST_START
    ].copy()

    holdout = route_data.loc[
        route_data[TIME_COL] >= TEST_START
    ].copy()

    if development.empty or holdout.empty:
        raise ValueError(
            f"Empty development or holdout: {route_label}"
        )

    print(f"Device: {DEVICE}")
    print(f"Window length: {WINDOW}")
    print(f"Tabular features: {len(FEATURES)}")
    print(f"Embedding dimensions: {EMB_DIM}")
    print(f"Combined input: {len(FEATURES) + EMB_DIM}")

    print("\n--- Operational Dataset ---")
    print(f"Total events: {len(route_data):,}")
    print(f"Development events: {len(development):,}")
    print(f"Holdout events: {len(holdout):,}")

    # --------------------------------------------------------
    # Internal chronological validation
    # --------------------------------------------------------

    split_idx = int(
        len(development)
        * (1 - VALIDATION_FRACTION)
    )

    validation_start = development.iloc[
        split_idx
    ][TIME_COL]

    internal_train = development.loc[
        development[TIME_COL] < validation_start
    ].copy()

    validation = development.loc[
        development[TIME_COL] >= validation_start
    ].copy()

    print("\n--- Internal Chronological Split ---")

    print(
        f"Internal training events: "
        f"{len(internal_train):,}"
    )

    print(
        f"Validation events: "
        f"{len(validation):,}"
    )

    print(f"Validation starts: {validation_start}")

    internal_cap = fit_target_cap(
        internal_train
    )

    (
        internal_fe,
        validation_fe,
        internal_tab,
        validation_tab
    ) = prepare_partitions(
        internal_train,
        validation
    )

    print("\n--- Internal GCN Training ---")

    internal_graph = build_route_graph(
        internal_fe,
        internal_cap
    )

    (
        internal_gcn,
        internal_embeddings,
        internal_gcn_history
    ) = train_gcn(
        internal_graph
    )

    (
        X_internal,
        y_internal,
        _,
        internal_coverage
    ) = build_sequences(
        internal_fe,
        internal_tab,
        internal_graph,
        internal_embeddings,
        internal_cap,
        "internal_train"
    )

    (
        X_val,
        y_val,
        _,
        validation_coverage
    ) = build_sequences(
        validation_fe,
        validation_tab,
        internal_graph,
        internal_embeddings,
        internal_cap,
        "validation"
    )

    tau, zero_share = choose_tau(
        y_internal
    )

    print("\n--- Validation-Based GRU Training ---")

    (
        internal_gru,
        history,
        best_epoch,
        best_val_loss
    ) = train_gru(
        X_internal,
        y_internal,
        tau,
        EPOCHS_GRU,
        X_val,
        y_val
    )

    history.to_csv(
        output_dir / "training_curve.csv",
        index=False
    )

    internal_gcn_history.to_csv(
        output_dir / "internal_gcn_training.csv",
        index=False
    )

    print(f"Selected epoch: {best_epoch}")
    print(
        f"Best validation quantile loss: "
        f"{best_val_loss:.6f}"
    )

    selected_lr_schedule = (
        history["learning_rate"]
        .iloc[:best_epoch]
        .tolist()
    )

    # --------------------------------------------------------
    # Final refit on complete development period
    # --------------------------------------------------------

    print("\n--- Final Development Refit ---")

    set_seed()

    target_cap = fit_target_cap(
        development
    )

    (
        development_fe,
        holdout_fe,
        development_tab,
        holdout_tab
    ) = prepare_partitions(
        development,
        holdout
    )

    final_graph = build_route_graph(
        development_fe,
        target_cap
    )

    (
        final_gcn,
        final_embeddings,
        final_gcn_history
    ) = train_gcn(
        final_graph
    )

    (
        X_train,
        y_train,
        train_metadata,
        train_coverage
    ) = build_sequences(
        development_fe,
        development_tab,
        final_graph,
        final_embeddings,
        target_cap,
        "development"
    )

    (
        X_test,
        y_test,
        test_metadata,
        test_coverage
    ) = build_sequences(
        holdout_fe,
        holdout_tab,
        final_graph,
        final_embeddings,
        target_cap,
        "holdout"
    )

    # Preserve the quantile selected using internal training.
    # Reuse the validation-selected epoch count and LR schedule.
    (
        final_gru,
        refit_history,
        _,
        _
    ) = train_gru(
        X_train,
        y_train,
        tau,
        best_epoch,
        fixed_lr_schedule=selected_lr_schedule
    )

    # --------------------------------------------------------
    # Holdout evaluation
    # --------------------------------------------------------

    actual = y_test.astype(
        np.float64
    ) * target_cap

    predicted = predict_sequences(
        final_gru,
        X_test,
        target_cap
    ).astype(np.float64)

    errors = predicted - actual
    abs_errors = np.abs(errors)

    mae = mean_absolute_error(
        actual,
        predicted
    )

    mse = mean_squared_error(
        actual,
        predicted
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        actual,
        predicted
    )

    metrics = {
        "model": "Graph-Enhanced GRU",
        "route_label": route_label,
        "route_name": route_name,
        "window_length": WINDOW,
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "eligible_train_stops": train_coverage[
            "eligible_targets"
        ],
        "eligible_test_stops": test_coverage[
            "eligible_targets"
        ],
        "train_coverage_pct": train_coverage[
            "coverage_pct"
        ],
        "test_coverage_pct": test_coverage[
            "coverage_pct"
        ],
        "target_cap_seconds": target_cap,
        "best_epoch": best_epoch,
        "best_validation_quantile_loss": best_val_loss,
        "quantile_tau": tau,
        "graph_nodes": len(final_graph["stop2idx"]),
        "graph_directed_edges": int(
            final_graph["edge_index"].shape[1]
        ),
        "graph_labeled_nodes": int(
            final_graph["node_mask"].sum()
        ),
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2": float(r2),
        "mean_signed_error": float(errors.mean()),
    }

    print("\n--- HOLDOUT PERFORMANCE ---")
    print(f"MAE:  {mae:.4f} sec")
    print(f"MSE:  {mse:.4f} sec²")
    print(f"RMSE: {rmse:.4f} sec")
    print(f"R²:   {r2:.4f}")

    percentiles = [50, 75, 90, 95, 99]

    error_percentiles = pd.DataFrame({
        "percentile": percentiles,
        "absolute_error_seconds": np.percentile(
            abs_errors,
            percentiles
        ),
    })

    print("\nAbsolute error percentiles:")
    print(
        error_percentiles.round(2)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # Save numerical outputs
    # --------------------------------------------------------

    pd.DataFrame([metrics]).to_csv(
        output_dir / "metrics.csv",
        index=False
    )

    error_percentiles.to_csv(
        output_dir / "error_percentiles.csv",
        index=False
    )

    coverage_df = pd.DataFrame([
        internal_coverage,
        validation_coverage,
        train_coverage,
        test_coverage,
    ])

    coverage_df.to_csv(
        output_dir / "sequence_coverage.csv",
        index=False
    )

    refit_history.to_csv(
        output_dir / "final_refit_curve.csv",
        index=False
    )

    final_gcn_history.to_csv(
        output_dir / "final_gcn_training.csv",
        index=False
    )

    final_graph["node_table"].to_csv(
        output_dir / "graph_nodes.csv",
        index=False
    )

    final_graph["transition_counts"].to_csv(
        output_dir / "graph_transition_counts.csv",
        index=False
    )

    # Local evaluation file for future common-sample
    # model comparisons. Do not publish without permission.
    test_metadata["actual_delay_seconds"] = actual
    test_metadata["predicted_delay_seconds"] = predicted
    test_metadata["signed_error_seconds"] = errors
    test_metadata["absolute_error_seconds"] = abs_errors

    test_metadata.to_csv(
        output_dir / "holdout_predictions_local.csv",
        index=False
    )

    config = {
        "dataset": str(CSV_PATH),
        "route": route_name,
        "test_start": str(TEST_START),
        "validation_start": str(validation_start),
        "validation_fraction": VALIDATION_FRACTION,
        "features": FEATURES,
        "window": WINDOW,
        "embedding_dimensions": EMB_DIM,
        "hidden_size": HIDDEN,
        "gcn_epochs": EPOCHS_GCN,
        "maximum_gru_epochs": EPOCHS_GRU,
        "selected_epoch": best_epoch,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "internal_target_cap": internal_cap,
        "final_target_cap": target_cap,
        "quantile_tau": tau,
        "internal_training_zero_share": zero_share,
        "target_quantile_cap": TARGET_QUANTILE,
        "graph_type": "unique bidirectional within-trip edges",
        "unknown_stop_policy": "mean training embedding",
        "gcn_supervision": "observed training stop means only",
        "target_scope": STOP_TARGETS,
        "evaluation": "capped observed stop delays",
        "prediction_type": "conditional quantile estimate",
        "embedding_training": "supervised in-sample stop means",
    }

    with open(
        output_dir / "model_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            config,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Save model weights and graph representation.
    torch.save(
        {
            "gcn_state_dict": final_gcn.state_dict(),
            "gru_state_dict": final_gru.state_dict(),
            "edge_index": final_graph["edge_index"],
            "stop2idx": final_graph["stop2idx"],
            "embeddings": torch.from_numpy(
                final_embeddings
            ),
            "config": config,
        },
        output_dir / "graph_gru_weights.pt"
    )

    # --------------------------------------------------------
    # Figures
    # --------------------------------------------------------

    performance_figures(
        route_label,
        output_dir,
        history,
        best_epoch,
        actual,
        predicted,
        tau
    )

    plot_embeddings(
        final_graph,
        final_embeddings,
        route_label,
        output_dir
    )

    # Explainability failures are recorded separately.
    explanation_status = {}

    if RUN_SHAP:

        try:
            temporal_shap(
                final_gru,
                X_train,
                X_test,
                target_cap,
                route_label,
                output_dir
            )

            explanation_status["SHAP"] = "completed"

        except Exception as error:

            explanation_status["SHAP"] = repr(error)

            logging.exception(
                "Temporal SHAP failed for %s",
                route_label
            )

    if RUN_GNN_EXPLAINER:

        try:
            explain_graph(
                final_gcn,
                final_graph,
                route_label,
                output_dir
            )

            explanation_status["GNNExplainer"] = (
                "completed or no explainable edges"
            )

        except Exception as error:

            explanation_status["GNNExplainer"] = repr(error)

            logging.exception(
                "GNNExplainer failed for %s",
                route_label
            )

    with open(
        output_dir / "explanation_status.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            explanation_status,
            file,
            indent=4
        )

    print("\n--- Sequence Coverage ---")

    print(
        coverage_df.round(2)
        .to_string(index=False)
    )

    print(f"\nResults saved to: {output_dir.resolve()}")

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():

    print(f"PyTorch version: {torch.__version__}")
    print(f"Using device: {DEVICE}")

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    if selected_route_label == "All":
        selected_routes = list(ROUTES)

    elif selected_route_label in ROUTES:
        selected_routes = [selected_route_label]

    else:
        raise ValueError(
            f"Invalid route selection: "
            f"{selected_route_label}"
        )

    base_data = load_data()

    all_metrics = []

    for route_label in selected_routes:

        metrics = run_route(
            base_data,
            route_label
        )

        all_metrics.append(metrics)

        pd.DataFrame(all_metrics).to_csv(
            OUTPUT_ROOT / "all_routes_metrics.csv",
            index=False
        )

    summary = pd.DataFrame(all_metrics)

    print("\n" + "=" * 70)
    print("GRAPH-ENHANCED GRU — FINAL SUMMARY")
    print("=" * 70)

    print(
        summary[
            [
                "route_label",
                "train_samples",
                "test_samples",
                "test_coverage_pct",
                "quantile_tau",
                "MAE",
                "MSE",
                "RMSE",
                "R2",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nGraph-Enhanced GRU execution completed.")


if __name__ == "__main__":
    main()
