
"""
LSTM / GRU for AMT Genoa bus delay prediction.

Methodology:
    - Fixed chronological holdout from 2023-10-10.
    - Chronological internal training/validation split.
    - All operational events retained for feature engineering.
    - Sequences constructed within Bus_Trip_ID.
    - Only observed stop-ending windows used for supervision.
    - Consistent 12-feature specification.
    - Training-only target capping, imputation and scaling.
    - Huber loss, Adam optimizer and gradient clipping.
    - Validation-based early stopping.
    - Final refit on the complete development period.
    - Temporal SHAP explainability.
    - Explicit sequence coverage reporting.

Input:
    monthly_processed_bus_data.csv

Dependency:
    Bus_data_cleaning_and_mapping.py

Output:
    results/models/LSTM/ROUTE_1/
    results/models/LSTM/ROUTE_2/
    results/models/LSTM/ROUTE_3/

The original dataset is not modified.
"""

import copy
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from bus_data_cleaning_and_mapping import feature_engineering


# ============================================================
# 1. Configuration
# ============================================================

CSV_PATH = Path("monthly_processed_bus_data.csv")

TIME_COL = "event date and time"
TARGET_COL = "Delay(sec)"
EVENT_COL = "event type (EN)"
ROUTE_COL = "Route_Name"
TRIP_COL = "Bus_Trip_ID"

ROUTES = {
    "Route 1": "DANTE --> ROTONDA",
    "Route 2": "S.EUSEBIO --> THAON DI REVEL",
    "Route 3": "S.F. DA PAOLA --> VANNUCCI",
}

# Options: "All", "Route 1", "Route 2", "Route 3"
selected_route_label = "All"

TEST_START = pd.Timestamp("2023-10-10 00:00:00")

STOP_TARGETS = [
    "Stop (scheduled)",
    "Stop (unscheduled)",
]

VALID_EVENTS = [
    "Arrive at terminal",
    "Leave terminal",
    "Pass by",
    "Stop (scheduled)",
    "Stop (unscheduled)",
    "Stop (off-route)",
]

TARGET_QUANTILE = 0.99
VALIDATION_FRACTION = 0.15

# Model configuration
RNN_TYPE = "LSTM"           # "LSTM" or "GRU"
WINDOW = 6
HIDDEN_SIZE = 64
NUM_LAYERS = 1
DROPOUT = 0.2

EPOCHS = 100
BATCH_SIZE = 128
SEED = 123

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
HUBER_BETA = 0.1
GRAD_CLIP = 5.0

PATIENCE = 10
MIN_DELTA = 1e-5

LR_FACTOR = 0.5
LR_PATIENCE = 3
MIN_LR = 1e-5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_ROOT = Path("results/models") / RNN_TYPE.upper()

# SHAP configuration
RUN_SHAP = True
SHAP_BACKGROUND_SIZE = 200
SHAP_SAMPLE_SIZE = 200
SHAP_NSAMPLES = 200

SHOW_PLOTS = False
FIGURE_DPI = 300

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s",
)


# ============================================================
# 2. Final feature specification
# ============================================================

CONT_NUM_FEATURES = [
    "Time from the departure of the trip (sec)",
    "Event_hour",
    "Lag_1_Delay",
    "Lag_2_Delay",
    "Route_Progress",
    "Beeline_Dist_From_Prev_m",
    "LagMean_3",
    "LagStd_3",
]

BIN_FEATURES = [
    "Is_Rush_Hour",
    "Is_Raining",
    "Is_Windy",
    "Is_Weekend",
]

FEATURES = CONT_NUM_FEATURES + BIN_FEATURES


# ============================================================
# 3. Reproducibility and figure saving
# ============================================================

def set_seed(seed=SEED):

    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_figure(filename, output_dir):

    plt.tight_layout()

    plt.savefig(
        output_dir / filename,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )

    if SHOW_PLOTS:
        plt.show()

    plt.close()


# ============================================================
# 4. Load operational data
# ============================================================

def load_data():

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {CSV_PATH.resolve()}"
        )

    logging.info("Loading dataset...")

    df = pd.read_csv(
        CSV_PATH,
        low_memory=False,
    )

    logging.info(
        "Loaded AVL events: %s",
        f"{len(df):,}",
    )

    required_columns = [
        TIME_COL,
        TARGET_COL,
        EVENT_COL,
        ROUTE_COL,
        "Bus id number",
        "Block number",
        "Trip sequence",
        "Stop ID",
        "AMT Bus stop code",
        "Stop_Latitude",
        "Stop_Longitude",
        "Time from the departure of the trip (sec)",
        "Is_Raining",
        "Is_Windy",
    ]

    missing = [
        c for c in required_columns
        if c not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing required columns: {missing}"
        )

    df[TIME_COL] = pd.to_datetime(
        df[TIME_COL],
        errors="coerce",
    )

    df[TARGET_COL] = pd.to_numeric(
        df[TARGET_COL],
        errors="coerce",
    ).replace([np.inf, -np.inf], np.nan)

    logging.info(
        "Invalid timestamps: %s",
        f"{df[TIME_COL].isna().sum():,}",
    )

    # Remove invalid timestamps only.
    # Preserve missing delays for feature engineering.
    df = df.dropna(subset=[TIME_COL])

    df = df.loc[
        df[ROUTE_COL].isin(ROUTES.values())
        & df[EVENT_COL].isin(VALID_EVENTS)
    ].copy()

    df["Event_hour"] = (
        df[TIME_COL].dt.hour.astype("int8")
    )

    df["Is_Weekend"] = (
        df[TIME_COL].dt.dayofweek >= 5
    ).astype("int8")

    df = df.sort_values(
        TIME_COL,
        kind="mergesort",
    ).reset_index(drop=True)

    # Stable row identifier for common-sample comparisons.
    df["_Event_Row_ID"] = np.arange(
        len(df),
        dtype=np.int64,
    )

    logging.info(
        "Operational events: %s",
        f"{len(df):,}",
    )

    logging.info(
        "Missing delays retained for FE: %s",
        f"{df[TARGET_COL].isna().sum():,}",
    )

    return df


# ============================================================
# 5. Chronological validation split
# ============================================================

def split_development(development_raw):

    timestamps = (
        development_raw[TIME_COL]
        .drop_duplicates()
        .sort_values()
        .to_numpy()
    )

    if len(timestamps) < 2:
        raise ValueError(
            "Insufficient timestamps for validation."
        )

    split_idx = int(
        len(timestamps) * (1 - VALIDATION_FRACTION)
    )

    split_idx = min(
        max(split_idx, 1),
        len(timestamps) - 1,
    )

    validation_start = pd.Timestamp(
        timestamps[split_idx]
    )

    train_raw = development_raw.loc[
        development_raw[TIME_COL] < validation_start
    ].copy()

    val_raw = development_raw.loc[
        development_raw[TIME_COL] >= validation_start
    ].copy()

    if train_raw.empty or val_raw.empty:
        raise ValueError(
            "Empty internal training/validation partition."
        )

    return train_raw, val_raw, validation_start


# ============================================================
# 6. Trip-aware sequence construction
# ============================================================

def make_windows(table, X_tab, target_cap, partition_name):
    """
    Construct full-length sequences within individual trips.

    All operational events may appear as sequence inputs.
    Only windows ending at stops with observed delays are
    retained for supervised training or evaluation.

    Missing delays are never converted into target zeros.
    """

    required = [
        TRIP_COL,
        TIME_COL,
        EVENT_COL,
        TARGET_COL,
        "_Event_Row_ID",
    ]

    missing = [
        c for c in required
        if c not in table.columns
    ]

    if missing:
        raise KeyError(
            f"Missing windowing columns: {missing}"
        )

    if table[TRIP_COL].isna().any():
        raise ValueError(
            "Missing Bus_Trip_ID values after FE."
        )

    if not table.index.is_unique:
        raise ValueError(
            "Non-unique table index before windowing."
        )

    if not table.index.equals(X_tab.index):
        raise ValueError(
            "Feature and operational table indices differ."
        )

    eligible_mask = (
        table[EVENT_COL].isin(STOP_TARGETS)
        & table[TARGET_COL].notna()
    )

    eligible_stops = int(
        eligible_mask.sum()
    )

    sequences = []
    targets = []
    timestamps = []
    event_ids = []

    total_possible_windows = 0

    for _, group in table.groupby(
        TRIP_COL,
        sort=False,
    ):

        group = group.sort_values(
            TIME_COL,
            kind="mergesort",
        )

        if len(group) < WINDOW:
            continue

        Xi = X_tab.loc[
            group.index,
            FEATURES,
        ].to_numpy(dtype=np.float32)

        yi = group[TARGET_COL].to_numpy(
            dtype=float
        )

        mi = (
            group[EVENT_COL].isin(STOP_TARGETS)
            & group[TARGET_COL].notna()
        ).to_numpy()

        ti = group[TIME_COL].to_numpy()

        ids = group["_Event_Row_ID"].to_numpy(
            dtype=np.int64
        )

        total_possible_windows += (
            len(group) - WINDOW + 1
        )

        for i in range(WINDOW - 1, len(group)):

            # Equivalent to stop-only masked supervision,
            # without calculating loss on invalid targets.
            if not mi[i]:
                continue

            sequences.append(
                Xi[i - WINDOW + 1:i + 1]
            )

            targets.append(yi[i])
            timestamps.append(ti[i])
            event_ids.append(ids[i])

    if not sequences:
        raise ValueError(
            f"No eligible sequences in {partition_name}."
        )

    X = np.stack(sequences).astype(
        np.float32
    )

    y_seconds = np.asarray(
        targets,
        dtype=np.float64,
    )

    timestamps = np.asarray(
        timestamps,
        dtype="datetime64[ns]",
    )

    event_ids = np.asarray(
        event_ids,
        dtype=np.int64,
    )

    # Restore global chronological order after grouping.
    order = np.argsort(
        timestamps,
        kind="stable",
    )

    X = X[order]
    y_seconds = y_seconds[order]
    timestamps = timestamps[order]
    event_ids = event_ids[order]

    y_normalized = (
        y_seconds / target_cap
    ).astype(np.float32)

    if not np.isfinite(X).all():
        raise ValueError(
            f"Nonfinite sequence features: {partition_name}"
        )

    if not np.isfinite(y_normalized).all():
        raise ValueError(
            f"Nonfinite sequence targets: {partition_name}"
        )

    if len(np.unique(event_ids)) != len(event_ids):
        raise ValueError(
            "Duplicate sequence endpoint identifiers."
        )

    coverage = {
        "partition": partition_name,
        "operational_events": len(table),
        "unique_trips": int(
            table[TRIP_COL].nunique()
        ),
        "possible_full_windows": total_possible_windows,
        "eligible_labeled_stops": eligible_stops,
        "supervised_windows": len(X),
        "excluded_labeled_stops": (
            eligible_stops - len(X)
        ),
        "coverage_pct": (
            100.0 * len(X) / eligible_stops
            if eligible_stops > 0 else 0.0
        ),
    }

    print(
        f"{partition_name}: "
        f"Shape={X.shape} | "
        f"Eligible stops={eligible_stops:,} | "
        f"Coverage={coverage['coverage_pct']:.2f}%"
    )

    return {
        "X": X,
        "y": y_normalized,
        "y_seconds": y_seconds,
        "timestamps": timestamps,
        "event_ids": event_ids,
        "coverage": coverage,
    }


# ============================================================
# 7. Train-only feature preprocessing
# ============================================================

def prepare_split(
    train_raw,
    eval_raw,
    train_name,
    eval_name,
):

    train_raw = train_raw.copy().sort_values(
        TIME_COL,
        kind="mergesort",
    )

    eval_raw = eval_raw.copy().sort_values(
        TIME_COL,
        kind="mergesort",
    )

    if train_raw.empty or eval_raw.empty:
        raise ValueError(
            "Empty preprocessing partition."
        )

    if (
        train_raw[TIME_COL].max()
        >= eval_raw[TIME_COL].min()
    ):
        raise ValueError(
            "Training/evaluation timestamps overlap."
        )

    train_mask = (
        train_raw[EVENT_COL].isin(STOP_TARGETS)
        & train_raw[TARGET_COL].notna()
    )

    if not train_mask.any():
        raise ValueError(
            "No observed training stop targets."
        )

    # Fit target cap using training stop targets only.
    target_cap = float(
        train_raw.loc[train_mask, TARGET_COL]
        .clip(lower=0)
        .quantile(TARGET_QUANTILE)
    )

    if (
        not np.isfinite(target_cap)
        or target_cap <= 0
    ):
        raise ValueError(
            f"Invalid target cap: {target_cap}"
        )

    # Apply the training-derived cap.
    # Missing targets remain missing.
    for d in (train_raw, eval_raw):

        d[TARGET_COL] = d[TARGET_COL].clip(
            lower=0,
            upper=target_cap,
        )

    # Centralized feature engineering.
    train_fe, upstream_cap, delay_map, route_params = (
        feature_engineering(
            train_raw,
            is_train=True,
            add_rolling=True,
        )
    )

    eval_fe, _, _, _ = feature_engineering(
        eval_raw,
        upstream_norm_cap=upstream_cap,
        avg_delay_lookup=delay_map,
        route_params=route_params,
        is_train=False,
        add_rolling=True,
    )

    required = FEATURES + [
        TRIP_COL,
        TARGET_COL,
        EVENT_COL,
        TIME_COL,
        "_Event_Row_ID",
    ]

    for name, d, raw in [
        (train_name, train_fe, train_raw),
        (eval_name, eval_fe, eval_raw),
    ]:

        missing = [
            c for c in required
            if c not in d.columns
        ]

        if missing:
            raise KeyError(
                f"{name}: missing columns {missing}"
            )

        if len(d) != len(raw):
            raise RuntimeError(
                f"{name}: event count changed during FE."
            )

        expected_ids = np.sort(
            raw["_Event_Row_ID"].to_numpy()
        )

        actual_ids = np.sort(
            d["_Event_Row_ID"].to_numpy()
        )

        if not np.array_equal(
            expected_ids,
            actual_ids,
        ):
            raise RuntimeError(
                f"{name}: event identities changed during FE."
            )

        expected_targets = (
            raw[EVENT_COL].isin(STOP_TARGETS)
            & raw[TARGET_COL].notna()
        ).sum()

        actual_targets = (
            d[EVENT_COL].isin(STOP_TARGETS)
            & d[TARGET_COL].notna()
        ).sum()

        if expected_targets != actual_targets:
            raise RuntimeError(
                f"{name}: target count changed during FE."
            )

    train_tbl = train_fe[
        required
    ].copy()

    eval_tbl = eval_fe[
        required
    ].copy()

    X_train = train_tbl[
        FEATURES
    ].copy()

    X_eval = eval_tbl[
        FEATURES
    ].copy()

    # Numeric validation.
    for X in (X_train, X_eval):

        for col in FEATURES:

            X[col] = pd.to_numeric(
                X[col],
                errors="coerce",
            ).replace(
                [np.inf, -np.inf],
                np.nan,
            )

        for col in BIN_FEATURES:

            X[col] = X[col].where(
                X[col].isin([0, 1])
            )

    diagnostics = pd.DataFrame({
        "feature": FEATURES,
        "train_missing": [
            int(X_train[c].isna().sum())
            for c in FEATURES
        ],
        "eval_missing": [
            int(X_eval[c].isna().sum())
            for c in FEATURES
        ],
        "train_unique_values": [
            int(X_train[c].nunique())
            for c in FEATURES
        ],
    })

    all_missing = [
        c for c in FEATURES
        if X_train[c].isna().all()
    ]

    if all_missing:
        raise ValueError(
            f"Completely missing features: {all_missing}"
        )

    # Imputation fitted on training operational events.
    imputation_values = {}

    for col in FEATURES:

        if col in BIN_FEATURES:

            value = float(
                X_train[col].mode().iloc[0]
            )

        else:

            value = float(
                X_train[col].median()
            )

        imputation_values[col] = value

        X_train[col] = X_train[col].fillna(value)
        X_eval[col] = X_eval[col].fillna(value)

    # Standardize continuous predictors only.
    scaler = StandardScaler()

    train_scaled = pd.DataFrame(
        scaler.fit_transform(
            X_train[CONT_NUM_FEATURES]
        ),
        index=X_train.index,
        columns=CONT_NUM_FEATURES,
    )

    eval_scaled = pd.DataFrame(
        scaler.transform(
            X_eval[CONT_NUM_FEATURES]
        ),
        index=X_eval.index,
        columns=CONT_NUM_FEATURES,
    )

    # Binary variables remain 0/1.
    X_train_tab = pd.concat(
        [
            train_scaled,
            X_train[BIN_FEATURES].astype(float),
        ],
        axis=1,
    )[FEATURES]

    X_eval_tab = pd.concat(
        [
            eval_scaled,
            X_eval[BIN_FEATURES].astype(float),
        ],
        axis=1,
    )[FEATURES]

    train_seq = make_windows(
        train_tbl,
        X_train_tab,
        target_cap,
        train_name,
    )

    eval_seq = make_windows(
        eval_tbl,
        X_eval_tab,
        target_cap,
        eval_name,
    )

    preprocessing = {
        "target_cap": target_cap,
        "imputation_values": imputation_values,
        "scaler_features": CONT_NUM_FEATURES,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }

    return {
        "train": train_seq,
        "eval": eval_seq,
        "target_cap": target_cap,
        "preprocessing": preprocessing,
        "diagnostics": diagnostics,
    }


# ============================================================
# 8. LSTM / GRU architecture
# ============================================================

class RNNModel(nn.Module):

    def __init__(
        self,
        in_dim,
        hidden=HIDDEN_SIZE,
        layers=NUM_LAYERS,
        rnn_type=RNN_TYPE,
    ):

        super().__init__()

        rnn_type = rnn_type.upper()

        recurrent_dropout = (
            0.0 if layers == 1 else DROPOUT
        )

        if rnn_type == "LSTM":

            self.rnn = nn.LSTM(
                input_size=in_dim,
                hidden_size=hidden,
                num_layers=layers,
                batch_first=True,
                dropout=recurrent_dropout,
            )

        elif rnn_type == "GRU":

            self.rnn = nn.GRU(
                input_size=in_dim,
                hidden_size=hidden,
                num_layers=layers,
                batch_first=True,
                dropout=recurrent_dropout,
            )

        else:

            raise ValueError(
                f"Unsupported RNN type: {rnn_type}"
            )

        self.head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(64, 1),
        )

    def forward(self, x):

        out, _ = self.rnn(x)

        # Final timestep of the sequence.
        out = out[:, -1, :]

        return self.head(out)


# ============================================================
# 9. DataLoader and epoch execution
# ============================================================

def make_loader(sequence_data, shuffle=False):

    X = torch.from_numpy(
        sequence_data["X"]
    ).float()

    y = torch.from_numpy(
        sequence_data["y"]
    ).float().unsqueeze(1)

    dataset = TensorDataset(X, y)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )


def run_epoch(
    model,
    loader,
    loss_fn,
    optimizer=None,
):

    training = optimizer is not None

    model.train(training)

    loss_sum = 0.0
    sample_count = 0

    with torch.set_grad_enabled(training):

        for xb, yb in loader:

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            if training:
                optimizer.zero_grad()

            pred = model(xb)

            # Every retained window has an observed
            # stop target, so masking is unnecessary.
            loss = loss_fn(pred, yb)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Nonfinite training/validation loss."
                )

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=GRAD_CLIP,
                )

                optimizer.step()

            batch_n = len(xb)

            loss_sum += (
                loss.item() * batch_n
            )

            sample_count += batch_n

    if sample_count == 0:
        raise ValueError("Empty epoch.")

    return loss_sum / sample_count


# ============================================================
# 10. Validation-based epoch selection
# ============================================================

def select_best_epoch(prepared, output_dir):

    set_seed()

    train_loader = make_loader(
        prepared["train"],
        shuffle=True,
    )

    val_loader = make_loader(
        prepared["eval"],
        shuffle=False,
    )

    model = RNNModel(
        in_dim=len(FEATURES)
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    loss_fn = nn.SmoothL1Loss(
        beta=HUBER_BETA,
        reduction="mean",
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=LR_FACTOR,
            patience=LR_PATIENCE,
            min_lr=MIN_LR,
        )
    )

    best_val = float("inf")
    best_epoch = 0
    patience_count = 0

    history = []

    print("\n--- Validation-Based Training ---")

    for epoch in range(1, EPOCHS + 1):

        current_lr = float(
            optimizer.param_groups[0]["lr"]
        )

        train_loss = run_epoch(
            model,
            train_loader,
            loss_fn,
            optimizer,
        )

        val_loss = run_epoch(
            model,
            val_loader,
            loss_fn,
        )

        history.append({
            "epoch": epoch,
            "train_huber_loss": train_loss,
            "validation_huber_loss": val_loss,
            "learning_rate": current_lr,
        })

        improved = (
            val_loss < best_val - MIN_DELTA
        )

        if improved:

            best_val = val_loss
            best_epoch = epoch
            patience_count = 0

        else:

            patience_count += 1

        scheduler.step(val_loss)

        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Train={train_loss:.6f} | "
            f"Val={val_loss:.6f} | "
            f"LR={current_lr:.6f}"
            + (" *" if improved else ""),
            flush=True,
        )

        if patience_count >= PATIENCE:

            print(
                f"Early stopping at epoch {epoch}."
            )

            break

    if best_epoch == 0:
        raise RuntimeError(
            "No valid epoch was selected."
        )

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        output_dir / "training_history.csv",
        index=False,
    )

    # Preserve the validation-selected learning-rate
    # schedule for the final refit.
    selected_lr_schedule = [
        row["learning_rate"]
        for row in history[:best_epoch]
    ]

    print(f"\nBest epoch: {best_epoch}")

    print(
        f"Best validation Huber loss: "
        f"{best_val:.6f}"
    )

    return (
        best_epoch,
        best_val,
        selected_lr_schedule,
        history_df,
    )


# ============================================================
# 11. Final model refit
# ============================================================

def refit_model(
    train_data,
    lr_schedule,
    output_dir,
):

    set_seed()

    train_loader = make_loader(
        train_data,
        shuffle=True,
    )

    # Fresh initialization.
    # No validation-trained weights are reused.
    model = RNNModel(
        in_dim=len(FEATURES)
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    loss_fn = nn.SmoothL1Loss(
        beta=HUBER_BETA,
        reduction="mean",
    )

    history = []

    print("\n--- Final Development-Period Refit ---")

    for epoch, lr in enumerate(
        lr_schedule,
        start=1,
    ):

        # Replay the validation-selected LR schedule.
        # The test set is never used for scheduling.
        for group in optimizer.param_groups:
            group["lr"] = lr

        train_loss = run_epoch(
            model,
            train_loader,
            loss_fn,
            optimizer,
        )

        history.append({
            "epoch": epoch,
            "train_huber_loss": train_loss,
            "learning_rate": lr,
        })

        print(
            f"Refit {epoch:03d}/{len(lr_schedule)} | "
            f"Train={train_loss:.6f} | "
            f"LR={lr:.6f}",
            flush=True,
        )

    pd.DataFrame(history).to_csv(
        output_dir / "refit_history.csv",
        index=False,
    )

    # Save portable CPU model weights.
    cpu_state = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
    }

    torch.save(
        cpu_state,
        output_dir / f"best_{RNN_TYPE.lower()}.pt",
    )

    return model


# ============================================================
# 12. Batched holdout prediction
# ============================================================

def predict_sequences(model, sequence_data):

    loader = make_loader(
        sequence_data,
        shuffle=False,
    )

    predictions = []

    model.eval()

    with torch.no_grad():

        for xb, _ in loader:

            xb = xb.to(DEVICE)

            pred = model(xb)

            predictions.append(
                pred.cpu().numpy().ravel()
            )

    predictions = np.concatenate(
        predictions
    )

    if not np.isfinite(predictions).all():
        raise RuntimeError(
            "Nonfinite holdout predictions."
        )

    return predictions


# ============================================================
# 13. Performance figures
# ============================================================

def plot_results(
    y_true,
    y_pred,
    history,
    best_epoch,
    metrics,
    route_label,
    output_dir,
):

    mae = metrics["MAE"]
    rmse = metrics["RMSE"]
    r2 = metrics["R2"]

    signed_errors = y_pred - y_true
    absolute_errors = np.abs(signed_errors)

    # --------------------------------------------------------
    # 01. Training and validation curves
    # --------------------------------------------------------

    plt.figure(figsize=(9, 6))

    plt.plot(
        history["epoch"],
        history["train_huber_loss"],
        label="Training",
    )

    plt.plot(
        history["epoch"],
        history["validation_huber_loss"],
        label="Validation",
    )

    plt.axvline(
        best_epoch,
        color="red",
        linestyle="--",
        label=f"Selected epoch = {best_epoch}",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Huber Loss (Normalized Target)")

    plt.title(
        f"{RNN_TYPE} — {route_label}\n"
        "Chronological Training and Validation"
    )

    plt.legend()
    plt.grid(alpha=0.25)

    save_figure(
        "01_training_curve.png",
        output_dir,
    )

    # --------------------------------------------------------
    # 02. Predicted vs actual
    # --------------------------------------------------------

    plt.figure(figsize=(7, 7))

    plt.scatter(
        y_true,
        y_pred,
        alpha=0.4,
        s=20,
        color="steelblue",
        edgecolors="none",
    )

    axis_max = max(
        float(y_true.max()),
        float(y_pred.max()),
        1.0,
    )

    plt.plot(
        [0, axis_max],
        [0, axis_max],
        "r--",
        label="Perfect prediction",
    )

    plt.xlim(0, axis_max * 1.05)
    plt.ylim(0, axis_max * 1.05)

    plt.xlabel("Actual Delay (sec)")
    plt.ylabel("Predicted Delay (sec)")

    plt.title(
        f"{RNN_TYPE} — {route_label}\n"
        "Predicted vs Actual Delay"
    )

    plt.text(
        0.05,
        0.95,
        f"MAE = {mae:.2f} sec\n"
        f"RMSE = {rmse:.2f} sec\n"
        f"R² = {r2:.4f}",
        transform=plt.gca().transAxes,
        verticalalignment="top",
        bbox={
            "boxstyle": "round",
            "facecolor": "white",
            "alpha": 0.9,
        },
    )

    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)

    save_figure(
        "02_predicted_vs_actual.png",
        output_dir,
    )

    # --------------------------------------------------------
    # 03. Signed error distribution
    # --------------------------------------------------------

    plt.figure(figsize=(9, 5))

    plt.hist(
        signed_errors,
        bins=50,
        color="steelblue",
        edgecolor="white",
        alpha=0.85,
    )

    plt.axvline(
        0,
        color="red",
        linestyle="--",
        label="Zero error",
    )

    plt.xlabel("Prediction Error (sec)")
    plt.ylabel("Frequency")

    plt.title(
        f"{RNN_TYPE} — {route_label}\n"
        "Signed Error Distribution"
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.25)

    save_figure(
        "03_signed_error_distribution.png",
        output_dir,
    )

    # --------------------------------------------------------
    # 04. Absolute error distribution
    # --------------------------------------------------------

    plt.figure(figsize=(9, 5))

    plt.hist(
        absolute_errors,
        bins=50,
        color="steelblue",
        edgecolor="white",
        alpha=0.85,
    )

    plt.axvline(
        mae,
        color="red",
        linestyle="--",
        label=f"MAE = {mae:.2f} sec",
    )

    plt.xlabel("Absolute Error (sec)")
    plt.ylabel("Frequency")

    plt.title(
        f"{RNN_TYPE} — {route_label}\n"
        "Absolute Error Distribution"
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.25)

    save_figure(
        "04_absolute_error_distribution.png",
        output_dir,
    )

    # --------------------------------------------------------
    # 05. Absolute errors up to 600 seconds
    # --------------------------------------------------------

    within_600 = absolute_errors[
        absolute_errors <= 600
    ]

    above_600 = int(
        np.sum(absolute_errors > 600)
    )

    plt.figure(figsize=(9, 5))

    plt.hist(
        within_600,
        bins=50,
        range=(0, 600),
        color="steelblue",
        edgecolor="white",
        alpha=0.85,
    )

    if mae <= 600:

        plt.axvline(
            mae,
            color="red",
            linestyle="--",
            label=f"MAE = {mae:.2f} sec",
        )

        plt.legend(loc="upper center")

    plt.text(
        0.98,
        0.95,
        f"Errors above 600 sec: {above_600:,}",
        transform=plt.gca().transAxes,
        horizontalalignment="right",
        verticalalignment="top",
    )

    plt.xlabel("Absolute Error (sec)")
    plt.ylabel("Frequency")

    plt.title(
        f"{RNN_TYPE} — {route_label}\n"
        "Absolute Error Distribution (0–600 sec)"
    )

    plt.grid(axis="y", alpha=0.25)

    save_figure(
        "05_error_distribution_600s.png",
        output_dir,
    )


# ============================================================
# 14. Temporal SHAP explainability
# ============================================================

def explain_model(
    model,
    train_data,
    test_data,
    target_cap,
    route_label,
    output_dir,
):

    import shap

    logging.info(
        "Computing temporal SHAP explanations..."
    )

    # CPU clone avoids cuDNN RNN backward restrictions.
    model_cpu = copy.deepcopy(model).to("cpu")
    model_cpu.eval()

    rng = np.random.default_rng(SEED)

    background_idx = rng.choice(
        len(train_data["X"]),
        size=min(
            SHAP_BACKGROUND_SIZE,
            len(train_data["X"]),
        ),
        replace=False,
    )

    explain_idx = rng.choice(
        len(test_data["X"]),
        size=min(
            SHAP_SAMPLE_SIZE,
            len(test_data["X"]),
        ),
        replace=False,
    )

    background = torch.from_numpy(
        train_data["X"][background_idx]
    ).float()

    X_exp = torch.from_numpy(
        test_data["X"][explain_idx]
    ).float()

    # GradientExplainer supports differentiable
    # sequence models without relying on unsupported
    # recurrent-layer DeepExplainer rules.
    explainer = shap.GradientExplainer(
        model_cpu,
        background,
    )

    shap_values = explainer.shap_values(
        X_exp,
        nsamples=SHAP_NSAMPLES,
        rseed=SEED,
    )

    # Normalize SHAP return formats.
    if isinstance(shap_values, list):

        if len(shap_values) != 1:
            raise ValueError(
                "Expected one model output."
            )

        shap_values = shap_values[0]

    shap_values = np.asarray(
        shap_values
    )

    if (
        shap_values.ndim == 4
        and shap_values.shape[-1] == 1
    ):

        shap_values = shap_values[..., 0]

    expected_shape = (
        len(X_exp),
        WINDOW,
        len(FEATURES),
    )

    if shap_values.shape != expected_shape:

        raise ValueError(
            f"Unexpected SHAP shape: "
            f"{shap_values.shape}; "
            f"expected {expected_shape}"
        )

    if not np.isfinite(shap_values).all():
        raise ValueError(
            "Nonfinite SHAP values."
        )

    # Convert normalized model contributions
    # into seconds.
    shap_sec = shap_values * target_cap

    shap_abs = np.abs(shap_sec)

    # Average absolute contribution per timestep.
    mean_abs_per_timestep = shap_abs.mean(
        axis=(0, 1)
    )

    # Total absolute contribution across the window.
    mean_sum_abs_over_window = (
        shap_abs.sum(axis=1).mean(axis=0)
    )

    # Absolute net contribution across the window.
    mean_abs_net_over_window = (
        np.abs(shap_sec.sum(axis=1)).mean(axis=0)
    )

    importance = pd.DataFrame({
        "feature": FEATURES,
        "mean_abs_shap_per_timestep_sec": (
            mean_abs_per_timestep
        ),
        "mean_sum_abs_shap_over_window_sec": (
            mean_sum_abs_over_window
        ),
        "mean_abs_net_shap_over_window_sec": (
            mean_abs_net_over_window
        ),
    }).sort_values(
        "mean_abs_shap_per_timestep_sec",
        ascending=False,
    )

    importance.to_csv(
        output_dir / "shap_importance.csv",
        index=False,
    )

    print("\n--- Temporal SHAP Importance ---")

    print(
        importance.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # --------------------------------------------------------
    # 06. Global feature importance
    # --------------------------------------------------------

    plot_importance = importance.sort_values(
        "mean_abs_shap_per_timestep_sec"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        plot_importance["feature"],
        plot_importance[
            "mean_abs_shap_per_timestep_sec"
        ],
        color="steelblue",
    )

    plt.xlabel(
        "Mean |SHAP| per Timestep (sec)"
    )

    plt.title(
        f"{RNN_TYPE} — {route_label}\n"
        "Temporal SHAP Feature Importance"
    )

    plt.grid(axis="x", alpha=0.25)

    save_figure(
        "06_shap_importance.png",
        output_dir,
    )

    # --------------------------------------------------------
    # 07. Timestep importance
    # --------------------------------------------------------

    timestep_importance = (
        shap_abs.sum(axis=2).mean(axis=0)
    )

    timestep_labels = [
        f"t-{WINDOW - 1 - i}"
        if i < WINDOW - 1 else "t"
        for i in range(WINDOW)
    ]

    timestep_df = pd.DataFrame({
        "timestep": np.arange(1, WINDOW + 1),
        "relative_event": timestep_labels,
        "mean_sum_abs_shap_sec": (
            timestep_importance
        ),
    })

    timestep_df.to_csv(
        output_dir / "shap_timestep_importance.csv",
        index=False,
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        timestep_labels,
        timestep_importance,
        marker="o",
        color="steelblue",
    )

    plt.xlabel(
        "Event Within Sequence (Oldest → Current)"
    )

    plt.ylabel(
        "Mean Sum of |SHAP| Across Features (sec)"
    )

    plt.title(
        f"{RNN_TYPE} — {route_label}\n"
        "SHAP Timestep Importance"
    )

    plt.grid(alpha=0.25)

    save_figure(
        "07_shap_timestep_importance.png",
        output_dir,
    )

    # --------------------------------------------------------
    # 08. Individual sequence heatmap
    # --------------------------------------------------------

    example_shap = shap_sec[0]

    ranked_idx = np.argsort(
        -mean_abs_per_timestep
    )

    heatmap = example_shap[
        :, ranked_idx
    ].T

    color_limit = max(
        float(np.abs(heatmap).max()),
        1e-8,
    )

    plt.figure(figsize=(11, 7))

    plt.imshow(
        heatmap,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-color_limit,
        vmax=color_limit,
    )

    plt.colorbar(
        label="SHAP Contribution (sec)"
    )

    plt.yticks(
        range(len(FEATURES)),
        [FEATURES[i] for i in ranked_idx],
    )

    plt.xticks(
        range(WINDOW),
        timestep_labels,
    )

    plt.xlabel("Event Within Sequence")

    plt.title(
        f"{RNN_TYPE} — {route_label}\n"
        "SHAP Explanation of One Stop-Ending Window"
    )

    save_figure(
        "08_shap_window_heatmap.png",
        output_dir,
    )

    # Export attribution values without AVL identifiers.
    example_df = pd.DataFrame(
        example_shap,
        columns=FEATURES,
        index=timestep_labels,
    )

    example_df.index.name = "relative_event"

    example_df.to_csv(
        output_dir / "shap_example.csv"
    )

    print("\n--- SHAP Completed ---")

    return {
        "status": "completed",
        "method": "GradientExplainer",
        "background_samples": len(background),
        "explained_samples": len(X_exp),
        "nsamples": SHAP_NSAMPLES,
        "output": (
            "Raw normalized model output converted "
            "to seconds before prediction clipping"
        ),
    }


# ============================================================
# 15. Route-specific execution
# ============================================================

def run_route(base_data, route_label):

    set_seed()

    route_name = ROUTES[route_label]

    output_dir = OUTPUT_ROOT / (
        route_label.upper().replace(" ", "_")
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = base_data.loc[
        base_data[ROUTE_COL].eq(route_name)
    ].copy()

    if df.empty:
        raise ValueError(
            f"No events for {route_name}"
        )

    print("\n" + "=" * 70)
    print(f"{RNN_TYPE} — {route_label}")
    print(route_name)
    print("=" * 70)

    print(f"Device: {DEVICE}")
    print(f"Window length: {WINDOW}")
    print(f"Hidden size: {HIDDEN_SIZE}")
    print(f"Features: {len(FEATURES)}")

    # ========================================================
    # 16. Fixed chronological holdout
    # ========================================================

    development_raw = df.loc[
        df[TIME_COL] < TEST_START
    ].copy()

    test_raw = df.loc[
        df[TIME_COL] >= TEST_START
    ].copy()

    if development_raw.empty or test_raw.empty:
        raise ValueError(
            "Empty development/holdout partition."
        )

    print("\n--- Operational Dataset ---")

    print(f"Total events: {len(df):,}")

    print(
        f"Development events: "
        f"{len(development_raw):,}"
    )

    print(
        f"Holdout events: "
        f"{len(test_raw):,}"
    )

    print(
        "Development missing delays:",
        f"{development_raw[TARGET_COL].isna().sum():,}",
    )

    print(
        "Holdout missing delays:",
        f"{test_raw[TARGET_COL].isna().sum():,}",
    )

    # ========================================================
    # 17. Internal chronological validation
    # ========================================================

    train_raw, val_raw, validation_start = (
        split_development(development_raw)
    )

    print("\n--- Internal Chronological Split ---")

    print(
        f"Internal training events: "
        f"{len(train_raw):,}"
    )

    print(
        f"Validation events: "
        f"{len(val_raw):,}"
    )

    print(
        f"Training period: "
        f"{train_raw[TIME_COL].min()} "
        f"to {train_raw[TIME_COL].max()}"
    )

    print(
        f"Validation period: "
        f"{val_raw[TIME_COL].min()} "
        f"to {val_raw[TIME_COL].max()}"
    )

    print(
        f"Holdout period: "
        f"{test_raw[TIME_COL].min()} "
        f"to {test_raw[TIME_COL].max()}"
    )

    print("\n--- Internal Preprocessing ---")

    internal = prepare_split(
        train_raw,
        val_raw,
        "internal_train",
        "validation",
    )

    print(
        f"Internal training target cap: "
        f"{internal['target_cap']:.2f} sec"
    )

    internal["diagnostics"].to_csv(
        output_dir / "internal_feature_diagnostics.csv",
        index=False,
    )

    # ========================================================
    # 18. Select training duration
    # ========================================================

    (
        best_epoch,
        best_val_loss,
        lr_schedule,
        history,
    ) = select_best_epoch(
        internal,
        output_dir,
    )

    # ========================================================
    # 19. Final development/test preprocessing
    # ========================================================

    print("\n--- Final Preprocessing ---")

    final = prepare_split(
        development_raw,
        test_raw,
        "final_train",
        "holdout_test",
    )

    target_cap = final["target_cap"]

    train_data = final["train"]
    test_data = final["eval"]

    print(
        f"Final training target cap: "
        f"{target_cap:.2f} sec"
    )

    final["diagnostics"].to_csv(
        output_dir / "feature_diagnostics.csv",
        index=False,
    )

    print("\n--- Final Feature Diagnostics ---")

    print(
        final["diagnostics"].to_string(
            index=False
        )
    )

    # ========================================================
    # 20. Window coverage
    # ========================================================

    coverage_df = pd.DataFrame([
        internal["train"]["coverage"],
        internal["eval"]["coverage"],
        train_data["coverage"],
        test_data["coverage"],
    ])

    coverage_df.to_csv(
        output_dir / "window_coverage.csv",
        index=False,
    )

    print("\n--- Sequence Coverage ---")

    print(
        coverage_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    # ========================================================
    # 21. Final model refit
    # ========================================================

    model = refit_model(
        train_data,
        lr_schedule,
        output_dir,
    )

    # ========================================================
    # 22. Independent holdout evaluation
    # ========================================================

    y_pred_normalized = predict_sequences(
        model,
        test_data,
    )

    y_true = test_data["y_seconds"]

    y_pred = (
        np.clip(
            y_pred_normalized,
            0.0,
            1.0,
        ) * target_cap
    ).astype(float)

    mae = float(
        mean_absolute_error(
            y_true,
            y_pred,
        )
    )

    mse = float(
        mean_squared_error(
            y_true,
            y_pred,
        )
    )

    rmse = float(np.sqrt(mse))

    r2 = float(
        r2_score(
            y_true,
            y_pred,
        )
    )

    print("\n--- Holdout Performance ---")

    print(f"MAE:  {mae:.2f} sec")
    print(f"MSE:  {mse:.2f} sec²")
    print(f"RMSE: {rmse:.2f} sec")
    print(f"R²:   {r2:.4f}")

    print(
        f"Evaluated test windows: "
        f"{len(y_true):,}"
    )

    print(
        f"Holdout coverage: "
        f"{test_data['coverage']['coverage_pct']:.2f}%"
    )

    metrics = {
        "model": RNN_TYPE,
        "route_label": route_label,
        "route_name": route_name,
        "train_samples": len(train_data["X"]),
        "test_samples": len(test_data["X"]),
        "eligible_train_stops": (
            train_data["coverage"][
                "eligible_labeled_stops"
            ]
        ),
        "eligible_test_stops": (
            test_data["coverage"][
                "eligible_labeled_stops"
            ]
        ),
        "train_coverage_pct": (
            train_data["coverage"]["coverage_pct"]
        ),
        "test_coverage_pct": (
            test_data["coverage"]["coverage_pct"]
        ),
        "target_cap_seconds": target_cap,
        "best_epoch": best_epoch,
        "best_validation_huber_loss": best_val_loss,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }

    pd.DataFrame([metrics]).to_csv(
        output_dir / "metrics.csv",
        index=False,
    )

    # ========================================================
    # 23. Error percentiles
    # ========================================================

    absolute_errors = np.abs(
        y_pred - y_true
    )

    percentiles = [50, 75, 90, 95, 99]

    error_percentiles = pd.DataFrame({
        "percentile": percentiles,
        "absolute_error_seconds": np.percentile(
            absolute_errors,
            percentiles,
        ),
    })

    error_percentiles.to_csv(
        output_dir / "error_percentiles.csv",
        index=False,
    )

    print("\n--- Absolute Error Percentiles ---")

    print(
        error_percentiles.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    # ========================================================
    # 24. Performance figures
    # ========================================================

    plot_results(
        y_true,
        y_pred,
        history,
        best_epoch,
        metrics,
        route_label,
        output_dir,
    )

    # ========================================================
    # 25. Temporal SHAP
    # ========================================================

    shap_status = {
        "status": "disabled"
    }

    if RUN_SHAP:

        try:

            shap_status = explain_model(
                model,
                train_data,
                test_data,
                target_cap,
                route_label,
                output_dir,
            )

        except Exception as exc:

            logging.exception(
                "SHAP explainability failed."
            )

            shap_status = {
                "status": "failed",
                "error": repr(exc),
            }

            # Predictive metrics remain valid even
            # if explainability fails.
            plt.close("all")

    # ========================================================
    # 26. Save reproducibility configuration
    # ========================================================

    model_config = {
        "model": RNN_TYPE,
        "dataset": CSV_PATH.name,
        "route_label": route_label,
        "route_name": route_name,
        "device": str(DEVICE),
        "random_seed": SEED,
        "features": FEATURES,
        "continuous_features": CONT_NUM_FEATURES,
        "binary_features": BIN_FEATURES,
        "valid_events": VALID_EVENTS,
        "target_events": STOP_TARGETS,
        "test_start": str(TEST_START),
        "validation_start": str(validation_start),
        "development_start": str(
            development_raw[TIME_COL].min()
        ),
        "development_end": str(
            development_raw[TIME_COL].max()
        ),
        "test_end": str(
            test_raw[TIME_COL].max()
        ),
        "validation_fraction": VALIDATION_FRACTION,
        "validation_split_unit": "unique_timestamps",
        "target_quantile": TARGET_QUANTILE,
        "internal_target_cap_seconds": (
            internal["target_cap"]
        ),
        "final_target_cap_seconds": target_cap,
        "window_length": WINDOW,
        "window_group": TRIP_COL,
        "window_policy": (
            "Full-length windows within individual "
            "trips ending at observed stop targets"
        ),
        "partition_history_policy": (
            "Independent sequence construction "
            "within each chronological partition"
        ),
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "batch_size": BATCH_SIZE,
        "max_epochs": EPOCHS,
        "best_epoch": best_epoch,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "loss": "SmoothL1Loss",
        "huber_beta": HUBER_BETA,
        "gradient_clipping": GRAD_CLIP,
        "early_stopping_patience": PATIENCE,
        "early_stopping_min_delta": MIN_DELTA,
        "lr_factor": LR_FACTOR,
        "lr_patience": LR_PATIENCE,
        "min_lr": MIN_LR,
        "training_shuffle": True,
        "best_validation_huber_loss": best_val_loss,
        "refit_on_complete_development": True,
        "refit_learning_rate_schedule": lr_schedule,
        "evaluation_target": (
            "Nonnegative delay capped at "
            "development stop-target q99"
        ),
        "preprocessing": final["preprocessing"],
        "shap": shap_status,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }

    with (output_dir / "model_config.json").open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            model_config,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("\n--- Completed ---")

    print(
        f"SHAP status: {shap_status['status']}"
    )

    print(
        f"Results saved to: {output_dir.resolve()}"
    )

    return metrics


# ============================================================
# 27. Main execution
# ============================================================

def main():

    if RNN_TYPE.upper() not in ("LSTM", "GRU"):
        raise ValueError(
            f"Invalid RNN_TYPE: {RNN_TYPE}"
        )

    if (
        selected_route_label != "All"
        and selected_route_label not in ROUTES
    ):

        raise ValueError(
            f"Invalid route selection: "
            f"{selected_route_label}"
        )

    if WINDOW < 1:
        raise ValueError(
            "WINDOW must be positive."
        )

    set_seed()

    print(f"PyTorch version: {torch.__version__}")
    print(f"Using device: {DEVICE}")

    base_data = load_data()

    if selected_route_label == "All":

        route_labels = list(ROUTES.keys())

    else:

        route_labels = [selected_route_label]

    all_metrics = []

    for route_label in route_labels:

        metrics = run_route(
            base_data,
            route_label,
        )

        all_metrics.append(metrics)

    summary_df = pd.DataFrame(all_metrics)

    print("\n" + "=" * 70)
    print(f"{RNN_TYPE} — PERFORMANCE SUMMARY")
    print("=" * 70)

    print(
        summary_df[
            [
                "route_label",
                "train_samples",
                "test_samples",
                "test_coverage_pct",
                "best_epoch",
                "MAE",
                "MSE",
                "RMSE",
                "R2",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    if selected_route_label == "All":

        summary_df.to_csv(
            OUTPUT_ROOT / "all_routes_metrics.csv",
            index=False,
        )

        print(
            "\nCombined metrics saved to: "
            f"{OUTPUT_ROOT / 'all_routes_metrics.csv'}"
        )

    logging.info(
        "%s evaluation completed.",
        RNN_TYPE,
    )


if __name__ == "__main__":
    main()
