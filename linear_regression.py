
"""
Linear/Ridge Regression for AMT Genoa bus delay prediction.

Methodology:
    - Fixed chronological train/test split.
    - All valid operational events retained for feature engineering.
    - Supervised training and evaluation on stops with observed delays.
    - Train-only 99th-percentile target capping.
    - Consistent 12-feature specification.
    - Train-only feature imputation and standardization.
    - Binary features passed through without standardization.
    - Independent evaluation for each selected route.

Input:
    monthly_processed_bus_data.csv

Dependencies:
    Bus_data_cleaning_and_mapping.py

Output:
    results/models/LINEAR/ROUTE_1/
    results/models/LINEAR/ROUTE_2/
    results/models/LINEAR/ROUTE_3/

    Ridge results are saved separately under results/models/RIDGE/.

The original dataset is not modified.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge

from bus_data_cleaning_and_mapping import feature_engineering


# ============================================================
# 1. Configuration
# ============================================================

CSV_PATH = Path("monthly_processed_bus_data.csv")

ROUTES = {
    "Route 1": "DANTE --> ROTONDA",
    "Route 2": "S.EUSEBIO --> THAON DI REVEL",
    "Route 3": "S.F. DA PAOLA --> VANNUCCI",
}

# Options: "All", "Route 1", "Route 2", "Route 3"
selected_route_label = "All"

TEST_START = pd.Timestamp("2023-10-10 00:00:00")

TIME_COL = "event date and time"
TARGET_COL = "Delay(sec)"
EVENT_COL = "event type (EN)"
ROUTE_COL = "Route_Name"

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

USE_RIDGE = False
RIDGE_ALPHA = 1.0

MODEL_NAME = (
    "Ridge Regression"
    if USE_RIDGE
    else "Linear Regression"
)

OUTPUT_ROOT = Path("results/models") / (
    "RIDGE" if USE_RIDGE else "LINEAR"
)

SHOW_PLOTS = False
FIGURE_DPI = 300

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s",
)


# ============================================================
# 2. Final feature specification
# ============================================================

NUM_FEATURES = [
    "Time from the departure of the trip (sec)",
    "Event_hour",
    "Lag_1_Delay",
    "Lag_2_Delay",
    "Route_Progress",
    "Beeline_Dist_From_Prev_m",
    "LagMean_3",
    "LagStd_3",
]

BINARY_FEATURES = [
    "Is_Rush_Hour",
    "Is_Raining",
    "Is_Windy",
    "Is_Weekend",
]

FEATURES = NUM_FEATURES + BINARY_FEATURES


# ============================================================
# 3. Figure saving
# ============================================================

def save_figure(filename, output_dir):
    """Save the current figure and optionally display it."""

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
# 4. Load and prepare dataset
# ============================================================

def load_data():
    """Load operational events without dropping missing delays."""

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

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Missing required columns: {missing_columns}"
        )

    # Parse timestamps.
    df[TIME_COL] = pd.to_datetime(
        df[TIME_COL],
        errors="coerce",
    )

    # Convert delays to finite numeric values.
    df[TARGET_COL] = pd.to_numeric(
        df[TARGET_COL],
        errors="coerce",
    ).replace([np.inf, -np.inf], np.nan)

    invalid_timestamps = int(
        df[TIME_COL].isna().sum()
    )

    logging.info(
        "Invalid timestamps: %s",
        f"{invalid_timestamps:,}",
    )

    # Remove invalid timestamps only.
    # Missing delays must remain for feature engineering.
    df = df.dropna(subset=[TIME_COL]).copy()

    # Retain selected routes.
    df = df.loc[
        df[ROUTE_COL].isin(ROUTES.values())
    ].copy()

    # Retain all valid operational events.
    df = df.loc[
        df[EVENT_COL].isin(VALID_EVENTS)
    ].copy()

    # Derive temporal features directly from timestamps.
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

    logging.info(
        "Operational events across selected routes: %s",
        f"{len(df):,}",
    )

    logging.info(
        "Missing delays retained for feature engineering: %s",
        f"{df[TARGET_COL].isna().sum():,}",
    )

    return df


# ============================================================
# 5. Build stops-only supervised tables
# ============================================================

def build_ml_table(fe_df):
    """
    Retain only eligible stop events with observed targets.
    Require the complete final feature specification.
    """

    required = FEATURES + [TARGET_COL, EVENT_COL]

    missing = [
        col for col in required
        if col not in fe_df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing engineered features: {missing}"
        )

    mask = (
        fe_df[EVENT_COL].isin(STOP_TARGETS)
        & fe_df[TARGET_COL].notna()
    )

    out = fe_df.loc[
        mask,
        FEATURES + [TARGET_COL],
    ].copy()

    for col in FEATURES:
        out[col] = pd.to_numeric(
            out[col],
            errors="coerce",
        ).replace([np.inf, -np.inf], np.nan)

    # Invalid binary values are treated as missing,
    # not silently interpreted as valid binary flags.
    for col in BINARY_FEATURES:
        out[col] = out[col].where(
            out[col].isin([0, 1])
        )

    return out


# ============================================================
# 6. Route-specific model
# ============================================================

def run_route(base_data, route_label):
    """Fit and evaluate Linear/Ridge Regression for one route."""

    selected_route = ROUTES[route_label]

    output_dir = OUTPUT_ROOT / (
        route_label.upper().replace(" ", "_")
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = base_data.loc[
        base_data[ROUTE_COL] == selected_route
    ].copy()

    if df.empty:
        raise ValueError(
            f"No operational events for {selected_route}"
        )

    df = df.sort_values(
        TIME_COL,
        kind="mergesort",
    )

    print("\n" + "=" * 70)
    print(f"{MODEL_NAME.upper()} — {route_label}")
    print(selected_route)
    print("=" * 70)

    # ========================================================
    # 7. Fixed chronological split
    # ========================================================

    train_raw = df.loc[
        df[TIME_COL] < TEST_START
    ].copy()

    test_raw = df.loc[
        df[TIME_COL] >= TEST_START
    ].copy()

    if train_raw.empty or test_raw.empty:
        raise ValueError(
            f"Empty chronological split for {route_label}"
        )

    print("\n--- Operational Dataset ---")
    print(f"Total events:    {len(df):,}")
    print(f"Training events: {len(train_raw):,}")
    print(f"Testing events:  {len(test_raw):,}")

    print(
        "Training missing delays:",
        f"{train_raw[TARGET_COL].isna().sum():,}",
    )

    print(
        "Testing missing delays:",
        f"{test_raw[TARGET_COL].isna().sum():,}",
    )

    print("\nTraining period:")
    print(
        f"{train_raw[TIME_COL].min()} "
        f"to {train_raw[TIME_COL].max()}"
    )

    print("\nTesting period:")
    print(
        f"{test_raw[TIME_COL].min()} "
        f"to {test_raw[TIME_COL].max()}"
    )

    # ========================================================
    # 8. Train-only target capping
    # ========================================================

    train_target_mask = (
        train_raw[EVENT_COL].isin(STOP_TARGETS)
        & train_raw[TARGET_COL].notna()
    )

    test_target_mask = (
        test_raw[EVENT_COL].isin(STOP_TARGETS)
        & test_raw[TARGET_COL].notna()
    )

    expected_train_samples = int(
        train_target_mask.sum()
    )

    expected_test_samples = int(
        test_target_mask.sum()
    )

    if (
        expected_train_samples == 0
        or expected_test_samples == 0
    ):
        raise ValueError(
            f"No observed stop targets for {route_label}"
        )

    delay_q99 = float(
        train_raw.loc[
            train_target_mask,
            TARGET_COL,
        ]
        .clip(lower=0)
        .quantile(TARGET_QUANTILE)
    )

    if not np.isfinite(delay_q99) or delay_q99 < 0:
        raise ValueError(
            f"Invalid target cap: {delay_q99}"
        )

    # Apply the same training-derived cap to both
    # operational streams while preserving missing values.
    train_raw[TARGET_COL] = (
        train_raw[TARGET_COL]
        .clip(lower=0, upper=delay_q99)
    )

    test_raw[TARGET_COL] = (
        test_raw[TARGET_COL]
        .clip(lower=0, upper=delay_q99)
    )

    print("\n--- Target Capping ---")
    print(f"Training target q99: {delay_q99:.2f} sec")

    # ========================================================
    # 9. Centralized feature engineering
    # ========================================================

    logging.info(
        "Feature engineering — training data..."
    )

    train_fe, upstream_cap, delay_map, route_params = (
        feature_engineering(
            train_raw,
            is_train=True,
            add_rolling=True,
        )
    )

    logging.info(
        "Feature engineering — testing data..."
    )

    test_fe, _, _, _ = feature_engineering(
        test_raw,
        upstream_norm_cap=upstream_cap,
        avg_delay_lookup=delay_map,
        route_params=route_params,
        is_train=False,
        add_rolling=True,
    )

    # ========================================================
    # 10. Stops-only supervised datasets
    # ========================================================

    train_tbl = build_ml_table(train_fe)
    test_tbl = build_ml_table(test_fe)

    if train_tbl.empty or test_tbl.empty:
        raise ValueError(
            f"Empty supervised dataset for {route_label}"
        )

    # Verify that feature engineering has not changed
    # the number of eligible observed targets.
    if len(train_tbl) != expected_train_samples:
        raise RuntimeError(
            "Training target count changed during "
            "feature engineering."
        )

    if len(test_tbl) != expected_test_samples:
        raise RuntimeError(
            "Testing target count changed during "
            "feature engineering."
        )

    print("\n--- Supervised Dataset ---")

    print(
        f"Total labeled stop events: "
        f"{len(train_tbl) + len(test_tbl):,}"
    )

    print(f"Training samples: {len(train_tbl):,}")
    print(f"Testing samples:  {len(test_tbl):,}")

    X_train = train_tbl[FEATURES].copy()
    X_test = test_tbl[FEATURES].copy()

    y_train = train_tbl[TARGET_COL].to_numpy(
        dtype=float
    )

    y_test = test_tbl[TARGET_COL].to_numpy(
        dtype=float
    )

    # ========================================================
    # 11. Feature diagnostics
    # ========================================================

    feature_diagnostics = pd.DataFrame({
        "feature": FEATURES,
        "feature_type": [
            "numerical" if col in NUM_FEATURES
            else "binary"
            for col in FEATURES
        ],
        "train_missing": [
            int(X_train[col].isna().sum())
            for col in FEATURES
        ],
        "test_missing": [
            int(X_test[col].isna().sum())
            for col in FEATURES
        ],
        "train_unique_values": [
            int(X_train[col].nunique())
            for col in FEATURES
        ],
    })

    feature_diagnostics.to_csv(
        output_dir / "feature_diagnostics.csv",
        index=False,
    )

    # Do not silently drop completely missing features.
    all_missing = [
        col for col in FEATURES
        if X_train[col].isna().all()
    ]

    if all_missing:
        raise ValueError(
            f"Completely missing training features: "
            f"{all_missing}"
        )

    print("\n--- Feature Specification ---")
    print(f"Total features: {len(FEATURES)}")
    print("Standardized numerical features:")
    print(NUM_FEATURES)
    print("Binary passthrough features:")
    print(BINARY_FEATURES)

    print("\nFeature diagnostics:")
    print(
        feature_diagnostics.to_string(index=False)
    )

    # ========================================================
    # 12. Leakage-safe preprocessing pipeline
    # ========================================================

    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
    ])

    # Binary features are not standardized.
    # Missing binary values use the training mode.
    binary_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numerical_pipeline,
                NUM_FEATURES,
            ),
            (
                "bin",
                binary_pipeline,
                BINARY_FEATURES,
            ),
        ],
        remainder="drop",
    )

    model = (
        Ridge(alpha=RIDGE_ALPHA)
        if USE_RIDGE
        else LinearRegression()
    )

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    # Both preprocessing and regression are fitted
    # exclusively on the training data.
    logging.info("Fitting %s...", MODEL_NAME)

    pipe.fit(X_train, y_train)

    # ========================================================
    # 13. Holdout evaluation
    # ========================================================

    y_pred = pipe.predict(X_test)

    y_pred = np.clip(
        y_pred,
        0,
        delay_q99,
    )

    mae = float(
        mean_absolute_error(y_test, y_pred)
    )

    mse = float(
        mean_squared_error(y_test, y_pred)
    )

    rmse = float(np.sqrt(mse))

    r2 = float(
        r2_score(y_test, y_pred)
    )

    print("\n--- Holdout Performance ---")
    print(f"MAE:  {mae:.2f} sec")
    print(f"MSE:  {mse:.2f} sec²")
    print(f"RMSE: {rmse:.2f} sec")
    print(f"R²:   {r2:.4f}")

    # ========================================================
    # 14. Error percentiles
    # ========================================================

    signed_errors = y_pred - y_test
    absolute_errors = np.abs(signed_errors)

    percentiles = [50, 75, 90, 95, 99]

    error_percentiles_df = pd.DataFrame({
        "percentile": percentiles,
        "absolute_error_seconds": np.percentile(
            absolute_errors,
            percentiles,
        ),
    })

    print("\n--- Absolute Error Percentiles ---")

    print(
        error_percentiles_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    error_percentiles_df.to_csv(
        output_dir / "error_percentiles.csv",
        index=False,
    )

    # ========================================================
    # 15. Regression coefficients
    # ========================================================

    fitted_model = pipe.named_steps["model"]

    coefficients = np.asarray(
        fitted_model.coef_
    ).ravel()

    if len(coefficients) != len(FEATURES):
        raise RuntimeError(
            "Coefficient count does not match feature count."
        )

    coefficients_df = pd.DataFrame({
        "feature": FEATURES,
        "coefficient": coefficients,
        "feature_type": [
            "standardized_numerical"
            if col in NUM_FEATURES
            else "binary_passthrough"
            for col in FEATURES
        ],
    })

    coefficients_df["absolute_coefficient"] = (
        coefficients_df["coefficient"].abs()
    )

    coefficients_df = (
        coefficients_df
        .sort_values(
            "absolute_coefficient",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    coefficients_df.to_csv(
        output_dir / "coefficients.csv",
        index=False,
    )

    print("\n--- Regression Coefficients ---")

    print(
        coefficients_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(
        f"\nIntercept: "
        f"{float(fitted_model.intercept_):.4f}"
    )

    # ========================================================
    # 16. Save metrics and model configuration
    # ========================================================

    metrics = {
        "model": MODEL_NAME,
        "route_label": route_label,
        "route_name": selected_route,
        "train_samples": len(train_tbl),
        "test_samples": len(test_tbl),
        "target_cap_seconds": delay_q99,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }

    pd.DataFrame([metrics]).to_csv(
        output_dir / "metrics.csv",
        index=False,
    )

    fitted_preprocessor = (
        pipe.named_steps["preprocessor"]
    )

    fitted_num_pipeline = (
        fitted_preprocessor
        .named_transformers_["num"]
    )

    fitted_bin_pipeline = (
        fitted_preprocessor
        .named_transformers_["bin"]
    )

    num_imputer = (
        fitted_num_pipeline.named_steps["imputer"]
    )

    scaler = (
        fitted_num_pipeline.named_steps["scaler"]
    )

    bin_imputer = (
        fitted_bin_pipeline.named_steps["imputer"]
    )

    model_config = {
        "model": MODEL_NAME,
        "dataset": CSV_PATH.name,
        "route_label": route_label,
        "route_name": selected_route,
        "use_ridge": USE_RIDGE,
        "ridge_alpha": (
            RIDGE_ALPHA if USE_RIDGE else None
        ),
        "test_start": str(TEST_START),
        "train_start": str(train_raw[TIME_COL].min()),
        "train_end": str(train_raw[TIME_COL].max()),
        "test_end": str(test_raw[TIME_COL].max()),
        "valid_events": VALID_EVENTS,
        "target_events": STOP_TARGETS,
        "target_quantile": TARGET_QUANTILE,
        "target_cap_seconds": delay_q99,
        "evaluation_target": (
            "Nonnegative delay capped at training q99"
        ),
        "features": FEATURES,
        "numerical_features": NUM_FEATURES,
        "binary_features": BINARY_FEATURES,
        "numerical_imputation": "training_median",
        "binary_imputation": "training_mode",
        "numerical_standardization": True,
        "binary_standardization": False,
        "numerical_imputation_values": {
            col: float(value)
            for col, value in zip(
                NUM_FEATURES,
                num_imputer.statistics_,
            )
        },
        "binary_imputation_values": {
            col: float(value)
            for col, value in zip(
                BINARY_FEATURES,
                bin_imputer.statistics_,
            )
        },
        "scaler_means": {
            col: float(value)
            for col, value in zip(
                NUM_FEATURES,
                scaler.mean_,
            )
        },
        "scaler_scales": {
            col: float(value)
            for col, value in zip(
                NUM_FEATURES,
                scaler.scale_,
            )
        },
        "intercept": float(
            fitted_model.intercept_
        ),
        "coefficients": {
            col: float(value)
            for col, value in zip(
                FEATURES,
                coefficients,
            )
        },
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

    # ========================================================
    # 17. Visualization: predicted vs actual
    # ========================================================

    plt.figure(figsize=(7, 7))

    plt.scatter(
        y_test,
        y_pred,
        alpha=0.4,
        s=20,
        color="steelblue",
        edgecolors="none",
    )

    axis_max = max(
        float(y_test.max()),
        float(y_pred.max()),
        1.0,
    )

    plt.plot(
        [0, axis_max],
        [0, axis_max],
        "--",
        color="red",
        linewidth=1.5,
        label="Perfect prediction",
    )

    plt.xlim(0, axis_max * 1.05)
    plt.ylim(0, axis_max * 1.05)

    plt.xlabel("Actual Delay (sec)")
    plt.ylabel("Predicted Delay (sec)")

    plt.title(
        f"{MODEL_NAME} — {route_label}\n"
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
        "01_predicted_vs_actual.png",
        output_dir,
    )

    # ========================================================
    # 18. Visualization: signed error distribution
    # ========================================================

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
        linewidth=1.5,
        label="Zero error",
    )

    plt.xlabel("Prediction Error (sec)")
    plt.ylabel("Frequency")

    plt.title(
        f"{MODEL_NAME} — {route_label}\n"
        "Signed Error Distribution"
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.25)

    save_figure(
        "02_error_distribution.png",
        output_dir,
    )

    # ========================================================
    # 19. Visualization: absolute error distribution
    # ========================================================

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
        linewidth=1.5,
        label=f"MAE = {mae:.2f} sec",
    )

    plt.xlabel("Absolute Error (sec)")
    plt.ylabel("Frequency")

    plt.title(
        f"{MODEL_NAME} — {route_label}\n"
        "Absolute Error Distribution"
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.25)

    save_figure(
        "03_absolute_error_distribution.png",
        output_dir,
    )

    # ========================================================
    # 20. Visualization: absolute errors up to 600 sec
    # ========================================================

    errors_within_600 = absolute_errors[
        absolute_errors <= 600
    ]

    errors_above_600 = int(
        np.sum(absolute_errors > 600)
    )

    plt.figure(figsize=(9, 5))

    plt.hist(
        errors_within_600,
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
            linewidth=1.5,
            label=f"MAE = {mae:.2f} sec",
        )

        plt.legend(loc="upper center")

    plt.xlabel("Absolute Error (sec)")
    plt.ylabel("Frequency")

    plt.title(
        f"{MODEL_NAME} — {route_label}\n"
        "Absolute Error Distribution (0–600 sec)"
    )

    plt.text(
        0.98,
        0.95,
        f"Errors above 600 sec: {errors_above_600:,}",
        transform=plt.gca().transAxes,
        horizontalalignment="right",
        verticalalignment="top",
    )

    plt.grid(axis="y", alpha=0.25)

    save_figure(
        "04_error_distribution_600s.png",
        output_dir,
    )

    # ========================================================
    # 21. Visualization: regression coefficients
    # ========================================================

    plot_coef = coefficients_df.sort_values(
        "coefficient"
    )

    colors = [
        "steelblue" if value >= 0 else "indianred"
        for value in plot_coef["coefficient"]
    ]

    plt.figure(figsize=(10, 7))

    plt.barh(
        plot_coef["feature"],
        plot_coef["coefficient"],
        color=colors,
    )

    plt.axvline(
        0,
        color="black",
        linewidth=0.8,
    )

    plt.xlabel("Regression Coefficient (sec)")

    plt.title(
        f"{MODEL_NAME} — {route_label}\n"
        "Regression Coefficients"
    )

    plt.grid(axis="x", alpha=0.25)

    save_figure(
        "05_regression_coefficients.png",
        output_dir,
    )

    print("\n--- Completed ---")

    print(
        f"Results saved to: {output_dir.resolve()}"
    )

    return metrics


# ============================================================
# 22. Main execution
# ============================================================

def main():

    if (
        selected_route_label != "All"
        and selected_route_label not in ROUTES
    ):

        raise ValueError(
            f"Invalid route selection: "
            f"{selected_route_label}"
        )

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
    print(f"{MODEL_NAME.upper()} — PERFORMANCE SUMMARY")
    print("=" * 70)

    print(
        summary_df[
            [
                "route_label",
                "train_samples",
                "test_samples",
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
        MODEL_NAME,
    )


if __name__ == "__main__":
    main()
