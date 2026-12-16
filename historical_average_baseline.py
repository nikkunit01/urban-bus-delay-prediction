"""
Historical Average (HA) baseline for AMT Genoa bus delay prediction.

Methodology:
    - Fixed chronological train/test split.
    - Scheduled and unscheduled stop events with valid delays.
    - Train-only 99th-percentile target capping.
    - Historical averages by AMT stop code, hour and weekend.
    - Stop-level and route-level fallback predictions.
    - Independent evaluation for each selected route.

Input:
    monthly_processed_bus_data.csv

Output:
    results/models/HA/ROUTE_1/
    results/models/HA/ROUTE_2/
    results/models/HA/ROUTE_3/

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


# ============================================================
# 1. Configuration
# ============================================================

CSV_PATH = Path("monthly_processed_bus_data.csv")
OUTPUT_ROOT = Path("results/models/HA")

ROUTES = {
    "Route 1": "DANTE --> ROTONDA",
    "Route 2": "S.EUSEBIO --> THAON DI REVEL",
    "Route 3": "S.F. DA PAOLA --> VANNUCCI",
}

# Options: "All", "Route 1", "Route 2", "Route 3"
selected_route_label = "Route 3"

# Same chronological split as XGBoost.
TEST_START = pd.Timestamp("2023-10-10 00:00:00")

TIME_COL = "event date and time"
TARGET_COL = "Delay(sec)"
EVENT_COL = "event type (EN)"
ROUTE_COL = "Route_Name"
STOP_KEY = "AMT Bus stop code"

STOP_TARGETS = [
    "Stop (scheduled)",
    "Stop (unscheduled)",
]

USE_IS_WEEKEND = True
TARGET_QUANTILE = 0.99

SHOW_PLOTS = False
FIGURE_DPI = 300

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s",
)


# ============================================================
# 2. Figure saving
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
# 3. Load and prepare dataset
# ============================================================

def load_data():
    """Load the required columns and prepare baseline inputs."""

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {CSV_PATH.resolve()}"
        )

    required_columns = [
        TIME_COL,
        TARGET_COL,
        EVENT_COL,
        ROUTE_COL,
        STOP_KEY,
    ]

    available_columns = pd.read_csv(
        CSV_PATH,
        nrows=0,
    ).columns

    missing_columns = [
        col for col in required_columns
        if col not in available_columns
    ]

    if missing_columns:
        raise KeyError(
            f"Missing required columns: {missing_columns}"
        )

    logging.info("Loading dataset...")

    df = pd.read_csv(
        CSV_PATH,
        usecols=required_columns,
        low_memory=False,
    )

    logging.info(
        "Loaded AVL events: %s",
        f"{len(df):,}",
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

    df = df.dropna(subset=[TIME_COL]).copy()

    # Normalize AMT stop identifiers.
    stop_codes = pd.to_numeric(
        df[STOP_KEY],
        errors="coerce",
    ).replace([np.inf, -np.inf], np.nan)

    stop_codes = stop_codes.where(
        stop_codes.notna()
        & (stop_codes % 1 == 0)
    )

    df[STOP_KEY] = stop_codes.astype("Int64")

    # Derive temporal features directly from timestamps.
    df["Event_hour"] = (
        df[TIME_COL].dt.hour.astype("int8")
    )

    df["Is_Weekend"] = (
        df[TIME_COL].dt.dayofweek >= 5
    ).astype("int8")

    # Retain only the three selected routes.
    df = df.loc[
        df[ROUTE_COL].isin(ROUTES.values())
    ].copy()

    # The baseline does not require non-stop events
    # because it does not construct sequential features.
    df = df.loc[
        df[EVENT_COL].isin(STOP_TARGETS)
    ].copy()

    logging.info(
        "Eligible stop events across selected routes: %s",
        f"{len(df):,}",
    )

    logging.info(
        "Stop events with missing delays: %s",
        f"{df[TARGET_COL].isna().sum():,}",
    )

    # Only observed targets are eligible for supervised
    # baseline fitting and evaluation.
    df = df.dropna(subset=[TARGET_COL]).copy()

    df = df.sort_values(
        TIME_COL,
        kind="mergesort",
    ).reset_index(drop=True)

    logging.info(
        "Eligible stop events with valid delays: %s",
        f"{len(df):,}",
    )

    return df


# ============================================================
# 4. Historical Average model
# ============================================================

def run_route(base_data, route_label):
    """Fit and evaluate the HA baseline for one route."""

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
            f"No eligible stop events for {selected_route}"
        )

    df = df.sort_values(
        TIME_COL,
        kind="mergesort",
    )

    print("\n" + "=" * 70)
    print(f"HISTORICAL AVERAGE — {route_label}")
    print(selected_route)
    print("=" * 70)

    # ========================================================
    # 5. Chronological train/test split
    # ========================================================

    train_stop = df.loc[
        df[TIME_COL] < TEST_START
    ].copy()

    test_stop = df.loc[
        df[TIME_COL] >= TEST_START
    ].copy()

    if train_stop.empty or test_stop.empty:
        raise ValueError(
            f"Empty training or testing subset for {route_label}"
        )

    print("\n--- Dataset Overview ---")

    print(f"Total labeled stops: {len(df):,}")
    print(f"Training stops:      {len(train_stop):,}")
    print(f"Testing stops:       {len(test_stop):,}")

    print("\nTraining period:")
    print(
        f"{train_stop[TIME_COL].min()} "
        f"to {train_stop[TIME_COL].max()}"
    )

    print("\nTesting period:")
    print(
        f"{test_stop[TIME_COL].min()} "
        f"to {test_stop[TIME_COL].max()}"
    )

    # ========================================================
    # 6. Train-only target capping
    # ========================================================

    # Early arrivals are treated as zero positive delay.
    # The upper cap is fitted only on valid training
    # stop targets.
    delay_q99 = float(
        train_stop[TARGET_COL]
        .clip(lower=0)
        .quantile(TARGET_QUANTILE)
    )

    if not np.isfinite(delay_q99) or delay_q99 < 0:
        raise ValueError(
            f"Invalid target cap: {delay_q99}"
        )

    train_stop[TARGET_COL] = (
        train_stop[TARGET_COL]
        .clip(lower=0, upper=delay_q99)
    )

    test_stop[TARGET_COL] = (
        test_stop[TARGET_COL]
        .clip(lower=0, upper=delay_q99)
    )

    print("\n--- Target Capping ---")

    print(
        f"Training target q99: {delay_q99:.2f} sec"
    )

    # ========================================================
    # 7. Fit historical averages on training data
    # ========================================================

    group_cols = [
        STOP_KEY,
        "Event_hour",
    ]

    if USE_IS_WEEKEND:
        group_cols.append("Is_Weekend")

    # Primary prediction:
    # Stop × Hour × Weekend.
    mean_by_stop_hour = (
        train_stop
        .groupby(group_cols, observed=True)[TARGET_COL]
        .mean()
    )

    # First fallback:
    # Historical mean at the same stop.
    mean_by_stop = (
        train_stop
        .groupby(STOP_KEY, observed=True)[TARGET_COL]
        .mean()
    )

    # Second fallback:
    # Overall historical mean for the selected route.
    overall_mean = float(
        train_stop[TARGET_COL].mean()
    )

    print("\n--- Historical Average Model ---")

    print(f"Prediction key: {group_cols}")

    print(
        f"Historical combinations: "
        f"{len(mean_by_stop_hour):,}"
    )

    print(
        f"Stops with historical averages: "
        f"{len(mean_by_stop):,}"
    )

    print(
        f"Overall training mean: "
        f"{overall_mean:.2f} sec"
    )

    # ========================================================
    # 8. Predict with hierarchical fallbacks
    # ========================================================

    test_index = pd.MultiIndex.from_frame(
        test_stop[group_cols]
    )

    pred_primary = (
        mean_by_stop_hour
        .reindex(test_index)
        .to_numpy(dtype=float)
    )

    pred_stop = (
        test_stop[STOP_KEY]
        .map(mean_by_stop)
        .to_numpy(dtype=float, na_value=np.nan)
    )

    # Use the primary prediction whenever available.
    predictions = np.where(
        np.isnan(pred_primary),
        pred_stop,
        pred_primary,
    )

    # Use the overall route mean when both previous
    # predictions are unavailable.
    predictions = np.where(
        np.isnan(predictions),
        overall_mean,
        predictions,
    )

    predictions = np.clip(
        predictions,
        0,
        delay_q99,
    )

    # ========================================================
    # 9. Model evaluation
    # ========================================================

    y_true = test_stop[TARGET_COL].to_numpy(
        dtype=float
    )

    y_pred = predictions

    mae = float(
        mean_absolute_error(y_true, y_pred)
    )

    mse = float(
        mean_squared_error(y_true, y_pred)
    )

    rmse = float(np.sqrt(mse))

    r2 = (
        float(r2_score(y_true, y_pred))
        if len(y_true) >= 2 else np.nan
    )

    print("\n--- Holdout Performance ---")

    print(f"MAE:  {mae:.2f} sec")
    print(f"MSE:  {mse:.2f} sec²")
    print(f"RMSE: {rmse:.2f} sec")
    print(f"R²:   {r2:.4f}")

    # ========================================================
    # 10. Fallback usage
    # ========================================================

    used_primary = int(
        np.sum(~np.isnan(pred_primary))
    )

    used_stop = int(
        np.sum(
            np.isnan(pred_primary)
            & ~np.isnan(pred_stop)
        )
    )

    used_overall = int(
        np.sum(
            np.isnan(pred_primary)
            & np.isnan(pred_stop)
        )
    )

    n_test = len(test_stop)

    if used_primary + used_stop + used_overall != n_test:
        raise RuntimeError(
            "Fallback counts do not match test size."
        )

    primary_name = (
        "Stop × Hour × Weekend"
        if USE_IS_WEEKEND
        else "Stop × Hour"
    )

    fallback_df = pd.DataFrame({
        "prediction_level": [
            primary_name,
            "Stop only",
            "Overall route mean",
        ],
        "observations": [
            used_primary,
            used_stop,
            used_overall,
        ],
    })

    fallback_df["percentage"] = (
        100 * fallback_df["observations"] / n_test
    )

    print("\n--- Fallback Usage ---")

    print(
        fallback_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    fallback_df.to_csv(
        output_dir / "fallback_usage.csv",
        index=False,
    )

    # ========================================================
    # 11. Error percentiles
    # ========================================================

    signed_errors = y_pred - y_true
    absolute_errors = np.abs(signed_errors)

    percentiles = [50, 75, 90, 95, 99]

    percentile_values = np.percentile(
        absolute_errors,
        percentiles,
    )

    error_percentiles_df = pd.DataFrame({
        "percentile": percentiles,
        "absolute_error_seconds": percentile_values,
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
    # 12. Save model metrics
    # ========================================================

    metrics = {
        "model": "Historical Average",
        "route_label": route_label,
        "route_name": selected_route,
        "train_samples": len(train_stop),
        "test_samples": len(test_stop),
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

    # Save the model configuration for reproducibility.
    model_config = {
        "model": "Historical Average",
        "dataset": CSV_PATH.name,
        "route_label": route_label,
        "route_name": selected_route,
        "stop_identifier": STOP_KEY,
        "prediction_key": group_cols,
        "use_is_weekend": USE_IS_WEEKEND,
        "target_quantile": TARGET_QUANTILE,
        "target_cap_seconds": delay_q99,
        "test_start": str(TEST_START),
        "train_start": str(train_stop[TIME_COL].min()),
        "train_end": str(train_stop[TIME_COL].max()),
        "test_end": str(test_stop[TIME_COL].max()),
        "target_events": STOP_TARGETS,
        "evaluation_target": (
            "Nonnegative delay capped at training q99"
        ),
        "fallback_order": [
            primary_name,
            "Stop only",
            "Overall route mean",
        ],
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
    # 13. Visualization: predicted vs actual
    # ========================================================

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
        linestyle="--",
        color="red",
        linewidth=1.5,
        label="Perfect prediction",
    )

    plt.xlim(0, axis_max * 1.05)
    plt.ylim(0, axis_max * 1.05)

    plt.xlabel("Actual Delay (sec)")
    plt.ylabel("Predicted Delay (sec)")

    plt.title(
        f"Historical Average — {route_label}\n"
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
    # 14. Visualization: signed error distribution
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
        f"Historical Average — {route_label}\n"
        "Signed Error Distribution"
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.25)

    save_figure(
        "02_error_distribution.png",
        output_dir,
    )

    # ========================================================
    # 15. Visualization: absolute error distribution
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
        f"Historical Average — {route_label}\n"
        "Absolute Error Distribution"
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.25)

    save_figure(
        "03_absolute_error_distribution.png",
        output_dir,
    )

    # ========================================================
    # 16. Visualization: absolute errors up to 600 sec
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

        plt.legend()

    plt.xlabel("Absolute Error (sec)")
    plt.ylabel("Frequency")

    plt.title(
        f"Historical Average — {route_label}\n"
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
    # 17. Visualization: fallback usage
    # ========================================================

    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        fallback_df["prediction_level"],
        fallback_df["percentage"],
        color=[
            "steelblue",
            "darkorange",
            "gray",
        ],
    )

    for bar, percentage in zip(
        bars,
        fallback_df["percentage"],
    ):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{percentage:.1f}%",
            ha="center",
        )

    plt.ylim(0, 110)
    plt.ylabel("Test Observations (%)")

    plt.title(
        f"Historical Average — {route_label}\n"
        "Prediction and Fallback Usage"
    )

    plt.grid(axis="y", alpha=0.25)

    save_figure(
        "05_fallback_usage.png",
        output_dir,
    )

    print("\n--- Completed ---")

    print(
        f"Results saved to: {output_dir.resolve()}"
    )

    return metrics


# ============================================================
# 18. Main execution
# ============================================================

def main():

    if (
        selected_route_label != "All"
        and selected_route_label not in ROUTES
    ):

        raise ValueError(
            f"Invalid route selection: {selected_route_label}"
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
    print("HISTORICAL AVERAGE — PERFORMANCE SUMMARY")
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

    # Only write the all-routes summary when all three
    # routes have been evaluated.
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
        "Historical Average evaluation completed."
    )


if __name__ == "__main__":
    main()