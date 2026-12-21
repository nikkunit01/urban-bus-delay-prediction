
"""
AMT Genoa — Delay and Feature Correlation Analysis

Exploratory analysis of relationships between operational, temporal,
spatial, historical, and weather features and observed bus delays.

Analysis:
    - Pooled Pearson and Spearman correlations across selected routes
    - Route-specific Pearson and Spearman correlations
    - Correlation heatmaps
    - Pairwise observation counts

Methodological notes:
    - Feature engineering uses the shared preprocessing implementation.
    - Valid operational events, including missing-delay events, are
      retained during feature engineering.
    - Historical lag features use previously observed delays within
      reconstructed bus journeys.
    - Route progress uses AVL odometer measurements.
    - Only scheduled and unscheduled stop events with valid target
      delays are included in the final correlation analysis.
    - Upstream_Delay and Avg_Delay_By_Stop are excluded.
    - Temperature is included for exploratory purposes only.
    - Signed delays are retained.
    - Target values are clipped at the 0.5th and 99th percentiles
      to reduce the influence of extreme observations.
    - Feature engineering is fitted on the complete selected dataset
      because this script performs descriptive analysis, not predictive
      model training or evaluation.
    - Correlation does not imply causation or predictive importance.

Input:
    monthly_processed_bus_data.csv

Dependency:
    Bus_data_cleaning_and_mapping.py

Outputs:
    results/eda/correlations/

This script does not modify the source dataset or train predictive models.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from bus_data_cleaning_and_mapping import feature_engineering


# --------------------------------------------------
# Configuration
# --------------------------------------------------
DATA_PATH = Path("monthly_processed_bus_data.csv")
OUTPUT_DIR = Path("results/eda/correlations")

TIME_COL = "event date and time"
ROUTE_COL = "Route_Name"
EVENT_COL = "event type (EN)"
TARGET_COL = "Delay(sec)"

SELECTED_ROUTES = [
    "DANTE → ROTONDA",
    "S.EUSEBIO → THAON DI REVEL",
    "S.F. DA PAOLA → VANNUCCI",
]

# Operational events retained during feature engineering.
VALID_EVENTS = {
    "Arrive at terminal",
    "Leave terminal",
    "Pass by",
    "Stop (scheduled)",
    "Stop (unscheduled)",
    "Stop (off-route)",
}

# Eligible target events for the final analysis.
STOP_EVENTS = {
    "Stop (scheduled)",
    "Stop (unscheduled)",
}

# Final XGBoost feature set.
MODEL_FEATURES = [
    "Time from the departure of the trip (sec)",
    "Event_hour",
    "Is_Rush_Hour",
    "Is_Raining",
    "Is_Windy",
    "Lag_1_Delay",
    "Lag_2_Delay",
    "Route_Progress",
    "Beeline_Dist_From_Prev_m",
    "LagMean_3",
    "LagStd_3",
    "Is_Weekend",
]

# Additional variables examined for descriptive purposes.
EXPLORATORY_FEATURES = [
    "temperature",
]

ANALYSIS_FEATURES = MODEL_FEATURES + EXPLORATORY_FEATURES

# Target clipping thresholds for descriptive correlations.
LOWER_QUANTILE = 0.005
UPPER_QUANTILE = 0.99

# Number of features displayed in the heatmaps.
TOP_N_FEATURES = 10

# Visualization settings.
SHOW_PLOTS = True
SHOW_PER_ROUTE_HEATMAPS = False
SAVE_PER_ROUTE_HEATMAPS = True

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


# --------------------------------------------------
# 1. Load and prepare operational events
# --------------------------------------------------
def load_and_prepare_data():
    """Load selected routes while preserving operational event history."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    logging.info("Loading processed AVL dataset...")

    df = pd.read_csv(
        DATA_PATH,
        low_memory=False,
    )

    logging.info(
        "Loaded %s AVL events.",
        f"{len(df):,}",
    )

    required_columns = [
        TIME_COL,
        ROUTE_COL,
        EVENT_COL,
        TARGET_COL,
        "Bus id number",
        "Block number",
        "Trip sequence",
        "Stop ID",
        "Stop_Latitude",
        "Stop_Longitude",
        "Time from the departure of the trip (sec)",
        "Value registered by odometer from the first stop of the trip",
        "Is_Raining",
        "Is_Windy",
        "temperature",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Missing required columns: {missing_columns}"
        )

    # Normalize alternative route-name arrow formats.
    df[ROUTE_COL] = (
        df[ROUTE_COL]
        .astype("string")
        .str.replace("-->", "→", regex=False)
        .str.replace("->", "→", regex=False)
        .str.replace(r"\s*→\s*", " → ", regex=True)
        .str.strip()
    )

    # Retain selected routes and valid operational events.
    df = df.loc[
        df[ROUTE_COL].isin(SELECTED_ROUTES)
        & df[EVENT_COL].isin(VALID_EVENTS)
    ].copy()

    if df.empty:
        raise ValueError(
            "No matching operational events found."
        )

    # Parse event timestamps.
    df[TIME_COL] = pd.to_datetime(
        df[TIME_COL],
        errors="coerce",
    )

    invalid_timestamps = int(df[TIME_COL].isna().sum())

    if invalid_timestamps:
        logging.warning(
            "Excluding %s events with invalid timestamps.",
            f"{invalid_timestamps:,}",
        )

        df = df.dropna(subset=[TIME_COL]).copy()

    # Convert numerical input columns.
    numeric_columns = [
        TARGET_COL,
        "Time from the departure of the trip (sec)",
        "Trip sequence",
        "Stop_Latitude",
        "Stop_Longitude",
        "Value registered by odometer from the first stop of the trip",
        "Is_Raining",
        "Is_Windy",
        "temperature",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        ).replace([np.inf, -np.inf], np.nan)

    # Derive weekend indicator directly from event timestamps.
    df["Is_Weekend"] = (
        df[TIME_COL].dt.dayofweek >= 5
    ).astype(int)

    logging.info(
        "Selected operational events: %s",
        f"{len(df):,}",
    )

    logging.info(
        "Events with missing delays retained for feature engineering: %s",
        f"{df[TARGET_COL].isna().sum():,}",
    )

    return df


# --------------------------------------------------
# 2. Shared feature engineering
# --------------------------------------------------
def build_features(df):
    """Generate features using the shared preprocessing implementation."""

    logging.info("Generating operational and historical features...")

    engineered_frames = []

    for route in SELECTED_ROUTES:

        route_df = df.loc[
            df[ROUTE_COL] == route
        ].copy()

        if route_df.empty:
            logging.warning(
                "No operational events found for route: %s",
                route,
            )
            continue

        route_df = route_df.sort_values(
            TIME_COL,
            kind="mergesort",
        )

        logging.info(
            "Engineering features for %s (%s events).",
            route,
            f"{len(route_df):,}",
        )

        # Fit descriptive preprocessing artifacts separately for
        # each route, consistent with route-specific modeling.
        #
        # The complete route dataset is used here because this is
        # descriptive EDA, not an out-of-sample evaluation.
        df_fe, _, _, _ = feature_engineering(
            route_df,
            is_train=True,
            add_rolling=True,
        )

        engineered_frames.append(df_fe)

    if not engineered_frames:
        raise ValueError(
            "Feature engineering produced no route datasets."
        )

    df_fe = pd.concat(
        engineered_frames,
        ignore_index=True,
    )

    missing_features = [
        col for col in ANALYSIS_FEATURES
        if col not in df_fe.columns
    ]

    if missing_features:
        raise KeyError(
            f"Missing engineered features: {missing_features}"
        )

    logging.info(
        "Feature engineering completed for %s events.",
        f"{len(df_fe):,}",
    )

    return df_fe


# --------------------------------------------------
# 3. Select valid stop-level observations
# --------------------------------------------------
def select_stop_observations(df):
    """Filter eligible target events after feature engineering."""

    stop_df = df.loc[
        df[EVENT_COL].isin(STOP_EVENTS)
    ].copy()

    total_stops = len(stop_df)
    missing_targets = int(
        stop_df[TARGET_COL].isna().sum()
    )

    # Only now exclude missing target values.
    stop_df = stop_df.dropna(
        subset=[TARGET_COL]
    ).copy()

    if stop_df.empty:
        raise ValueError(
            "No stop events with valid delay targets found."
        )

    logging.info(
        "Total eligible stop events: %s",
        f"{total_stops:,}",
    )

    logging.info(
        "Stop events with missing targets: %s",
        f"{missing_targets:,}",
    )

    logging.info(
        "Stop observations used for correlations: %s",
        f"{len(stop_df):,}",
    )

    for route in SELECTED_ROUTES:

        count = int(
            stop_df[ROUTE_COL].eq(route).sum()
        )

        logging.info(
            "%s: %s valid stop observations",
            route,
            f"{count:,}",
        )

    return stop_df


# --------------------------------------------------
# 4. Prepare correlation variables
# --------------------------------------------------
def prepare_for_correlation(frame):
    """Prepare numeric variables and clip descriptive target tails."""

    X = frame[
        ANALYSIS_FEATURES + [TARGET_COL]
    ].copy()

    for col in X.columns:

        X[col] = pd.to_numeric(
            X[col],
            errors="coerce",
        ).replace([np.inf, -np.inf], np.nan)

    # Preserve the shared feature-engineering output, including
    # its lag sentinel values and median-imputed features.
    #
    # A blanket replacement of -1 with NaN is deliberately avoided:
    # -1 can also represent a legitimate signed delay observation.

    lower_bound = X[TARGET_COL].quantile(
        LOWER_QUANTILE
    )

    upper_bound = X[TARGET_COL].quantile(
        UPPER_QUANTILE
    )

    X[TARGET_COL] = X[TARGET_COL].clip(
        lower=lower_bound,
        upper=upper_bound,
    )

    return X, lower_bound, upper_bound


# --------------------------------------------------
# 5. Pearson and Spearman correlations
# --------------------------------------------------
def calculate_correlations(X):
    """Calculate target correlations and pairwise observation counts."""

    pearson_matrix = X.corr(
        method="pearson",
    )

    spearman_matrix = X.corr(
        method="spearman",
    )

    pearson = pearson_matrix[TARGET_COL].drop(
        TARGET_COL
    )

    spearman = spearman_matrix[TARGET_COL].drop(
        TARGET_COL
    )

    # Number of non-missing feature-target pairs contributing
    # to each correlation.
    observations = {
        feature: int(
            (
                X[feature].notna()
                & X[TARGET_COL].notna()
            ).sum()
        )
        for feature in ANALYSIS_FEATURES
    }

    table = pd.DataFrame({
        "Pearson": pearson,
        "Spearman": spearman,
        "Observations": pd.Series(observations),
    })

    table["Feature_Type"] = [
        "Model" if feature in MODEL_FEATURES
        else "Exploratory"
        for feature in table.index
    ]

    # Rank by absolute Pearson correlation.
    table = table.reindex(
        table["Pearson"]
        .abs()
        .sort_values(ascending=False)
        .index
    )

    table.index.name = "Feature"

    return table, pearson_matrix, spearman_matrix


# --------------------------------------------------
# 6. Correlation heatmaps
# --------------------------------------------------
def plot_heatmap(
    X,
    correlation_table,
    title,
    filename,
    show=False,
):
    """Save a Pearson heatmap with a consistent correlation scale."""

    top_features = (
        correlation_table["Pearson"]
        .dropna()
        .abs()
        .sort_values(ascending=False)
        .head(TOP_N_FEATURES)
        .index
        .tolist()
    )

    if not top_features:
        logging.warning(
            "No defined correlations available for: %s",
            title,
        )
        return

    selected_columns = top_features + [TARGET_COL]

    correlation_matrix = X[
        selected_columns
    ].corr(method="pearson")

    fig, ax = plt.subplots(
        figsize=(12, 10)
    )

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        square=True,
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=0.3,
        annot_kws={"size": 9},
        cbar_kws={
            "label": "Pearson correlation",
            "shrink": 0.8,
        },
        ax=ax,
    )

    ax.set_title(
        title,
        fontsize=14,
        pad=15,
    )

    ax.tick_params(
        axis="x",
        rotation=90,
    )

    ax.tick_params(
        axis="y",
        rotation=0,
    )

    fig.tight_layout()

    output_path = OUTPUT_DIR / filename

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    logging.info(
        "Saved heatmap: %s",
        output_path,
    )

    if show:
        plt.show()

    plt.close(fig)


# --------------------------------------------------
# 7. Analyze and export one dataset
# --------------------------------------------------
def analyze_correlations(
    frame,
    label,
    file_prefix,
    save_heatmap=True,
    show_heatmap=False,
):
    """Calculate, print, and export correlations for one dataset."""

    if frame.empty:
        logging.warning(
            "Skipping empty dataset: %s",
            label,
        )
        return None

    X, lower_bound, upper_bound = (
        prepare_for_correlation(frame)
    )

    table, pearson_matrix, spearman_matrix = (
        calculate_correlations(X)
    )

    print(f"\n=== {label} ===")

    print(
        f"Valid stop observations: {len(X):,}"
    )

    print(
        f"Target clipping bounds: "
        f"{lower_bound:.2f} to {upper_bound:.2f} seconds"
    )

    print(
        table.round(3).to_string()
    )

    # Undefined correlations may indicate constant features,
    # insufficient observations, or missing numerical values.
    undefined_features = table.index[
        table["Pearson"].isna()
    ].tolist()

    if undefined_features:
        logging.warning(
            "Undefined Pearson correlations for %s: %s",
            label,
            undefined_features,
        )

    # Export target correlations.
    table.round(4).to_csv(
        OUTPUT_DIR / f"{file_prefix}_correlations.csv"
    )

    # Export complete feature correlation matrices.
    pearson_matrix.round(4).to_csv(
        OUTPUT_DIR / f"{file_prefix}_pearson_matrix.csv"
    )

    spearman_matrix.round(4).to_csv(
        OUTPUT_DIR / f"{file_prefix}_spearman_matrix.csv"
    )

    # Export analysis metadata.
    metadata = pd.DataFrame([{
        "Dataset": label,
        "Stop_Observations": len(X),
        "Lower_Target_Quantile": LOWER_QUANTILE,
        "Upper_Target_Quantile": UPPER_QUANTILE,
        "Lower_Clipping_Bound_sec": lower_bound,
        "Upper_Clipping_Bound_sec": upper_bound,
    }])

    metadata.to_csv(
        OUTPUT_DIR / f"{file_prefix}_metadata.csv",
        index=False,
    )

    if save_heatmap:
        plot_heatmap(
            X=X,
            correlation_table=table,
            title=f"Feature Correlations — {label}",
            filename=f"{file_prefix}_heatmap.png",
            show=show_heatmap,
        )

    return table


# --------------------------------------------------
# Main execution
# --------------------------------------------------
def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load valid operational events, retaining missing delays.
    df = load_and_prepare_data()

    # Generate features before filtering to target events.
    df_fe = build_features(df)

    # Select stop events with valid delay targets.
    stop_df = select_stop_observations(df_fe)

    # --------------------------------------------------
    # Pooled correlation analysis
    # --------------------------------------------------
    logging.info(
        "Calculating pooled correlations..."
    )

    analyze_correlations(
        frame=stop_df,
        label="All Selected Routes (Pooled)",
        file_prefix="pooled",
        save_heatmap=True,
        show_heatmap=SHOW_PLOTS,
    )

    # --------------------------------------------------
    # Route-specific correlation analysis
    # --------------------------------------------------
    for route_number, route in enumerate(
        SELECTED_ROUTES,
        start=1,
    ):

        route_df = stop_df.loc[
            stop_df[ROUTE_COL] == route
        ].copy()

        logging.info(
            "Calculating correlations for route %s...",
            route_number,
        )

        analyze_correlations(
            frame=route_df,
            label=route,
            file_prefix=f"route{route_number}",
            save_heatmap=(
                SAVE_PER_ROUTE_HEATMAPS
                or SHOW_PER_ROUTE_HEATMAPS
            ),
            show_heatmap=(
                SHOW_PLOTS
                and SHOW_PER_ROUTE_HEATMAPS
            ),
        )

    logging.info(
        "Delay correlation analysis completed successfully."
    )

    logging.info(
        "Results saved to: %s",
        OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()
