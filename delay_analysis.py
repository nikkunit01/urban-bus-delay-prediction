
"""
AMT Genoa — Route-Level Delay Analysis

Exploratory Data Analysis (EDA) of bus delays across three selected routes.

Analysis:
    - Route-specific delay distributions
    - Average delay by hour of the day
    - Average delay by day of the week
    - Route-level delay quantiles
    - Observation counts for temporal delay profiles

Methodological notes:
    - Only scheduled and unscheduled stop events are analyzed.
    - Events with missing delay values are excluded from this analysis.
    - Negative delays (early arrivals) are converted to zero to analyze
      non-negative lateness.
    - Route-specific 99th percentile clipping is applied only to
      histogram visualizations.
    - Hourly averages, weekday averages, and delay quantiles use
      uncapped, non-negative delay values.
    - Observation counts indicate the number of valid delay measurements
      contributing to each average.

Input:
    monthly_processed_bus_data.csv

Outputs:
    results/eda/delay_distribution_route1.png
    results/eda/delay_distribution_route2.png
    results/eda/delay_distribution_route3.png
    results/eda/average_delay_by_hour.png
    results/eda/average_delay_by_weekday.png
    results/eda/delay_quantiles.csv
    results/eda/hourly_delay_statistics.csv
    results/eda/weekday_delay_statistics.csv

This script performs descriptive analysis only.
It does not modify the source dataset or train predictive models.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import StrMethodFormatter


# --------------------------------------------------
# Configuration
# --------------------------------------------------
DATA_PATH = Path("monthly_processed_bus_data.csv")
OUTPUT_DIR = Path("results/eda")

DATE_COL = "event date and time"
ROUTE_COL = "Route_Name"
EVENT_COL = "event type (EN)"
DELAY_COL = "Delay(sec)"

SELECTED_ROUTES = [
    "DANTE → ROTONDA",
    "S.EUSEBIO → THAON DI REVEL",
    "S.F. DA PAOLA → VANNUCCI",
]

STOP_EVENTS = {
    "Stop (scheduled)",
    "Stop (unscheduled)",
}

WEEKDAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

# Normalize alternative route-name arrow formats.
ARROW_NORMALIZE = True

# Display figures as well as saving them.
SHOW_PLOTS = True

# Consistent colors across route-level visualizations.
ROUTE_COLORS = {
    SELECTED_ROUTES[0]: "tab:blue",
    SELECTED_ROUTES[1]: "tab:orange",
    SELECTED_ROUTES[2]: "tab:green",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


# --------------------------------------------------
# Helper functions
# --------------------------------------------------
def save_plot(fig, filename):
    """Save a figure and optionally display it."""

    fig.tight_layout()

    output_path = OUTPUT_DIR / filename

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    logging.info("Saved plot: %s", output_path)

    if SHOW_PLOTS:
        plt.show()

    plt.close(fig)


def clip_by_route_q99(route_df):
    """Clip delays at the route-specific 99th percentile.

    Used exclusively for histogram visualization.
    Original delay values remain unchanged.
    """

    q99 = route_df[DELAY_COL].quantile(0.99)

    route_df = route_df.copy()

    route_df["Delay_clipped"] = np.minimum(
        route_df[DELAY_COL],
        q99,
    )

    return route_df, q99


def load_and_prepare_data():
    """Load the required columns and prepare stop-level delay data."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    required_columns = [
        DATE_COL,
        ROUTE_COL,
        EVENT_COL,
        DELAY_COL,
    ]

    logging.info("Loading dataset...")

    df = pd.read_csv(
        DATA_PATH,
        usecols=required_columns,
        low_memory=False,
    )

    logging.info("Loaded %s AVL events.", f"{len(df):,}")

    # Normalize route names for consistent filtering.
    if ARROW_NORMALIZE:
        df[ROUTE_COL] = (
            df[ROUTE_COL]
            .str.replace("-->", "→", regex=False)
            .str.replace("->", "→", regex=False)
        )

    # Retain only the selected routes and eligible stop events.
    df = df.loc[
        df[ROUTE_COL].isin(SELECTED_ROUTES)
        & df[EVENT_COL].isin(STOP_EVENTS)
    ].copy()

    logging.info(
        "Selected %s stop events across the three routes.",
        f"{len(df):,}",
    )

    if df.empty:
        raise ValueError(
            "No matching stop events found for the selected routes."
        )

    # Parse timestamps.
    df[DATE_COL] = pd.to_datetime(
        df[DATE_COL],
        errors="coerce",
    )

    invalid_timestamps = int(df[DATE_COL].isna().sum())

    if invalid_timestamps:
        logging.warning(
            "%s selected events contain invalid timestamps.",
            invalid_timestamps,
        )

    # Convert delay values to numeric.
    df[DELAY_COL] = pd.to_numeric(
        df[DELAY_COL],
        errors="coerce",
    )

    missing_delays = int(df[DELAY_COL].isna().sum())
    negative_delays = int(df[DELAY_COL].lt(0).sum())

    logging.info(
        "Stop events with missing delays: %s",
        f"{missing_delays:,}",
    )

    logging.info(
        "Negative delays converted to zero: %s",
        f"{negative_delays:,}",
    )

    # Analyze non-negative lateness rather than signed schedule deviation.
    df[DELAY_COL] = df[DELAY_COL].clip(lower=0)

    # Missing targets are excluded from descriptive delay statistics.
    # This does not modify the processed dataset or model event histories.
    df = df.dropna(subset=[DELAY_COL]).copy()

    if df.empty:
        raise ValueError(
            "No valid delay observations found for the selected routes."
        )

    # Derive temporal features.
    df["Event_hour"] = df[DATE_COL].dt.hour

    df["Day_of_Week"] = pd.Categorical(
        df[DATE_COL].dt.day_name(),
        categories=WEEKDAY_ORDER,
        ordered=True,
    )

    logging.info(
        "Valid stop-level delay observations: %s",
        f"{len(df):,}",
    )

    for route in SELECTED_ROUTES:
        route_count = int(df[ROUTE_COL].eq(route).sum())

        logging.info(
            "%s: %s valid observations",
            route,
            f"{route_count:,}",
        )

        if route_count == 0:
            logging.warning(
                "No valid delay observations for route: %s",
                route,
            )

    return df


# --------------------------------------------------
# 1. Route-specific delay distributions
# --------------------------------------------------
def plot_delay_distributions(df):
    """Generate delay histograms with route-specific q99 clipping."""

    logging.info("Generating route-level delay distributions...")

    for route_number, route in enumerate(
        SELECTED_ROUTES,
        start=1,
    ):
        sub = df.loc[df[ROUTE_COL] == route].copy()

        if sub.empty:
            continue

        sub, q99 = clip_by_route_q99(sub)

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.hist(
            sub["Delay_clipped"],
            bins="auto",
            color=ROUTE_COLORS[route],
        )

        ax.set_title(
            f"Delay Distribution (Stops Only)\n"
            f"{route} — clipped at 99th percentile = {q99:.0f}s"
        )

        ax.set_xlabel("Delay (seconds)")
        ax.set_ylabel("Count")

        ax.yaxis.set_major_formatter(
            StrMethodFormatter("{x:,.0f}")
        )

        ax.grid(
            True,
            alpha=0.25,
            linestyle=":",
        )

        ax.set_axisbelow(True)

        save_plot(
            fig,
            f"delay_distribution_route{route_number}.png",
        )


# --------------------------------------------------
# 2. Average delay by hour
# --------------------------------------------------
def analyze_hourly_delays(df):
    """Calculate and visualize hourly mean delays and sample counts."""

    logging.info("Analyzing hourly delay profiles...")

    hourly_profiles = (
        df.groupby(
            [ROUTE_COL, "Event_hour"],
            observed=True,
        )[DELAY_COL]
        .agg(
            Average_Delay_sec="mean",
            Observations="count",
        )
        .reset_index()
    )

    # Export hourly statistics.
    hourly_profiles.round(2).to_csv(
        OUTPUT_DIR / "hourly_delay_statistics.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for route in SELECTED_ROUTES:
        hourly = hourly_profiles.loc[
            hourly_profiles[ROUTE_COL] == route
        ]

        if hourly.empty:
            continue

        # Missing hours remain NaN rather than being treated as zero delay.
        hourly = (
            hourly.set_index("Event_hour")
            .reindex(range(24))
        )

        ax.plot(
            hourly.index,
            hourly["Average_Delay_sec"],
            marker="o",
            color=ROUTE_COLORS[route],
            label=route,
        )

    ax.set_title(
        "Average Delay by Hour of Day (Stops Only)"
    )

    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Average delay (seconds)")
    ax.set_xticks(range(0, 24, 2))

    ax.grid(
        True,
        alpha=0.25,
        linestyle=":",
    )

    ax.legend()

    save_plot(
        fig,
        "average_delay_by_hour.png",
    )

    return hourly_profiles


# --------------------------------------------------
# 3. Average delay by weekday
# --------------------------------------------------
def analyze_weekday_delays(df):
    """Calculate and visualize weekday mean delays and sample counts."""

    logging.info("Analyzing weekday delay profiles...")

    weekday_profiles = (
        df.groupby(
            [ROUTE_COL, "Day_of_Week"],
            observed=True,
        )[DELAY_COL]
        .agg(
            Average_Delay_sec="mean",
            Observations="count",
        )
        .reset_index()
    )

    # Export weekday statistics.
    weekday_profiles.round(2).to_csv(
        OUTPUT_DIR / "weekday_delay_statistics.csv",
        index=False,
    )

    weekday_wide = (
        weekday_profiles.pivot(
            index="Day_of_Week",
            columns=ROUTE_COL,
            values="Average_Delay_sec",
        )
        .reindex(WEEKDAY_ORDER)
    )

    fig, ax = plt.subplots(figsize=(10, 5.5))

    x = np.arange(len(WEEKDAY_ORDER))

    routes_present = [
        route
        for route in SELECTED_ROUTES
        if route in weekday_wide.columns
    ]

    n_routes = len(routes_present)
    width = 0.8 / max(n_routes, 1)

    for i, route in enumerate(routes_present):
        offset = i * width - (n_routes - 1) * width / 2

        ax.bar(
            x + offset,
            weekday_wide[route].values,
            width=width,
            color=ROUTE_COLORS[route],
            label=route,
        )

    ax.set_title(
        "Average Delay by Day of Week (Stops Only)"
    )

    ax.set_xlabel("Day of week")
    ax.set_ylabel("Average delay (seconds)")

    ax.set_xticks(x)
    ax.set_xticklabels(WEEKDAY_ORDER)

    ax.grid(
        True,
        axis="y",
        alpha=0.25,
        linestyle=":",
    )

    ax.set_axisbelow(True)
    ax.legend()

    save_plot(
        fig,
        "average_delay_by_weekday.png",
    )

    return weekday_profiles


# --------------------------------------------------
# 4. Route-level delay quantiles
# --------------------------------------------------
def summarize_delay_quantiles(df):
    """Calculate uncapped, non-negative delay quantiles by route."""

    logging.info("Calculating route-level delay quantiles...")

    records = []

    for route in SELECTED_ROUTES:
        sub = df.loc[
            df[ROUTE_COL] == route,
            DELAY_COL,
        ]

        if sub.empty:
            continue

        quantiles = sub.quantile(
            [0.50, 0.90, 0.95, 0.99]
        )

        records.append({
            "Route": route,
            "Observations": int(sub.count()),
            "Median_sec": quantiles.loc[0.50],
            "P90_sec": quantiles.loc[0.90],
            "P95_sec": quantiles.loc[0.95],
            "P99_sec": quantiles.loc[0.99],
        })

    summary = pd.DataFrame(records).round(1)

    print(
        "\n=== Delay Quantiles per Route "
        "(Stops Only; Seconds) ==="
    )

    print(summary.to_string(index=False))

    summary.to_csv(
        OUTPUT_DIR / "delay_quantiles.csv",
        index=False,
    )

    logging.info("Saved route-level delay quantiles.")

    return summary


# --------------------------------------------------
# Main execution
# --------------------------------------------------
def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_and_prepare_data()

    plot_delay_distributions(df)

    analyze_hourly_delays(df)

    analyze_weekday_delays(df)

    summarize_delay_quantiles(df)

    logging.info(
        "Delay analysis completed successfully."
    )


if __name__ == "__main__":
    main()
