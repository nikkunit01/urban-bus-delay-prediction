
"""
AMT Genoa — Passenger Occupancy and Movement Analysis

Exploratory Data Analysis (EDA) of passenger activity across the
public transport network.

Analysis:
    - Passenger occupancy statistics and missingness
    - IQR-based occupancy outlier detection
    - Passenger occupancy distribution
    - Average daily passenger movements by weekday
    - Average hourly passenger movements
    - Boarding and alighting activity by door
    - Daily passenger movement trends
    - Passenger occupancy heatmap by weekday and hour

Methodological notes:
    - Onboard occupancy represents a snapshot of the number of
      passengers present at an event, not unique passengers.
    - Passenger movements represent boardings plus alightings.
    - Occupancy and passenger movement analyses use separate
      event filters.
    - Missing occupancy observations are excluded from occupancy
      statistics, rather than replaced with zero.
    - Negative passenger counts are treated as invalid observations.
    - IQR outliers are flagged but not removed, because high occupancy
      may reflect genuine crowding.
    - Temporal movement statistics are normalized by observed days.
    - The first and last calendar dates are excluded from normalized
      temporal profiles because they represent partial days.
    - Passenger movements should not be interpreted as unique
      passengers or completed passenger journeys.

Input:
    monthly_processed_bus_data.csv

Outputs:
    results/eda/passengers/

This script performs descriptive analysis only.
It does not modify the source dataset or train predictive models.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import StrMethodFormatter


# --------------------------------------------------
# Configuration
# --------------------------------------------------
DATA_PATH = Path("monthly_processed_bus_data.csv")
OUTPUT_DIR = Path("results/eda/passengers")

TIME_COL = "event date and time"
EVENT_COL = "event type (EN)"
OCCUPANCY_COL = "Number of passengers on board"
MOVEMENT_COL = "Total_Passengers"

BOARDING_COLS = [
    f"Passengers got on from door {i}"
    for i in range(1, 5)
]

ALIGHTING_COLS = [
    f"Passengers got off from door {i}"
    for i in range(1, 5)
]

# Preserve the original occupancy event selection.
OCCUPANCY_EVENTS = {
    "Stop (scheduled)",
    "Arrive at terminal",
}

# Include terminal departures, which contain passenger movements.
MOVEMENT_EVENTS = {
    "Stop (scheduled)",
    "Stop (unscheduled)",
    "Arrive at terminal",
    "Leave terminal",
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

SHOW_PLOTS = True
EXCLUDE_BOUNDARY_DAYS = True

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


def save_table(table, filename, index=False):
    """Export a statistical summary as a CSV file."""

    output_path = OUTPUT_DIR / filename

    table.to_csv(
        output_path,
        index=index,
    )

    logging.info("Saved table: %s", output_path)


def format_count_axis(ax):
    """Apply consistent formatting to count-based charts."""

    ax.yaxis.set_major_formatter(
        StrMethodFormatter("{x:,.0f}")
    )

    ax.grid(
        axis="y",
        linestyle=":",
        alpha=0.4,
    )

    ax.set_axisbelow(True)


# --------------------------------------------------
# 1. Load and prepare the dataset
# --------------------------------------------------
def load_and_prepare_data():
    """Load required columns and validate passenger measurements."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    required_columns = [
        TIME_COL,
        EVENT_COL,
        OCCUPANCY_COL,
        MOVEMENT_COL,
    ] + BOARDING_COLS + ALIGHTING_COLS

    # Check the CSV header before loading the full dataset.
    available_columns = pd.read_csv(
        DATA_PATH,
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

    logging.info("Loading dataset for passenger analysis...")

    df = pd.read_csv(
        DATA_PATH,
        usecols=required_columns,
        low_memory=False,
    )

    logging.info(
        "Loaded %s AVL events.",
        f"{len(df):,}",
    )

    df[TIME_COL] = pd.to_datetime(
        df[TIME_COL],
        errors="coerce",
    )

    invalid_timestamps = int(
        df[TIME_COL].isna().sum()
    )

    if invalid_timestamps:
        logging.warning(
            "Events with invalid timestamps: %s",
            f"{invalid_timestamps:,}",
        )

    numeric_columns = [
        OCCUPANCY_COL,
        MOVEMENT_COL,
    ] + BOARDING_COLS + ALIGHTING_COLS

    # Preserve missing values and flag invalid negative counts.
    for col in numeric_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        ).replace([np.inf, -np.inf], np.nan)

        negative_count = int(
            df[col].lt(0).sum()
        )

        if negative_count:
            logging.warning(
                "%s: %s negative values treated as missing.",
                col,
                f"{negative_count:,}",
            )

            df[col] = df[col].mask(
                df[col] < 0
            )

    # Derive calendar features directly from event timestamps.
    df["Date"] = df[TIME_COL].dt.normalize()

    df["Event_hour"] = df[TIME_COL].dt.hour

    df["Day_of_Week"] = pd.Categorical(
        df[TIME_COL].dt.day_name(),
        categories=WEEKDAY_ORDER,
        ordered=True,
    )

    return df


# --------------------------------------------------
# 2. Separate occupancy and movement datasets
# --------------------------------------------------
def prepare_analysis_subsets(df):
    """Create separate datasets for occupancy and movement analysis."""

    occupancy_df = df.loc[
        df[EVENT_COL].isin(OCCUPANCY_EVENTS)
    ].copy()

    movement_df = df.loc[
        df[EVENT_COL].isin(MOVEMENT_EVENTS)
    ].copy()

    logging.info(
        "Occupancy analysis events: %s",
        f"{len(occupancy_df):,}",
    )

    logging.info(
        "Passenger movement analysis events: %s",
        f"{len(movement_df):,}",
    )

    # Compare selected movement events with the complete dataset.
    all_movements = df[MOVEMENT_COL].sum(
        min_count=1
    )

    selected_movements = movement_df[MOVEMENT_COL].sum(
        min_count=1
    )

    excluded_movements = df.loc[
        ~df[EVENT_COL].isin(MOVEMENT_EVENTS),
        MOVEMENT_COL,
    ].sum()

    logging.info(
        "Passenger movements across all events: %s",
        f"{all_movements:,.0f}",
    )

    logging.info(
        "Passenger movements across selected events: %s",
        f"{selected_movements:,.0f}",
    )

    logging.info(
        "Passenger movements outside selected events: %s",
        f"{excluded_movements:,.0f}",
    )

    summary = pd.DataFrame([{
        "Total_AVL_Events": len(df),
        "Occupancy_Events": len(occupancy_df),
        "Movement_Events": len(movement_df),
        "All_Event_Passenger_Movements": all_movements,
        "Selected_Event_Passenger_Movements": selected_movements,
        "Excluded_Event_Passenger_Movements": excluded_movements,
        "Valid_Movement_Observations": (
            movement_df[MOVEMENT_COL].count()
        ),
        "Missing_Movement_Observations": (
            movement_df[MOVEMENT_COL].isna().sum()
        ),
    }])

    save_table(
        summary,
        "passenger_analysis_scope.csv",
    )

    return occupancy_df, movement_df


# --------------------------------------------------
# 3. Passenger occupancy statistics
# --------------------------------------------------
def analyze_occupancy(occupancy_df):
    """Calculate descriptive statistics and occupancy missingness."""

    occupancy = occupancy_df[OCCUPANCY_COL].dropna()

    if occupancy.empty:
        raise ValueError(
            "No valid passenger occupancy observations found."
        )

    total_events = len(occupancy_df)
    valid_count = len(occupancy)
    missing_count = total_events - valid_count

    missing_pct = (
        missing_count / total_events * 100
    )

    summary = pd.DataFrame([{
        "Total_Events": total_events,
        "Valid_Observations": valid_count,
        "Missing_Observations": missing_count,
        "Missing_Percentage": missing_pct,
        "Mean": occupancy.mean(),
        "Std": occupancy.std(),
        "Minimum": occupancy.min(),
        "Q1": occupancy.quantile(0.25),
        "Median": occupancy.median(),
        "Q3": occupancy.quantile(0.75),
        "P95": occupancy.quantile(0.95),
        "P99": occupancy.quantile(0.99),
        "Maximum": occupancy.max(),
    }])

    print("\n=== Passenger Occupancy Statistics ===")
    print(summary.T.round(2).to_string(header=False))

    save_table(
        summary.round(4),
        "occupancy_statistics.csv",
    )

    return occupancy


# --------------------------------------------------
# 4. IQR-based occupancy outlier detection
# --------------------------------------------------
def analyze_occupancy_outliers(occupancy):
    """Identify moderate and extreme outliers without removing them."""

    q1 = occupancy.quantile(0.25)
    q3 = occupancy.quantile(0.75)
    iqr = q3 - q1

    lower_moderate = q1 - 1.5 * iqr
    upper_moderate = q3 + 1.5 * iqr

    lower_extreme = q1 - 3.0 * iqr
    upper_extreme = q3 + 3.0 * iqr

    if iqr == 0:
        logging.warning(
            "Occupancy IQR is zero. Interpret outlier flags cautiously."
        )

    extreme_mask = (
        (occupancy < lower_extreme)
        | (occupancy > upper_extreme)
    )

    moderate_mask = (
        (
            (occupancy < lower_moderate)
            | (occupancy > upper_moderate)
        )
        & ~extreme_mask
    )

    moderate_count = int(
        moderate_mask.sum()
    )

    extreme_count = int(
        extreme_mask.sum()
    )

    non_outlier_count = (
        len(occupancy)
        - moderate_count
        - extreme_count
    )

    summary = pd.DataFrame([{
        "Valid_Observations": len(occupancy),
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "Lower_Moderate_Bound": lower_moderate,
        "Upper_Moderate_Bound": upper_moderate,
        "Lower_Extreme_Bound": lower_extreme,
        "Upper_Extreme_Bound": upper_extreme,
        "Non_Outlier_Observations": non_outlier_count,
        "Moderate_Outliers": moderate_count,
        "Extreme_Outliers": extreme_count,
        "Moderate_Outlier_Percentage": (
            moderate_count / len(occupancy) * 100
        ),
        "Extreme_Outlier_Percentage": (
            extreme_count / len(occupancy) * 100
        ),
    }])

    print("\n=== Occupancy Outlier Analysis ===")
    print(summary.T.round(2).to_string(header=False))

    save_table(
        summary.round(4),
        "occupancy_outlier_statistics.csv",
    )

    logging.info(
        "Detected %s moderate and %s extreme outliers.",
        f"{moderate_count:,}",
        f"{extreme_count:,}",
    )

    # Outliers are descriptive flags, not confirmed measurement errors.
    # No observations are removed.

    return upper_moderate, upper_extreme


# --------------------------------------------------
# 5. Passenger occupancy visualizations
# --------------------------------------------------
def plot_occupancy_distribution(
    occupancy,
    upper_moderate,
    upper_extreme,
):
    """Generate an occupancy boxplot and full-range histogram."""

    logging.info(
        "Generating passenger occupancy visualizations..."
    )

    # Figure 1: Occupancy boxplot.
    fig, ax = plt.subplots(figsize=(12, 5))

    sns.boxplot(
        x=occupancy,
        color="lightblue",
        fliersize=2,
        ax=ax,
    )

    ax.set_title(
        "Passenger Occupancy — IQR Outlier Detection"
    )

    ax.set_xlabel(
        "Number of passengers onboard"
    )

    ax.grid(
        axis="x",
        linestyle=":",
        alpha=0.4,
    )

    save_plot(
        fig,
        "occupancy_boxplot.png",
    )

    # Figure 2: Full occupancy distribution.
    fig, ax = plt.subplots(figsize=(11, 6))

    ax.hist(
        occupancy,
        bins=50,
        color="steelblue",
        edgecolor="white",
        alpha=0.85,
    )

    ax.axvline(
        upper_moderate,
        color="darkorange",
        linestyle="--",
        label=f"Moderate threshold: {upper_moderate:.1f}",
    )

    ax.axvline(
        upper_extreme,
        color="firebrick",
        linestyle="--",
        label=f"Extreme threshold: {upper_extreme:.1f}",
    )

    ax.set_title(
        "Distribution of Passenger Occupancy"
    )

    ax.set_xlabel(
        "Number of passengers onboard"
    )

    ax.set_ylabel(
        "Number of observations"
    )

    format_count_axis(ax)
    ax.legend()

    save_plot(
        fig,
        "occupancy_distribution.png",
    )


# --------------------------------------------------
# 6. Prepare normalized temporal profiles
# --------------------------------------------------
def prepare_temporal_data(movement_df):
    """Prepare dated movement observations for temporal comparisons."""

    temporal_df = movement_df.dropna(
        subset=[TIME_COL]
    ).copy()

    if temporal_df.empty:
        raise ValueError(
            "No valid timestamps available for temporal analysis."
        )

    # The dataset starts and ends partway through calendar days.
    # Exclude these dates only from normalized temporal profiles.
    if EXCLUDE_BOUNDARY_DAYS:

        first_date = temporal_df["Date"].min()
        last_date = temporal_df["Date"].max()

        temporal_df = temporal_df.loc[
            (temporal_df["Date"] > first_date)
            & (temporal_df["Date"] < last_date)
        ].copy()

        logging.info(
            "Excluded boundary dates %s and %s "
            "from normalized temporal profiles.",
            first_date.date(),
            last_date.date(),
        )

    if temporal_df.empty:
        raise ValueError(
            "No dates remain for normalized temporal analysis."
        )

    logging.info(
        "Observed calendar days used for normalized profiles: %s",
        temporal_df["Date"].nunique(),
    )

    return temporal_df


# --------------------------------------------------
# 7. Passenger movements by weekday
# --------------------------------------------------
def analyze_weekday_movements(temporal_df):
    """Calculate average daily passenger movements by weekday."""

    logging.info(
        "Analyzing passenger movements by weekday..."
    )

    # Aggregate movements at the daily level first.
    daily = (
        temporal_df.groupby("Date")[MOVEMENT_COL]
        .sum(min_count=1)
        .rename("Daily_Movements")
        .reset_index()
    )

    daily["Day_of_Week"] = pd.Categorical(
        daily["Date"].dt.day_name(),
        categories=WEEKDAY_ORDER,
        ordered=True,
    )

    weekday_summary = (
        daily.groupby(
            "Day_of_Week",
            observed=True,
        )["Daily_Movements"]
        .agg(
            Average_Daily_Movements="mean",
            Total_Movements=lambda s: s.sum(min_count=1),
            Observed_Days="size",
            Days_With_Valid_Movements="count",
        )
        .reindex(WEEKDAY_ORDER)
    )

    save_table(
        weekday_summary.round(2),
        "weekday_movement_statistics.csv",
        index=True,
    )

    # Figure 3: Average daily movements by weekday.
    fig, ax = plt.subplots(figsize=(10, 6))

    weekday_summary["Average_Daily_Movements"].plot(
        kind="bar",
        color="steelblue",
        ax=ax,
    )

    ax.set_title(
        "Average Daily Passenger Movements by Weekday"
    )

    ax.set_xlabel("Day of the week")
    ax.set_ylabel("Average daily passenger movements")

    ax.tick_params(
        axis="x",
        rotation=45,
    )

    format_count_axis(ax)

    save_plot(
        fig,
        "average_movements_by_weekday.png",
    )


# --------------------------------------------------
# 8. Passenger movements by hour
# --------------------------------------------------
def analyze_hourly_movements(temporal_df):
    """Calculate average hourly movements across observed day-hour groups."""

    logging.info(
        "Analyzing passenger movements by hour..."
    )

    # Calculate the total for each observed date-hour combination.
    daily_hourly = (
        temporal_df.groupby(
            ["Date", "Event_hour"]
        )[MOVEMENT_COL]
        .sum(min_count=1)
        .rename("Hourly_Movements")
        .reset_index()
    )

    hourly_summary = (
        daily_hourly.groupby(
            "Event_hour"
        )["Hourly_Movements"]
        .agg(
            Average_Hourly_Movements="mean",
            Total_Movements=lambda s: s.sum(min_count=1),
            Observed_Days="size",
            Days_With_Valid_Movements="count",
        )
        .reindex(range(24))
    )

    save_table(
        hourly_summary.round(2),
        "hourly_movement_statistics.csv",
        index=True,
    )

    # Figure 4: Average hourly movements.
    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        hourly_summary.index,
        hourly_summary["Average_Hourly_Movements"],
        color="steelblue",
        marker="o",
        linewidth=2,
    )

    ax.set_title(
        "Average Passenger Movements by Hour of Day"
    )

    ax.set_xlabel("Hour of the day")
    ax.set_ylabel("Average hourly passenger movements")

    ax.set_xticks(range(24))

    format_count_axis(ax)

    save_plot(
        fig,
        "average_movements_by_hour.png",
    )


# --------------------------------------------------
# 9. Boarding and alighting by door
# --------------------------------------------------
def analyze_door_movements(movement_df):
    """Compare recorded boarding and alighting activity by door."""

    logging.info(
        "Analyzing boarding and alighting activity by door..."
    )

    records = []

    for i, (boarding_col, alighting_col) in enumerate(
        zip(BOARDING_COLS, ALIGHTING_COLS),
        start=1,
    ):

        boarding = movement_df[boarding_col]
        alighting = movement_df[alighting_col]

        records.append({
            "Door": f"Door {i}",
            "Boardings": boarding.sum(min_count=1),
            "Alightings": alighting.sum(min_count=1),
            "Valid_Boarding_Observations": boarding.count(),
            "Valid_Alighting_Observations": alighting.count(),
        })

    door_summary = pd.DataFrame(records)

    print("\n=== Boarding and Alighting by Door ===")
    print(door_summary.to_string(index=False))

    save_table(
        door_summary,
        "door_movement_statistics.csv",
    )

    # Figure 5: Combined boarding and alighting comparison.
    fig, ax = plt.subplots(figsize=(10, 6))

    door_summary.set_index("Door")[
        ["Boardings", "Alightings"]
    ].plot(
        kind="bar",
        color=["steelblue", "lightcoral"],
        ax=ax,
    )

    ax.set_title(
        "Passenger Boarding and Alighting by Door"
    )

    ax.set_xlabel("Bus door")
    ax.set_ylabel("Recorded passenger movements")

    ax.tick_params(
        axis="x",
        rotation=0,
    )

    format_count_axis(ax)
    ax.legend()

    save_plot(
        fig,
        "boarding_alighting_by_door.png",
    )


# --------------------------------------------------
# 10. Daily passenger movement trends
# --------------------------------------------------
def analyze_daily_movements(movement_df):
    """Analyze daily passenger movement totals across the study period."""

    logging.info(
        "Analyzing daily passenger movement trends..."
    )

    daily_summary = (
        movement_df.dropna(subset=["Date"])
        .groupby("Date")[MOVEMENT_COL]
        .agg(
            Total_Movements=lambda s: s.sum(min_count=1),
            Valid_Observations="count",
            Total_Events="size",
        )
        .sort_index()
    )

    if daily_summary.empty:
        logging.warning(
            "No dated passenger movements available."
        )
        return

    # Identify boundary dates without removing them from daily totals.
    daily_summary["Boundary_Day"] = (
        (daily_summary.index == daily_summary.index.min())
        | (daily_summary.index == daily_summary.index.max())
    )

    save_table(
        daily_summary,
        "daily_movement_statistics.csv",
        index=True,
    )

    # Figure 6: Daily passenger movement trend.
    fig, ax = plt.subplots(figsize=(13, 6))

    ax.plot(
        daily_summary.index,
        daily_summary["Total_Movements"],
        color="steelblue",
        marker="o",
        linewidth=1.8,
        label="Daily movements",
    )

    boundary_days = daily_summary.loc[
        daily_summary["Boundary_Day"]
    ]

    ax.scatter(
        boundary_days.index,
        boundary_days["Total_Movements"],
        color="darkorange",
        s=65,
        zorder=3,
        label="Boundary dates",
    )

    ax.set_title(
        "Daily Passenger Movements Across the Study Period"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Total passenger movements")

    ax.tick_params(
        axis="x",
        rotation=45,
    )

    format_count_axis(ax)
    ax.legend()

    save_plot(
        fig,
        "daily_passenger_movements.png",
    )


# --------------------------------------------------
# 11. Passenger occupancy heatmap
# --------------------------------------------------
def analyze_occupancy_heatmap(occupancy_df):
    """Visualize mean observed occupancy by weekday and hour."""

    logging.info(
        "Generating passenger occupancy heatmap..."
    )

    valid = occupancy_df.dropna(
        subset=[
            OCCUPANCY_COL,
            "Day_of_Week",
            "Event_hour",
        ]
    )

    if valid.empty:
        logging.warning(
            "No valid observations for occupancy heatmap."
        )
        return

    occupancy_summary = (
        valid.groupby(
            ["Day_of_Week", "Event_hour"],
            observed=True,
        )[OCCUPANCY_COL]
        .agg(
            Average_Occupancy="mean",
            Observations="count",
        )
        .reset_index()
    )

    save_table(
        occupancy_summary.round(2),
        "occupancy_by_weekday_hour.csv",
    )

    heatmap_data = (
        occupancy_summary.pivot(
            index="Day_of_Week",
            columns="Event_hour",
            values="Average_Occupancy",
        )
        .reindex(
            index=WEEKDAY_ORDER,
            columns=range(24),
        )
    )

    # Figure 7: Occupancy heatmap.
    fig, ax = plt.subplots(figsize=(15, 6))

    sns.heatmap(
        heatmap_data,
        cmap="YlGnBu",
        annot=True,
        fmt=".0f",
        linewidths=0.3,
        annot_kws={"size": 9},
        cbar_kws={
            "label": "Average passengers onboard"
        },
        ax=ax,
    )

    ax.set_title(
        "Average Passenger Occupancy by Weekday and Hour"
    )

    ax.set_xlabel("Hour of the day")
    ax.set_ylabel("Day of the week")

    ax.tick_params(
        axis="y",
        rotation=0,
    )

    save_plot(
        fig,
        "occupancy_heatmap.png",
    )


# --------------------------------------------------
# Main execution
# --------------------------------------------------
def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load and validate passenger measurements.
    df = load_and_prepare_data()

    # Separate occupancy snapshots from passenger movements.
    occupancy_df, movement_df = prepare_analysis_subsets(df)

    # Occupancy statistics and outlier detection.
    occupancy = analyze_occupancy(occupancy_df)

    upper_moderate, upper_extreme = (
        analyze_occupancy_outliers(occupancy)
    )

    plot_occupancy_distribution(
        occupancy,
        upper_moderate,
        upper_extreme,
    )

    # Normalized temporal passenger movement profiles.
    temporal_df = prepare_temporal_data(movement_df)

    analyze_weekday_movements(temporal_df)

    analyze_hourly_movements(temporal_df)

    # Door activity and daily passenger movement totals.
    analyze_door_movements(movement_df)

    analyze_daily_movements(movement_df)

    # Occupancy patterns across weekdays and hours.
    analyze_occupancy_heatmap(occupancy_df)

    logging.info(
        "Passenger analysis completed successfully."
    )

    logging.info(
        "Results saved to: %s",
        OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()
