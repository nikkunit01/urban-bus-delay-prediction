
"""
AMT Genoa — Bus Operation Event Type Analysis

Exploratory Data Analysis (EDA) of AVL events, including:
- Event type frequencies and proportions
- Average delay and passenger movements by event type
- Event distribution by weekday and hour
- Daily distribution of the five most frequent event types

Input:
    monthly_processed_bus_data.csv

Outputs:
    results/eda/event_type_counts.png
    results/eda/events_by_weekday.png
    results/eda/events_by_hour.png
    results/eda/top5_events_by_date.png
    results/eda/event_type_summary.csv
    results/eda/event_metrics.csv

This script does not modify the source dataset or train models.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import StrMethodFormatter

from Bus_data_cleaning_and_mapping import set_day_of_week_order


# --------------------------------------------------
# Configuration
# --------------------------------------------------
DATA_PATH = Path("monthly_processed_bus_data.csv")
OUTPUT_DIR = Path("results/eda")

EVENT_COL = "event type (EN)"
DATE_COL = "event date and time"
DAY_COL = "Day_of_Week"
HOUR_COL = "Event_hour"
DELAY_COL = "Delay(sec)"
PASSENGERS_COL = "Total_Passengers"

WEEKDAYS = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def save_plot(filename):
    """Save the current figure and close it."""
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info("Saved plot: %s", filename)


def main():
    # --------------------------------------------------
    # 1. Load dataset
    # --------------------------------------------------
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logging.info("Loading dataset...")
    df = pd.read_csv(DATA_PATH, low_memory=False)
    logging.info("Loaded %s AVL events.", f"{len(df):,}")

    required = [EVENT_COL, DATE_COL, DELAY_COL, PASSENGERS_COL]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df[DELAY_COL] = pd.to_numeric(df[DELAY_COL], errors="coerce")
    df[PASSENGERS_COL] = pd.to_numeric(
        df[PASSENGERS_COL], errors="coerce"
    )

    # Derive calendar features from timestamps to ensure consistency.
    df[DAY_COL] = df[DATE_COL].dt.day_name()
    df[HOUR_COL] = df[DATE_COL].dt.hour
    df = set_day_of_week_order(df)

    # --------------------------------------------------
    # 2. General event summary
    # --------------------------------------------------
    logging.info("Generating event type summary...")

    event_counts = df[EVENT_COL].value_counts(dropna=False)

    event_summary = pd.DataFrame({
        "Count": event_counts,
        "Proportion (%)": (
            event_counts / len(df) * 100
        ).round(2)
    })

    event_summary.index.name = "Event Type"
    event_summary.to_csv(OUTPUT_DIR / "event_type_summary.csv")

    fig, ax = plt.subplots(figsize=(12, 8))

    event_counts.sort_values().plot(
        kind="barh",
        color="skyblue",
        ax=ax
    )

    ax.set_title("AVL Event Type Distribution", fontsize=15)
    ax.set_xlabel("Number of Events")
    ax.set_ylabel("Event Type")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    save_plot("event_type_counts.png")

    # --------------------------------------------------
    # 3. Event metrics: delays and passenger movements
    # --------------------------------------------------
    logging.info("Calculating event-level metrics...")

    event_metrics = (
        df.groupby(EVENT_COL, dropna=False)
        .agg(
            Average_Delay_sec=(DELAY_COL, "mean"),
            Total_Passenger_Movements=(PASSENGERS_COL, "sum"),
            Events_With_Valid_Delay=(DELAY_COL, "count")
        )
        .round(2)
    )

    event_metrics.index.name = "Event Type"
    event_metrics.to_csv(OUTPUT_DIR / "event_metrics.csv")

    print("\n--- Event Type Summary ---")
    print(event_summary.to_string())

    print("\n--- Event Metrics ---")
    print(event_metrics.to_string())

    # --------------------------------------------------
    # 4. Event distribution by weekday
    # --------------------------------------------------
    logging.info("Analyzing weekday distribution...")

    weekday_counts = (
        df[DAY_COL]
        .value_counts(sort=False)
        .reindex(WEEKDAYS, fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    weekday_counts.plot(
        kind="bar",
        color="skyblue",
        ax=ax
    )

    ax.set_title("AVL Events by Day of the Week", fontsize=15)
    ax.set_xlabel("Day of the Week")
    ax.set_ylabel("Number of Events")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    save_plot("events_by_weekday.png")

    # --------------------------------------------------
    # 5. Event distribution by hour
    # --------------------------------------------------
    logging.info("Analyzing hourly distribution...")

    hourly_counts = (
        df[HOUR_COL]
        .value_counts()
        .reindex(range(24), fill_value=0)
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    hourly_counts.plot(
        kind="bar",
        color="skyblue",
        ax=ax
    )

    ax.set_title("AVL Events by Hour of the Day", fontsize=15)
    ax.set_xlabel("Hour of the Day")
    ax.set_ylabel("Number of Events")
    ax.set_xticks(range(24))
    ax.set_xticklabels(range(24), rotation=0)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    save_plot("events_by_hour.png")

    # --------------------------------------------------
    # 6. Top five event types by date
    # --------------------------------------------------
    logging.info("Analyzing daily event distributions...")

    df["Date"] = df[DATE_COL].dt.date

    # Select the five most frequent event types overall,
    # rather than choosing a different top five for each day.
    top5_events = (
        df[EVENT_COL]
        .value_counts()
        .head(5)
        .index
        .tolist()
    )

    daily_counts = (
        df.loc[df[EVENT_COL].isin(top5_events)]
        .groupby(["Date", EVENT_COL])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=top5_events, fill_value=0)
        .sort_index()
    )

    daily_counts.to_csv(
        OUTPUT_DIR / "top5_events_by_date.csv"
    )

    fig, ax = plt.subplots(figsize=(15, 8))

    daily_counts.plot(
        kind="bar",
        stacked=True,
        colormap="tab20",
        ax=ax
    )

    ax.set_title(
        "Daily Distribution of the Five Most Frequent AVL Event Types",
        fontsize=15
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Number of Events")
    ax.tick_params(axis="x", rotation=60)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(title="Event Type", bbox_to_anchor=(1.02, 1), loc="upper left")

    save_plot("top5_events_by_date.png")

    logging.info("Event type analysis completed successfully.")


if __name__ == "__main__":
    main()
