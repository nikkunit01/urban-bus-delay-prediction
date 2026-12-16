"""
Route Selection and Analysis
============================

AMT Genoa Bus Delay Prediction Project

This script evaluates route characteristics across the processed AVL
dataset, reproduces the original route-ranking approaches, and provides
detailed descriptive statistics for the three selected study routes.

Methodology
-----------
- Retain all events with valid or missing delay measurements.
- Convert negative delays (early arrivals) to zero.
- Preserve missing delays rather than replacing them with zero.
- Report all-event delay coverage and model-eligible stop observations
  separately.
- Define passenger movements as boardings plus alightings.
- Apply the original route-selection thresholds.
- Retain the three established study routes independently of changes
  in their updated rankings.

The analysis is descriptive and uses the complete observation period.
It does not perform model training or modify the processed dataset.

Input
-----
monthly_processed_bus_data.csv

Outputs
-------
results/eda/routes/
    Route statistics, eligibility tables, rankings,
    selected-route summaries, and comparison figures.
"""

# ======================================================================
# 1. IMPORTS
# ======================================================================

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ======================================================================
# 2. CONFIGURATION
# ======================================================================

CSV_PATH = Path("monthly_processed_bus_data.csv")
OUTPUT_DIR = Path("results/eda/routes")

SHOW_PLOTS = False
FIGURE_DPI = 300
TOP_N_ROUTES = 20

ROUTE_COL = "Route_Name"
EVENT_COL = "event type (EN)"
TIME_COL = "event date and time"
DELAY_COL = "Delay(sec)"
BUS_COL = "Bus id number"
STOP_COL = "AMT Bus stop code"

ROUTES = {
    "Route 1": "DANTE --> ROTONDA",
    "Route 2": "S.EUSEBIO --> THAON DI REVEL",
    "Route 3": "S.F. DA PAOLA --> VANNUCCI",
}

STOP_EVENTS = {
    "Stop (scheduled)",
    "Stop (unscheduled)",
}

# Original route-selection thresholds
MIN_RECORDS = 30_000
MIN_WITH_DELAY = 3_000

MAX_MEAN_SEC = 600.0
MAX_P90_SEC = 900.0

# Visualization settings
ROUTE_COLORS = [
    "#4C72B0",
    "#DD8452",
    "#55A868",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ======================================================================
# 3. OUTPUT HELPERS
# ======================================================================

def save_table(table, filename):
    """Export a numerical summary to CSV."""

    output_path = OUTPUT_DIR / filename

    table.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    logging.info("Saved table: %s", output_path)


def save_figure(fig, filename):
    """Save a figure and optionally display it."""

    output_path = OUTPUT_DIR / filename

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    logging.info("Saved figure: %s", output_path)

    if SHOW_PLOTS:
        plt.show()

    plt.close(fig)


def print_table(title, table):
    """Display a formatted table in the terminal."""

    print(f"\n{'=' * 100}")
    print(title)
    print("=" * 100)

    with pd.option_context(
        "display.max_columns", None,
        "display.max_rows", 50,
        "display.width", 250,
        "display.max_colwidth", None,
        "display.float_format", "{:,.2f}".format,
    ):
        print(table.to_string(index=False))


# ======================================================================
# 4. LOAD AND PREPARE DATA
# ======================================================================

def load_route_data():
    """Load the required AVL columns and prepare analysis variables."""

    logging.info("Loading dataset for route analysis...")

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {CSV_PATH}"
        )

    required_columns = [
        ROUTE_COL,
        EVENT_COL,
        TIME_COL,
        DELAY_COL,
        BUS_COL,
        STOP_COL,
        "Total_Boardings",
        "Total_Alightings",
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
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = pd.read_csv(
        CSV_PATH,
        usecols=required_columns,
        dtype={
            BUS_COL: "string",
            STOP_COL: "string",
            ROUTE_COL: "string",
        },
        low_memory=False,
    )

    logging.info(
        "Dataset loaded: %s events.",
        f"{len(df):,}",
    )

    # --------------------------------------------------------------
    # Timestamp preparation
    # --------------------------------------------------------------

    df[TIME_COL] = pd.to_datetime(
        df[TIME_COL],
        errors="coerce",
    )

    df["Date"] = df[TIME_COL].dt.normalize()

    invalid_timestamps = df[TIME_COL].isna().sum()

    logging.info(
        "Invalid or missing timestamps: %s",
        f"{invalid_timestamps:,}",
    )

    # --------------------------------------------------------------
    # Route labels
    # --------------------------------------------------------------

    df[ROUTE_COL] = df[ROUTE_COL].str.strip()

    df[ROUTE_COL] = df[ROUTE_COL].replace(
        "",
        pd.NA,
    )

    # --------------------------------------------------------------
    # Delay preparation
    # --------------------------------------------------------------

    df[DELAY_COL] = pd.to_numeric(
        df[DELAY_COL],
        errors="coerce",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )

    negative_delays = df[DELAY_COL].lt(0).sum()

    logging.info(
        "Negative delays converted to zero: %s",
        f"{negative_delays:,}",
    )

    # Early arrivals become zero delay.
    # Missing delay measurements remain missing.
    df[DELAY_COL] = df[DELAY_COL].clip(lower=0)

    df["Has_Delay"] = df[DELAY_COL].notna()

    # --------------------------------------------------------------
    # Passenger movements
    # --------------------------------------------------------------

    for col in ["Total_Boardings", "Total_Alightings"]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        ).replace(
            [np.inf, -np.inf],
            np.nan,
        )

        negative_values = df[col].lt(0).sum()

        if negative_values > 0:
            logging.warning(
                "%s contains %s negative values. "
                "These are treated as missing.",
                col,
                f"{negative_values:,}",
            )

        df[col] = df[col].where(df[col] >= 0)

    df["Has_Passenger_Data"] = (
        df["Total_Boardings"].notna()
        | df["Total_Alightings"].notna()
    )

    df["Total_Passenger_Movements"] = (
        df["Total_Boardings"].fillna(0)
        + df["Total_Alightings"].fillna(0)
    )

    # --------------------------------------------------------------
    # Model-eligible observations
    # --------------------------------------------------------------

    df["Is_Eligible_Stop"] = df[EVENT_COL].isin(
        STOP_EVENTS
    )

    df["Is_Labeled_Stop"] = (
        df["Is_Eligible_Stop"]
        & df["Has_Delay"]
        & df[TIME_COL].notna()
    )

    # Separate delay measurements for model-eligible stops.
    df["Stop_Delay"] = df[DELAY_COL].where(
        df["Is_Labeled_Stop"]
    )

    logging.info(
        "Events with valid delay: %s",
        f"{df['Has_Delay'].sum():,}",
    )

    logging.info(
        "Model-eligible stop events: %s",
        f"{df['Is_Eligible_Stop'].sum():,}",
    )

    logging.info(
        "Labeled stop events: %s",
        f"{df['Is_Labeled_Stop'].sum():,}",
    )

    return df


# ======================================================================
# 5. GENERAL STATISTICS FOR ALL ROUTES
# ======================================================================

def calculate_route_statistics(df):
    """Aggregate operational, delay, and passenger statistics by route."""

    logging.info("Calculating statistics for all routes...")

    route_stats = df.groupby(
        ROUTE_COL,
        dropna=False,
    ).agg(

        # Operational coverage
        Total_Records=(ROUTE_COL, "size"),
        Unique_Buses=(BUS_COL, "nunique"),
        Unique_Stops=(STOP_COL, "nunique"),
        Active_Days=("Date", "nunique"),

        # All-event delay coverage
        With_Delay=("Has_Delay", "sum"),
        Avg_Delay=(DELAY_COL, "mean"),
        Median_Delay=(DELAY_COL, "median"),
        Std_Delay=(DELAY_COL, "std"),
        Max_Delay=(DELAY_COL, "max"),

        P90_Delay=(
            DELAY_COL,
            lambda x: x.quantile(0.90),
        ),

        P95_Delay=(
            DELAY_COL,
            lambda x: x.quantile(0.95),
        ),

        P99_Delay=(
            DELAY_COL,
            lambda x: x.quantile(0.99),
        ),

        # Model-eligible stop coverage
        Eligible_Stops=("Is_Eligible_Stop", "sum"),
        Labeled_Stops=("Is_Labeled_Stop", "sum"),

        # Delay statistics for model-eligible stops
        Avg_Stop_Delay=("Stop_Delay", "mean"),
        Median_Stop_Delay=("Stop_Delay", "median"),

        P90_Stop_Delay=(
            "Stop_Delay",
            lambda x: x.quantile(0.90),
        ),

        P95_Stop_Delay=(
            "Stop_Delay",
            lambda x: x.quantile(0.95),
        ),

        P99_Stop_Delay=(
            "Stop_Delay",
            lambda x: x.quantile(0.99),
        ),

        # Passenger activity
        Total_Boardings=("Total_Boardings", "sum"),
        Total_Alightings=("Total_Alightings", "sum"),

        Total_Passenger_Movements=(
            "Total_Passenger_Movements",
            "sum",
        ),

        Events_With_Passenger_Data=(
            "Has_Passenger_Data",
            "sum",
        ),

    ).reset_index()

    # --------------------------------------------------------------
    # Coverage percentages
    # --------------------------------------------------------------

    route_stats["Delay_Coverage_Pct"] = (
        route_stats["With_Delay"]
        / route_stats["Total_Records"]
        * 100
    )

    route_stats["Missing_Delay_Records"] = (
        route_stats["Total_Records"]
        - route_stats["With_Delay"]
    )

    route_stats["Unlabeled_Stop_Events"] = (
        route_stats["Eligible_Stops"]
        - route_stats["Labeled_Stops"]
    )

    route_stats["Stop_Label_Coverage_Pct"] = (
        route_stats["Labeled_Stops"]
        / route_stats["Eligible_Stops"].replace(0, np.nan)
        * 100
    )

    route_stats["Passenger_Data_Coverage_Pct"] = (
        route_stats["Events_With_Passenger_Data"]
        / route_stats["Total_Records"]
        * 100
    )

    route_stats = route_stats.sort_values(
        by=["Total_Records", ROUTE_COL],
        ascending=[False, True],
    ).reset_index(drop=True)

    logging.info(
        "Route groups identified: %s",
        f"{len(route_stats):,}",
    )

    return route_stats


# ======================================================================
# 6. ROUTE ELIGIBILITY AND RANKING
# ======================================================================

def rank_routes(route_stats):
    """
    Apply the original route-selection thresholds.

    Both ranking approaches prioritize total event count.
    Secondary criteria act as tie-breakers rather than independent
    weighted ranking systems.
    """

    logging.info("Applying route-selection criteria...")

    route_stats = route_stats.copy()

    # --------------------------------------------------------------
    # Criterion 1: Known route
    # --------------------------------------------------------------

    route_stats["Known_Route"] = (
        route_stats[ROUTE_COL].notna()
        & ~route_stats[ROUTE_COL]
        .str.lower()
        .isin(["unknown route", "unknown"])
    )

    # --------------------------------------------------------------
    # Criterion 2: Minimum data volume
    # --------------------------------------------------------------

    route_stats["Pass_Min_Records"] = (
        route_stats["Total_Records"] >= MIN_RECORDS
    )

    route_stats["Pass_Min_With_Delay"] = (
        route_stats["With_Delay"] >= MIN_WITH_DELAY
    )

    # --------------------------------------------------------------
    # Criterion 3: Delay thresholds
    # --------------------------------------------------------------

    route_stats["Pass_Max_Mean_Delay"] = (
        route_stats["Avg_Delay"] <= MAX_MEAN_SEC
    )

    route_stats["Pass_Max_P90_Delay"] = (
        route_stats["P90_Delay"] <= MAX_P90_SEC
    )

    criteria_columns = [
        "Known_Route",
        "Pass_Min_Records",
        "Pass_Min_With_Delay",
        "Pass_Max_Mean_Delay",
        "Pass_Max_P90_Delay",
    ]

    route_stats["Pass_All_Criteria"] = (
        route_stats[criteria_columns]
        .fillna(False)
        .all(axis=1)
    )

    eligible_routes = route_stats.loc[
        route_stats["Pass_All_Criteria"]
    ].copy()

    logging.info(
        "Routes passing all selection criteria: %s",
        f"{len(eligible_routes):,}",
    )

    # --------------------------------------------------------------
    # Path A: Records -> Average delay -> Passenger movements
    # --------------------------------------------------------------

    path_a = eligible_routes.sort_values(
        by=[
            "Total_Records",
            "Avg_Delay",
            "Total_Passenger_Movements",
            ROUTE_COL,
        ],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    path_a.insert(
        0,
        "Rank",
        np.arange(1, len(path_a) + 1),
    )

    # --------------------------------------------------------------
    # Path B: Records -> Passenger movements -> Average delay
    # --------------------------------------------------------------

    path_b = eligible_routes.sort_values(
        by=[
            "Total_Records",
            "Total_Passenger_Movements",
            "Avg_Delay",
            ROUTE_COL,
        ],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    path_b.insert(
        0,
        "Rank",
        np.arange(1, len(path_b) + 1),
    )

    # Check whether both rankings produce the same ordering.
    same_ranking = path_a[ROUTE_COL].equals(
        path_b[ROUTE_COL]
    )

    logging.info(
        "Path A and Path B have identical route ordering: %s",
        same_ranking,
    )

    # --------------------------------------------------------------
    # Selection criteria summary
    # --------------------------------------------------------------

    criteria_summary = pd.DataFrame({
        "Criterion": [
            "Known route",
            "Minimum total records",
            "Minimum records with delay",
            "Maximum mean delay",
            "Maximum P90 delay",
            "All criteria",
        ],

        "Threshold": [
            "Known route name",
            f">= {MIN_RECORDS}",
            f">= {MIN_WITH_DELAY}",
            f"<= {MAX_MEAN_SEC} sec",
            f"<= {MAX_P90_SEC} sec",
            "All conditions satisfied",
        ],

        "Routes_Passing": [
            route_stats["Known_Route"].sum(),
            route_stats["Pass_Min_Records"].sum(),
            route_stats["Pass_Min_With_Delay"].sum(),
            route_stats["Pass_Max_Mean_Delay"].sum(),
            route_stats["Pass_Max_P90_Delay"].sum(),
            route_stats["Pass_All_Criteria"].sum(),
        ],
    })

    return (
        route_stats,
        eligible_routes,
        path_a,
        path_b,
        criteria_summary,
    )


# ======================================================================
# 7. FINAL STUDY ROUTES
# ======================================================================

def analyze_selected_routes(route_stats, path_a, path_b):
    """
    Extract detailed statistics for the established study routes.

    The selected routes are retained regardless of their updated
    ranking positions or eligibility status.
    """

    logging.info("Analyzing the three selected study routes...")

    selected = pd.DataFrame({
        "Route_Label": list(ROUTES.keys()),
        ROUTE_COL: list(ROUTES.values()),
    })

    selected = selected.merge(
        route_stats,
        on=ROUTE_COL,
        how="left",
        validate="one_to_one",
    )

    # Check that all three routes exist in the processed dataset.
    missing_routes = selected.loc[
        selected["Total_Records"].isna(),
        ROUTE_COL,
    ].tolist()

    if missing_routes:
        raise ValueError(
            f"Selected routes not found: {missing_routes}"
        )

    # Add ranking positions.
    selected = selected.merge(
        path_a[[ROUTE_COL, "Rank"]].rename(
            columns={"Rank": "Rank_Path_A"}
        ),
        on=ROUTE_COL,
        how="left",
    )

    selected = selected.merge(
        path_b[[ROUTE_COL, "Rank"]].rename(
            columns={"Rank": "Rank_Path_B"}
        ),
        on=ROUTE_COL,
        how="left",
    )

    selected["Rank_Path_A"] = (
        selected["Rank_Path_A"].astype("Int64")
    )

    selected["Rank_Path_B"] = (
        selected["Rank_Path_B"].astype("Int64")
    )

    # Report any selected route that no longer passes the criteria.
    failed_routes = selected.loc[
        ~selected["Pass_All_Criteria"],
        ROUTE_COL,
    ].tolist()

    if failed_routes:
        logging.warning(
            "Established study routes not passing the updated "
            "selection criteria: %s. "
            "These routes are retained for consistency.",
            failed_routes,
        )

    return selected


# ======================================================================
# 8. VISUALIZATIONS
# ======================================================================

def plot_route_analysis(route_stats, selected):
    """Generate route-ranking and selected-route comparison figures."""

    logging.info("Generating route comparison figures...")

    route_labels = selected["Route_Label"].tolist()
    x = np.arange(len(route_labels))

    # --------------------------------------------------------------
    # Figure 1: Top routes by total events
    # --------------------------------------------------------------

    top_routes = (
        route_stats.loc[route_stats["Known_Route"]]
        .nlargest(TOP_N_ROUTES, "Total_Records")
        .sort_values("Total_Records")
        .copy()
    )

    selected_names = set(ROUTES.values())

    colors = [
        "#4C72B0" if name in selected_names else "#B8C2CC"
        for name in top_routes[ROUTE_COL]
    ]

    fig, ax = plt.subplots(figsize=(13, 10))

    bars = ax.barh(
        top_routes[ROUTE_COL].str.replace(
            "-->",
            "→",
            regex=False,
        ),
        top_routes["Total_Records"],
        color=colors,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:,}"
            for value in top_routes["Total_Records"]
        ],
        padding=4,
        fontsize=8,
    )

    ax.set_title(
        f"Top {len(top_routes)} Routes by Recorded Events"
    )

    ax.set_xlabel("Total recorded events")
    ax.set_ylabel("Route direction")

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)
    ax.margins(x=0.18)

    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(
                color="#4C72B0",
                label="Selected study route",
            ),
            Patch(
                color="#B8C2CC",
                label="Other route",
            ),
        ],
        loc="lower right",
    )

    save_figure(
        fig,
        "01_top_routes_by_events.png",
    )

    # --------------------------------------------------------------
    # Figure 2: Selected-route stop delay statistics
    # --------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    width = 0.18

    delay_metrics = [
        ("Avg_Stop_Delay", "Mean"),
        ("Median_Stop_Delay", "Median"),
        ("P90_Stop_Delay", "P90"),
        ("P95_Stop_Delay", "P95"),
        ("P99_Stop_Delay", "P99"),
    ]

    metric_colors = [
        "#4C72B0",
        "#55A868",
        "#DD8452",
        "#C44E52",
        "#8172B3",
    ]

    for i, (column, label) in enumerate(delay_metrics):

        offset = (i - 2) * width

        ax.bar(
            x + offset,
            selected[column],
            width=width,
            label=label,
            color=metric_colors[i],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(route_labels)

    ax.set_title(
        "Delay Statistics for Selected Routes\n"
        "Model-Eligible Labeled Stops"
    )

    ax.set_ylabel("Delay (seconds)")
    ax.legend(title="Statistic")

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)

    save_figure(
        fig,
        "02_selected_routes_delay.png",
    )

    # --------------------------------------------------------------
    # Figure 3: Passenger movements by selected route
    # --------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    width = 0.32

    boardings = ax.bar(
        x - width / 2,
        selected["Total_Boardings"],
        width=width,
        color="#4C72B0",
        label="Boardings",
    )

    alightings = ax.bar(
        x + width / 2,
        selected["Total_Alightings"],
        width=width,
        color="#DD8452",
        label="Alightings",
    )

    for bars in [boardings, alightings]:

        ax.bar_label(
            bars,
            labels=[
                f"{bar.get_height():,.0f}"
                for bar in bars
            ],
            padding=4,
            fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(route_labels)

    ax.set_title(
        "Passenger Movements by Selected Route"
    )

    ax.set_ylabel("Passenger movements")
    ax.legend()

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)
    ax.margins(y=0.15)

    ax.ticklabel_format(
        axis="y",
        style="plain",
    )

    save_figure(
        fig,
        "03_selected_routes_passenger_movements.png",
    )

    # --------------------------------------------------------------
    # Figure 4: Delay label coverage
    # --------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    width = 0.32

    all_events = ax.bar(
        x - width / 2,
        selected["Delay_Coverage_Pct"],
        width=width,
        color="#4C72B0",
        label="All-event delay coverage",
    )

    stop_events = ax.bar(
        x + width / 2,
        selected["Stop_Label_Coverage_Pct"],
        width=width,
        color="#55A868",
        label="Eligible-stop label coverage",
    )

    for bars in [all_events, stop_events]:

        ax.bar_label(
            bars,
            labels=[
                f"{bar.get_height():.1f}%"
                for bar in bars
            ],
            padding=4,
            fontsize=10,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(route_labels)

    ax.set_title(
        "Delay Measurement Coverage by Selected Route"
    )

    ax.set_ylabel("Coverage (%)")
    ax.set_ylim(0, 100)
    ax.legend()

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)

    save_figure(
        fig,
        "04_selected_routes_label_coverage.png",
    )

    # --------------------------------------------------------------
    # Figure 5: Available labeled stop observations
    # --------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        route_labels,
        selected["Labeled_Stops"],
        color=ROUTE_COLORS,
        width=0.55,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:,}"
            for value in selected["Labeled_Stops"]
        ],
        padding=5,
        fontsize=11,
    )

    ax.set_title(
        "Available Labeled Stop Observations for Modelling"
    )

    ax.set_ylabel("Labeled stop events")

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)
    ax.margins(y=0.15)

    save_figure(
        fig,
        "05_selected_routes_labeled_stops.png",
    )


# ======================================================================
# 9. MAIN EXECUTION
# ======================================================================

def main():

    print("\n" + "=" * 100)
    print("AMT GENOA - ROUTE SELECTION AND ANALYSIS")
    print("=" * 100)

    # --------------------------------------------------------------
    # Load dataset and calculate statistics
    # --------------------------------------------------------------

    df = load_route_data()

    route_stats = calculate_route_statistics(df)

    # --------------------------------------------------------------
    # Apply route-selection criteria
    # --------------------------------------------------------------

    (
        route_stats,
        eligible_routes,
        path_a,
        path_b,
        criteria_summary,
    ) = rank_routes(route_stats)

    # --------------------------------------------------------------
    # Analyze established study routes
    # --------------------------------------------------------------

    selected = analyze_selected_routes(
        route_stats,
        path_a,
        path_b,
    )

    # --------------------------------------------------------------
    # Dataset overview
    # --------------------------------------------------------------

    overview = pd.DataFrame({
        "Metric": [
            "Total dataset events",
            "Known route directions",
            "Events with valid delay",
            "Eligible stop events",
            "Labeled stop events",
            "Routes passing selection criteria",
            "Selected study routes",
            "Selected route events",
            "Selected route labeled stops",
        ],

        "Value": [
            len(df),
            route_stats["Known_Route"].sum(),
            df["Has_Delay"].sum(),
            df["Is_Eligible_Stop"].sum(),
            df["Is_Labeled_Stop"].sum(),
            len(eligible_routes),
            len(selected),
            selected["Total_Records"].sum(),
            selected["Labeled_Stops"].sum(),
        ],
    })

    print_table(
        "DATASET OVERVIEW",
        overview,
    )

    print_table(
        "ROUTE SELECTION CRITERIA",
        criteria_summary,
    )

    # --------------------------------------------------------------
    # Display route rankings
    # --------------------------------------------------------------

    ranking_columns = [
        "Rank",
        ROUTE_COL,
        "Total_Records",
        "With_Delay",
        "Labeled_Stops",
        "Avg_Delay",
        "Median_Delay",
        "P90_Delay",
        "Total_Passenger_Movements",
    ]

    print_table(
        "ROUTE RANKING - PATH A "
        "(Records -> Average Delay -> Passenger Movements)",
        path_a[ranking_columns].head(TOP_N_ROUTES),
    )

    print_table(
        "ROUTE RANKING - PATH B "
        "(Records -> Passenger Movements -> Average Delay)",
        path_b[ranking_columns].head(TOP_N_ROUTES),
    )

    # --------------------------------------------------------------
    # Final route-selection table
    # --------------------------------------------------------------

    selection_columns = [
        "Route_Label",
        ROUTE_COL,
        "Rank_Path_A",
        "Rank_Path_B",
        "Pass_All_Criteria",
        "Total_Records",
        "With_Delay",
        "Eligible_Stops",
        "Labeled_Stops",
        "Avg_Delay",
        "Median_Delay",
        "P90_Delay",
        "Total_Passenger_Movements",
    ]

    final_selection = selected[
        selection_columns
    ].copy()

    print_table(
        "FINAL STUDY ROUTE SELECTION",
        final_selection,
    )

    # --------------------------------------------------------------
    # Detailed general statistics
    # --------------------------------------------------------------

    general_columns = [
        "Route_Label",
        ROUTE_COL,
        "Total_Records",
        "Unique_Buses",
        "Unique_Stops",
        "Active_Days",
        "With_Delay",
        "Missing_Delay_Records",
        "Delay_Coverage_Pct",
        "Avg_Delay",
        "Median_Delay",
        "Std_Delay",
        "Max_Delay",
        "P90_Delay",
        "P95_Delay",
        "P99_Delay",
        "Eligible_Stops",
        "Labeled_Stops",
        "Unlabeled_Stop_Events",
        "Stop_Label_Coverage_Pct",
        "Avg_Stop_Delay",
        "Median_Stop_Delay",
        "P90_Stop_Delay",
        "P95_Stop_Delay",
        "P99_Stop_Delay",
        "Total_Boardings",
        "Total_Alightings",
        "Total_Passenger_Movements",
        "Events_With_Passenger_Data",
        "Passenger_Data_Coverage_Pct",
    ]

    general_statistics = selected[
        general_columns
    ].copy()

    # Split terminal output into readable sections.
    print_table(
        "SELECTED ROUTES - OPERATIONAL CHARACTERISTICS",
        selected[[
            "Route_Label",
            ROUTE_COL,
            "Total_Records",
            "Unique_Buses",
            "Unique_Stops",
            "Active_Days",
        ]],
    )

    print_table(
        "SELECTED ROUTES - ALL-EVENT DELAY STATISTICS",
        selected[[
            "Route_Label",
            "With_Delay",
            "Delay_Coverage_Pct",
            "Avg_Delay",
            "Median_Delay",
            "Max_Delay",
            "P90_Delay",
            "P95_Delay",
            "P99_Delay",
        ]],
    )

    print_table(
        "SELECTED ROUTES - MODEL-ELIGIBLE STOP STATISTICS",
        selected[[
            "Route_Label",
            "Eligible_Stops",
            "Labeled_Stops",
            "Stop_Label_Coverage_Pct",
            "Avg_Stop_Delay",
            "Median_Stop_Delay",
            "P90_Stop_Delay",
            "P95_Stop_Delay",
            "P99_Stop_Delay",
        ]],
    )

    print_table(
        "SELECTED ROUTES - PASSENGER MOVEMENTS",
        selected[[
            "Route_Label",
            "Total_Boardings",
            "Total_Alightings",
            "Total_Passenger_Movements",
            "Passenger_Data_Coverage_Pct",
        ]],
    )

    # --------------------------------------------------------------
    # Export numerical results
    # --------------------------------------------------------------

    save_table(
        overview,
        "dataset_overview.csv",
    )

    save_table(
        route_stats,
        "all_route_statistics.csv",
    )

    save_table(
        criteria_summary,
        "selection_criteria_summary.csv",
    )

    save_table(
        eligible_routes,
        "eligible_routes.csv",
    )

    save_table(
        path_a,
        "route_ranking_pathA.csv",
    )

    save_table(
        path_b,
        "route_ranking_pathB.csv",
    )

    save_table(
        final_selection,
        "route_selection_final.csv",
    )

    save_table(
        general_statistics,
        "route_general_statistics.csv",
    )

    # --------------------------------------------------------------
    # Generate and save figures
    # --------------------------------------------------------------

    plot_route_analysis(
        route_stats,
        selected,
    )

    # --------------------------------------------------------------
    # Completion
    # --------------------------------------------------------------

    print("\n" + "=" * 100)
    print("ROUTE SELECTION AND ANALYSIS COMPLETED")
    print("=" * 100)

    logging.info(
        "All results saved to: %s",
        OUTPUT_DIR.resolve(),
    )

    logging.info(
        "The original processed dataset was not modified."
    )


if __name__ == "__main__":
    main()