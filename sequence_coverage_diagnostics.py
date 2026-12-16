"""
Sequence Coverage Diagnostics
-----------------------------
Investigates the exclusion of valid stop-delay targets
when constructing fixed-length sequential model inputs.

Runs automatically for all three selected routes.

Does not modify the source dataset or train any models.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from Bus_data_cleaning_and_mapping import feature_engineering


# ============================================================
# CONFIGURATION
# ============================================================

CSV_PATH = Path("monthly_processed_bus_data.csv")

OUTPUT_ROOT = Path(
    "results/diagnostics/sequence_coverage"
)

TIME_COL = "event date and time"
TARGET_COL = "Delay(sec)"
EVENT_COL = "event type (EN)"
STOP_COL = "AMT Bus stop code"

ELAPSED_COL = "Time from the departure of the trip (sec)"

TEST_START = pd.Timestamp("2023-10-10 00:00:00")

WINDOW = 8
WINDOW_LENGTHS = [2, 4, 6, 8, 10, 12]

ROUTES = {
    "Route 1": "DANTE --> ROTONDA",
    "Route 2": "S.EUSEBIO --> THAON DI REVEL",
    "Route 3": "S.F. DA PAOLA --> VANNUCCI",
}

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

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("Loading processed dataset...")

df = pd.read_csv(CSV_PATH, low_memory=False)

df[TIME_COL] = pd.to_datetime(
    df[TIME_COL],
    errors="coerce"
)

df[TARGET_COL] = pd.to_numeric(
    df[TARGET_COL],
    errors="coerce"
).replace([np.inf, -np.inf], np.nan)

df = df.loc[
    df[TIME_COL].notna()
    & df[EVENT_COL].isin(VALID_EVENTS)
    & df["Route_Name"].isin(ROUTES.values())
].copy()

df = df.sort_values(
    TIME_COL,
    kind="mergesort"
).reset_index(drop=True)

print(f"Operational events: {len(df):,}")

all_summaries = []
all_window_results = []


# ============================================================
# ROUTE DIAGNOSTICS
# ============================================================

def diagnose_partition(
    data,
    route_label,
    partition,
    output_dir
):
    data = data.copy()

    data = data.sort_values(
        ["Bus_Trip_ID", TIME_COL],
        kind="mergesort"
    ).reset_index(drop=True)

    trip_groups = data.groupby(
        "Bus_Trip_ID",
        sort=False
    )

    # Position within each identified trip.
    data["Event_Position"] = trip_groups.cumcount() + 1

    # Total operational events within each trip.
    data["Trip_Length"] = trip_groups[
        TIME_COL
    ].transform("size")

    data["Eligible_Target"] = (
        data[EVENT_COL].isin(STOP_TARGETS)
        & data[TARGET_COL].notna()
    )

    data["Full_Window"] = (
        data["Event_Position"] >= WINDOW
    )

    labeled = data.loc[
        data["Eligible_Target"]
    ].copy()

    included = labeled.loc[
        labeled["Full_Window"]
    ].copy()

    excluded = labeled.loc[
        ~labeled["Full_Window"]
    ].copy()

    # --------------------------------------------------------
    # Exclusion reasons
    # --------------------------------------------------------

    excluded["Exclusion_Reason"] = np.where(
        excluded["Trip_Length"] < WINDOW,
        "Entire trip shorter than window",
        "Target occurs before full window"
    )

    short_trip_exclusions = int(
        (excluded["Trip_Length"] < WINDOW).sum()
    )

    early_position_exclusions = (
        len(excluded) - short_trip_exclusions
    )

    trip_lengths = trip_groups.size()

    short_trips = trip_lengths[
        trip_lengths < WINDOW
    ]

    coverage = (
        100 * len(included) / len(labeled)
        if len(labeled) else np.nan
    )

    summary = {
        "route": route_label,
        "partition": partition,
        "operational_events": len(data),
        "unique_trips": len(trip_lengths),
        "mean_trip_length": trip_lengths.mean(),
        "median_trip_length": trip_lengths.median(),
        "min_trip_length": trip_lengths.min(),
        "max_trip_length": trip_lengths.max(),
        "short_trips": len(short_trips),
        "short_trips_pct": (
            100 * len(short_trips) / len(trip_lengths)
            if len(trip_lengths) else np.nan
        ),
        "eligible_targets": len(labeled),
        "included_targets": len(included),
        "excluded_targets": len(excluded),
        "excluded_short_trip": short_trip_exclusions,
        "excluded_early_position": early_position_exclusions,
        "coverage_pct": coverage,
    }

    all_summaries.append(summary)

    print(f"\n--- {partition.upper()} ---")
    print(f"Operational events: {len(data):,}")
    print(f"Identified trips: {len(trip_lengths):,}")
    print(f"Mean trip length: {trip_lengths.mean():.2f}")
    print(f"Median trip length: {trip_lengths.median():.2f}")
    print(f"Trips shorter than {WINDOW}: {len(short_trips):,}")
    print(f"Eligible targets: {len(labeled):,}")
    print(f"Included targets: {len(included):,}")
    print(f"Excluded targets: {len(excluded):,}")
    print(f"Coverage: {coverage:.2f}%")

    print("\nExclusion reasons:")
    print(f"  Short trips: {short_trip_exclusions:,}")
    print(f"  Early positions: {early_position_exclusions:,}")

    # --------------------------------------------------------
    # Trip-length distribution
    # --------------------------------------------------------

    trip_length_distribution = (
        trip_lengths.value_counts()
        .sort_index()
        .rename_axis("trip_length")
        .reset_index(name="trip_count")
    )

    trip_length_distribution.to_csv(
        output_dir / f"{partition}_trip_lengths.csv",
        index=False
    )

    # --------------------------------------------------------
    # Labeled target positions
    # --------------------------------------------------------

    position_distribution = (
        labeled.groupby("Event_Position")
        .size()
        .reset_index(name="labeled_targets")
    )

    position_distribution["full_window_available"] = (
        position_distribution["Event_Position"] >= WINDOW
    )

    position_distribution.to_csv(
        output_dir / f"{partition}_target_positions.csv",
        index=False
    )

    print("\nTargets within the first seven events:")

    print(
        position_distribution.loc[
            position_distribution["Event_Position"] < WINDOW
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # Stop-level coverage
    # --------------------------------------------------------

    stop_coverage = (
        labeled.groupby(
            [STOP_COL, "Mapped_Stop_Name"],
            dropna=False
        )
        .agg(
            eligible_targets=("Eligible_Target", "size"),
            included_targets=("Full_Window", "sum"),
        )
        .reset_index()
    )

    stop_coverage["excluded_targets"] = (
        stop_coverage["eligible_targets"]
        - stop_coverage["included_targets"]
    )

    stop_coverage["coverage_pct"] = (
        100
        * stop_coverage["included_targets"]
        / stop_coverage["eligible_targets"]
    )

    stop_coverage = stop_coverage.sort_values(
        "excluded_targets",
        ascending=False
    )

    stop_coverage.to_csv(
        output_dir / f"{partition}_stop_coverage.csv",
        index=False
    )

    print("\nStops with the most excluded targets:")

    print(
        stop_coverage.head(10).to_string(index=False)
    )

    # --------------------------------------------------------
    # Inspect detected trip boundaries
    # --------------------------------------------------------

    boundary_data = data.sort_values(
        ["Bus id number", "Block number", TIME_COL],
        kind="mergesort"
    ).copy()

    boundary_data["Service_Date"] = (
        boundary_data[TIME_COL].dt.normalize()
    )

    group_cols = [
        "Bus id number",
        "Block number",
        "Service_Date",
    ]

    boundary_groups = boundary_data.groupby(
        group_cols,
        dropna=False,
        sort=False
    )

    previous_trip = boundary_groups[
        "Bus_Trip_ID"
    ].shift(1)

    previous_time = boundary_groups[
        TIME_COL
    ].shift(1)

    boundary_data["Detected_Boundary"] = (
        previous_trip.notna()
        & boundary_data["Bus_Trip_ID"].ne(previous_trip)
    )

    boundary_data["Gap_Seconds"] = (
        boundary_data[TIME_COL] - previous_time
    ).dt.total_seconds()

    boundary_data["Elapsed_Numeric"] = pd.to_numeric(
        boundary_data[ELAPSED_COL],
        errors="coerce"
    )

    boundary_data["Sequence_Numeric"] = pd.to_numeric(
        boundary_data["Trip sequence"],
        errors="coerce"
    )

    previous_elapsed = boundary_groups[
        "Elapsed_Numeric"
    ].shift(1)

    previous_sequence = boundary_groups[
        "Sequence_Numeric"
    ].shift(1)

    boundary_data["Departure_Event"] = (
        boundary_data[EVENT_COL].eq("Leave terminal")
    )

    boundary_data["Elapsed_Reset"] = (
        previous_elapsed.notna()
        & boundary_data["Elapsed_Numeric"].notna()
        & (
            previous_elapsed
            - boundary_data["Elapsed_Numeric"] >= 60
        )
        & (boundary_data["Elapsed_Numeric"] <= 120)
    )

    boundary_data["Long_Gap"] = (
        boundary_data["Gap_Seconds"] > 90 * 60
    )

    boundary_data["Sequence_Change"] = (
        previous_sequence.notna()
        & boundary_data["Sequence_Numeric"].notna()
        & boundary_data["Sequence_Numeric"].ne(
            previous_sequence
        )
    )

    boundaries = boundary_data.loc[
        boundary_data["Detected_Boundary"]
    ].copy()

    reason_cols = [
        "Departure_Event",
        "Elapsed_Reset",
        "Long_Gap",
        "Sequence_Change",
    ]

    boundaries["Number_of_Reasons"] = (
        boundaries[reason_cols].sum(axis=1)
    )

    boundary_summary = pd.DataFrame({
        "boundary_indicator": reason_cols,
        "count": [
            int(boundaries[col].sum())
            for col in reason_cols
        ],
        "exclusive_count": [
            int(
                (
                    boundaries[col]
                    & boundaries["Number_of_Reasons"].eq(1)
                ).sum()
            )
            for col in reason_cols
        ],
    })

    boundary_summary.to_csv(
        output_dir / f"{partition}_boundary_summary.csv",
        index=False
    )

    print("\nDetected within-day trip boundaries:")
    print(f"Total: {len(boundaries):,}")
    print(boundary_summary.to_string(index=False))

    print(
        "Boundaries without a matching indicator:",
        int(boundaries["Number_of_Reasons"].eq(0).sum())
    )

    # --------------------------------------------------------
    # Window-length sensitivity
    # --------------------------------------------------------

    window_results = []

    for window_length in WINDOW_LENGTHS:

        available = int(
            (
                labeled["Event_Position"] >= window_length
            ).sum()
        )

        result = {
            "route": route_label,
            "partition": partition,
            "window_length": window_length,
            "eligible_targets": len(labeled),
            "included_targets": available,
            "excluded_targets": len(labeled) - available,
            "coverage_pct": (
                100 * available / len(labeled)
                if len(labeled) else np.nan
            ),
        }

        window_results.append(result)
        all_window_results.append(result)

    window_df = pd.DataFrame(window_results)

    window_df.to_csv(
        output_dir / f"{partition}_window_coverage.csv",
        index=False
    )

    print("\nWindow-length sensitivity:")
    print(
        window_df[
            [
                "window_length",
                "included_targets",
                "excluded_targets",
                "coverage_pct",
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # Save diagnostic figures
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        trip_lengths,
        bins=40,
        color="steelblue",
        edgecolor="white"
    )

    ax.axvline(
        WINDOW,
        color="red",
        linestyle="--",
        label=f"Required window = {WINDOW}"
    )

    ax.set_title(
        f"{route_label} — {partition.title()}\n"
        "Operational Events per Identified Trip"
    )

    ax.set_xlabel("Events per trip")
    ax.set_ylabel("Number of trips")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{partition}_trip_lengths.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Target position distribution.

    fig, ax = plt.subplots(figsize=(12, 5))

    colors = np.where(
        position_distribution["Event_Position"] < WINDOW,
        "indianred",
        "steelblue"
    )

    ax.bar(
        position_distribution["Event_Position"],
        position_distribution["labeled_targets"],
        color=colors
    )

    ax.axvline(
        WINDOW - 0.5,
        color="red",
        linestyle="--",
        label="Minimum sequence position"
    )

    ax.set_title(
        f"{route_label} — {partition.title()}\n"
        "Distribution of Valid Delay Targets"
    )

    ax.set_xlabel("Event position within trip")
    ax.set_ylabel("Number of labeled targets")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{partition}_target_positions.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# RUN ALL THREE ROUTES
# ============================================================

for route_label, route_name in ROUTES.items():

    print("\n" + "=" * 70)
    print(route_label)
    print(route_name)
    print("=" * 70)

    output_dir = OUTPUT_ROOT / (
        route_label.upper().replace(" ", "_")
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    route_data = df.loc[
        df["Route_Name"].eq(route_name)
    ].copy()

    train_raw = route_data.loc[
        route_data[TIME_COL] < TEST_START
    ].copy()

    test_raw = route_data.loc[
        route_data[TIME_COL] >= TEST_START
    ].copy()

    # Reuse the existing feature-engineering function.
    # No model training takes place.

    train_fe, upstream_cap, avg_lookup, route_params = (
        feature_engineering(
            train_raw,
            is_train=True,
            add_rolling=True
        )
    )

    test_fe, _, _, _ = feature_engineering(
        test_raw,
        upstream_norm_cap=upstream_cap,
        avg_delay_lookup=avg_lookup,
        route_params=route_params,
        is_train=False,
        add_rolling=True
    )

    diagnose_partition(
        train_fe,
        route_label,
        "train",
        output_dir
    )

    diagnose_partition(
        test_fe,
        route_label,
        "test",
        output_dir
    )


# ============================================================
# COMBINED RESULTS
# ============================================================

summary_df = pd.DataFrame(all_summaries)

summary_df.to_csv(
    OUTPUT_ROOT / "all_routes_sequence_summary.csv",
    index=False
)

window_df = pd.DataFrame(all_window_results)

window_df.to_csv(
    OUTPUT_ROOT / "all_routes_window_coverage.csv",
    index=False
)

print("\n" + "=" * 70)
print("ALL ROUTES — SEQUENCE COVERAGE SUMMARY")
print("=" * 70)

print(
    summary_df[
        [
            "route",
            "partition",
            "unique_trips",
            "short_trips",
            "eligible_targets",
            "included_targets",
            "excluded_targets",
            "excluded_short_trip",
            "excluded_early_position",
            "coverage_pct",
        ]
    ].round(2).to_string(index=False)
)


# ============================================================
# COMBINED COVERAGE FIGURE
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

for route_label in ROUTES:

    subset = window_df.loc[
        window_df["route"].eq(route_label)
        & window_df["partition"].eq("test")
    ]

    ax.plot(
        subset["window_length"],
        subset["coverage_pct"],
        marker="o",
        linewidth=2,
        label=route_label
    )

ax.axvline(
    WINDOW,
    color="red",
    linestyle="--",
    label=f"Current window = {WINDOW}"
)

ax.set_title(
    "Holdout Sequence Coverage by Window Length"
)

ax.set_xlabel("Window length (events)")
ax.set_ylabel("Eligible target coverage (%)")
ax.set_xticks(WINDOW_LENGTHS)
ax.set_ylim(0, 105)
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUTPUT_ROOT / "all_routes_window_coverage.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"\nResults saved to: {OUTPUT_ROOT.resolve()}")
print("Sequence coverage diagnostics completed.")