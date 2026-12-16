"""
Dataset size, scope, and quality checks for AMT Genoa AVL data.

Input:
    monthly_processed_bus_data.csv

Output:
    results/eda/dataset_overview/size_scope_quick_report.json

This script provides descriptive statistics and data quality checks.
It does not modify the dataset or perform model training.

Delay statistics are calculated using all valid signed delays.
Weather statistics describe AVL event-level observations, rather
than unique historical weather timestamps.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

CSV_PATH = Path("monthly_processed_bus_data.csv")

OUTPUT_DIR = Path("results/eda/dataset_overview")
REPORT_PATH = OUTPUT_DIR / "size_scope_quick_report.json"

DATE_COL = "event date and time"
BUS_COL = "Bus id number"
ROUTE_COL = "Path ID"
STOP_ID_COL = "AMT Bus stop code"
PASSENGERS_COL = "Total_Passengers"
EVENT_TYPE_COL = "event type (EN)"
TARGET_COL = "Delay(sec)"

STOP_EVENTS = [
    "Stop (scheduled)",
    "Stop (unscheduled)"
]

WEATHER_FLAGS = [
    "Is_Windy",
    "Is_Raining",
    "Is_Foggy"
]

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s",
)


def pp(label, value):
    """Print a formatted dataset statistic."""
    print(f"{label:<48} {value}")


def main():

    print("=" * 70)
    print("AMT GENOA — DATASET SIZE, SCOPE AND QUALITY")
    print("=" * 70)

    # ========================================================
    # 2. Load dataset
    # ========================================================

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {CSV_PATH.resolve()}"
        )

    df = pd.read_csv(
        CSV_PATH,
        low_memory=False
    )

    pp("Loaded AVL events", f"{len(df):,}")

    # ========================================================
    # 3. Validate required columns
    # ========================================================

    required = [
        DATE_COL,
        BUS_COL,
        ROUTE_COL,
        STOP_ID_COL,
        EVENT_TYPE_COL,
        TARGET_COL,
    ]

    missing_columns = [
        col for col in required
        if col not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Missing required columns: {missing_columns}"
        )

    if PASSENGERS_COL not in df.columns:
        logging.warning(
            "Passenger column '%s' not found. "
            "Skipping passenger totals.",
            PASSENGERS_COL,
        )

    # ========================================================
    # 4. Parse timestamps
    # ========================================================

    df[DATE_COL] = pd.to_datetime(
        df[DATE_COL],
        errors="coerce",
    )

    invalid_timestamps = int(
        df[DATE_COL].isna().sum()
    )

    if invalid_timestamps:
        logging.warning(
            "%s events contain invalid timestamps.",
            invalid_timestamps,
        )

    # ========================================================
    # 5. Dataset size and scope
    # ========================================================

    min_ts = df[DATE_COL].min()
    max_ts = df[DATE_COL].max()

    n_buses = int(
        df[BUS_COL].nunique(dropna=True)
    )

    n_routes = int(
        df[ROUTE_COL].nunique(dropna=True)
    )

    # Normalize stop codes to avoid counting equivalent
    # identifiers separately.
    stop_codes = pd.to_numeric(
        df[STOP_ID_COL],
        errors="coerce"
    )

    valid_stop_codes = stop_codes.where(
        stop_codes.notna()
        & np.isfinite(stop_codes)
        & (stop_codes % 1 == 0)
    )

    n_stops = int(
        valid_stop_codes.nunique(dropna=True)
    )

    print("\n--- Dataset Overview ---")

    pp("Start date", min_ts)
    pp("End date", max_ts)
    pp("Total AVL events", f"{len(df):,}")
    pp("Unique buses", f"{n_buses:,}")
    pp("Unique Path IDs", f"{n_routes:,}")
    pp("Unique AMT stop codes", f"{n_stops:,}")
    pp("Invalid timestamps", f"{invalid_timestamps:,}")

    # ========================================================
    # 6. Passenger movements
    # ========================================================

    total_movements = None

    if PASSENGERS_COL in df.columns:

        pax = pd.to_numeric(
            df[PASSENGERS_COL],
            errors="coerce",
        ).replace([np.inf, -np.inf], np.nan)

        negative_pax = int(
            pax.lt(0).sum()
        )

        if negative_pax:
            logging.warning(
                "%s events contain negative passenger counts.",
                negative_pax,
            )

        # Exclude invalid negative counts from the
        # descriptive total.
        pax = pax.where(pax >= 0)

        total_movements = float(
            pax.sum(skipna=True)
        )

        print("\n--- Passenger Statistics ---")

        pp(
            "Total passenger movements",
            f"{total_movements:,.0f}"
        )

        ratio = total_movements / max(len(df), 1)

        pp(
            "Passenger movements per event",
            f"{ratio:.2f}"
        )

        if ratio < 0.1:
            logging.info(
                "Low passenger/event ratio; "
                "non-stop events may dominate."
            )

        elif ratio > 20:
            logging.warning(
                "High passenger/event ratio; "
                "check possible double counting."
            )

    # ========================================================
    # 7. Event type distribution
    # ========================================================

    event_counts = df[EVENT_TYPE_COL].value_counts(
        dropna=False
    )

    print("\n--- Event Type Distribution (Top 10) ---")
    print(event_counts.head(10).to_string())

    # ========================================================
    # 8. Stop events and target availability
    # ========================================================

    stop_mask = df[EVENT_TYPE_COL].isin(
        STOP_EVENTS
    )

    stop_delays = pd.to_numeric(
        df.loc[stop_mask, TARGET_COL],
        errors="coerce",
    ).replace([np.inf, -np.inf], np.nan)

    total_stop_events = int(stop_mask.sum())

    valid_delay_stops = int(
        stop_delays.notna().sum()
    )

    missing_delay_stops = int(
        stop_delays.isna().sum()
    )

    valid_stop_delay_pct = (
        round(
            100 * valid_delay_stops / total_stop_events,
            2
        )
        if total_stop_events else None
    )

    missing_stop_delay_pct = (
        round(
            100 * missing_delay_stops / total_stop_events,
            2
        )
        if total_stop_events else None
    )

    print("\n--- Stop Event Target Availability ---")

    pp(
        "Total stop events",
        f"{total_stop_events:,}"
    )

    pp(
        "Stops with valid delay",
        f"{valid_delay_stops:,}"
    )

    pp(
        "Stops with missing delay",
        f"{missing_delay_stops:,}"
    )

    if total_stop_events:

        pp(
            "Valid stop delays (%)",
            f"{valid_stop_delay_pct:.2f}%"
        )

        pp(
            "Missing stop delays (%)",
            f"{missing_stop_delay_pct:.2f}%"
        )

    # Missing-delay events remain in the processed dataset.
    #
    # During model feature engineering, lag histories use
    # previously observed delays and skip missing values.
    #
    # Only eligible stop events with valid target delays
    # are used for supervised training and evaluation.

    # ========================================================
    # 9. Potential duplicate events
    # ========================================================

    key_cols = [
        BUS_COL,
        DATE_COL,
        STOP_ID_COL
    ]

    duplicate_mask = df.duplicated(
        subset=key_cols,
        keep=False,
    )

    duplicate_rows = int(
        duplicate_mask.sum()
    )

    duplicate_extras = int(
        df.duplicated(
            subset=key_cols,
            keep="first"
        ).sum()
    )

    print("\n--- Duplicate Checks ---")

    pp(
        "Rows sharing a potential duplicate key",
        f"{duplicate_rows:,}"
    )

    pp(
        "Duplicate rows beyond first occurrence",
        f"{duplicate_extras:,}"
    )

    if duplicate_rows:

        print("\nSample potential duplicates:")

        print(
            df.loc[duplicate_mask, key_cols]
            .head(10)
            .to_string(index=False)
        )

    # This key is diagnostic and is not guaranteed to
    # uniquely identify every AVL event.
    #
    # Potential duplicates are reported, not removed.

    # ========================================================
    # 10. Missing values
    # ========================================================

    critical_columns = [
        BUS_COL,
        ROUTE_COL,
        STOP_ID_COL,
        DATE_COL,
        TARGET_COL,
    ]

    missing_pct = (
        df[critical_columns]
        .isna()
        .mean()
        .mul(100)
        .round(2)
    )

    print("\n--- Missingness (%) ---")
    print(missing_pct.to_string())

    # ========================================================
    # 11. Delay distribution
    # ========================================================

    delay = pd.to_numeric(
        df[TARGET_COL],
        errors="coerce",
    ).replace([np.inf, -np.inf], np.nan)

    valid_delay_events = int(
        delay.notna().sum()
    )

    missing_delay_events = int(
        delay.isna().sum()
    )

    print("\n--- Delay Distribution (All Events) ---")

    pp(
        "Events with valid delay",
        f"{valid_delay_events:,}"
    )

    pp(
        "Events with missing delay",
        f"{missing_delay_events:,}"
    )

    # Signed delays are preserved here.
    # Negative values represent early arrivals.

    if delay.notna().any():

        median_delay = float(
            delay.median()
        )

        p95_delay = float(
            delay.quantile(0.95)
        )

        p99_delay = float(
            delay.quantile(0.99)
        )

        pp(
            "Median delay (sec)",
            f"{median_delay:.2f}"
        )

        pp(
            "95th percentile (sec)",
            f"{p95_delay:.2f}"
        )

        pp(
            "99th percentile (sec)",
            f"{p99_delay:.2f}"
        )

        if p99_delay <= median_delay:
            logging.warning(
                "Unusual delay distribution: p99 <= median."
            )

    else:

        median_delay = None
        p95_delay = None
        p99_delay = None

        logging.warning(
            "No valid delay values found."
        )

    # ========================================================
    # 12. Weather coverage and frequencies
    # ========================================================

    print("\n--- Weather Coverage and Frequencies ---")

    weather_summary = {}

    for col in WEATHER_FLAGS:

        if col not in df.columns:

            logging.warning(
                "Weather column '%s' not found.",
                col
            )

            continue

        values = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        # Only valid binary observations are included
        # when calculating weather frequencies.
        valid = values[values.isin([0, 1])]

        valid_count = int(len(valid))

        missing_or_invalid = int(
            len(df) - valid_count
        )

        positive_count = int(
            valid.eq(1).sum()
        )

        positive_pct = (
            round(
                100 * valid.mean(),
                2
            )
            if valid_count else None
        )

        coverage_pct = (
            round(
                100 * valid_count / len(df),
                2
            )
            if len(df) else None
        )

        weather_summary[col] = {
            "valid_observations": valid_count,
            "missing_or_invalid_observations": (
                missing_or_invalid
            ),
            "coverage_pct": coverage_pct,
            "positive_observations": positive_count,
            "positive_pct": positive_pct,
        }

        print(f"\n{col}:")

        pp(
            "  Valid observations",
            f"{valid_count:,}"
        )

        pp(
            "  Missing or invalid observations",
            f"{missing_or_invalid:,}"
        )

        pp(
            "  Positive observations",
            f"{positive_count:,}"
        )

        if coverage_pct is not None:

            pp(
                "  Weather coverage",
                f"{coverage_pct:.2f}%"
            )

        if positive_pct is not None:

            pp(
                "  Positive observations (%)",
                f"{positive_pct:.2f}%"
            )

    # Weather frequencies are calculated across AVL events.
    # They are not frequencies across unique weather timestamps.
    #
    # Missing weather observations are not classified as
    # dry, calm or fog-free conditions.

    # ========================================================
    # 13. Save summary report
    # ========================================================

    report = {
        "dataset": CSV_PATH.name,

        "total_events": int(len(df)),

        "start_date": (
            str(min_ts)
            if pd.notna(min_ts) else None
        ),

        "end_date": (
            str(max_ts)
            if pd.notna(max_ts) else None
        ),

        "unique_buses": n_buses,
        "unique_path_ids": n_routes,
        "unique_amt_stop_codes": n_stops,

        "total_passenger_movements": total_movements,

        "total_stop_events": total_stop_events,
        "stops_with_valid_delay": valid_delay_stops,
        "stops_with_missing_delay": missing_delay_stops,

        "valid_stop_delay_pct": valid_stop_delay_pct,
        "missing_stop_delay_pct": missing_stop_delay_pct,

        "invalid_timestamps": invalid_timestamps,

        "potential_duplicate_key_rows": duplicate_rows,

        "potential_duplicate_rows_beyond_first": (
            duplicate_extras
        ),

        "events_with_valid_delay": valid_delay_events,
        "events_with_missing_delay": missing_delay_events,

        "delay_statistics_scope": (
            "All events with valid signed delays"
        ),

        "median_delay_seconds": median_delay,
        "p95_delay_seconds": p95_delay,
        "p99_delay_seconds": p99_delay,

        "weather_statistics_scope": (
            "AVL event-level weather observations"
        ),

        "weather_summary": weather_summary,
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with REPORT_PATH.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    # ========================================================
    # 14. Completion
    # ========================================================

    print("\n" + "=" * 70)
    print("DATASET AUDIT COMPLETED")
    print("=" * 70)

    print(f"\nSaved report: {REPORT_PATH.resolve()}")
    print("Original dataset remains unchanged.")

    logging.info(
        "Dataset validation completed."
    )


if __name__ == "__main__":
    main()