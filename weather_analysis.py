
"""
Weather Condition Analysis on Bus Delays
=========================================

Project:
    Urban Bus Delay Prediction and Operational Optimization
    Using Explainable Machine Learning

Description:
    Examines associations between historical weather conditions
    and bus delays across three selected routes in Genoa, Italy.

Analysis:
    1. Weather condition frequency.
    2. Average delay under different weather conditions.
    3. Route-specific weather comparisons.
    4. Rain intensity analysis.
    5. Rush-hour and weather interactions.
    6. Daily delay patterns during weather-active periods.
    7. Temperature distribution and delay relationship.

Methodology:
    - Scheduled and unscheduled stop events only.
    - Weather frequencies use all eligible stop observations
      with valid weather information.
    - Delay statistics use observations with valid delay values.
    - Signed delays are retained, including early arrivals.
    - Windy conditions: wind speed >= 5.5 m/s
      (Beaufort force 4 or higher).
    - Precipitation represents preceding-hour accumulation
      assigned to the 30-minute weather grid.
    - Missing weather observations are not classified as dry,
      calm or fog-free.
    - Weather associations are descriptive, not causal.

Input:
    monthly_processed_bus_data.csv

Output:
    results/eda/weather/
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates


# ==============================================================
# 1. Configuration
# ==============================================================

CSV_PATH = Path("monthly_processed_bus_data.csv")
OUTPUT_DIR = Path("results/eda/weather")

SHOW_PLOTS = False
FIGURE_DPI = 300
RANDOM_STATE = 42

SCATTER_SAMPLE = 10_000
BOXPLOT_SAMPLE = 20_000

ROUTE_COL = "Route_Name"
EVENT_COL = "event type (EN)"
TIME_COL = "event date and time"
DELAY_COL = "Delay(sec)"

ROUTES = [
    "DANTE --> ROTONDA",
    "S.EUSEBIO --> THAON DI REVEL",
    "S.F. DA PAOLA --> VANNUCCI",
]

ROUTE_LABELS = {
    "DANTE --> ROTONDA": "DANTE → ROTONDA",
    "S.EUSEBIO --> THAON DI REVEL": "S.EUSEBIO → THAON DI REVEL",
    "S.F. DA PAOLA --> VANNUCCI": "S.F. DA PAOLA → VANNUCCI",
}

ROUTE_ORDER = list(ROUTE_LABELS.values())

STOP_EVENTS = {
    "Stop (scheduled)",
    "Stop (unscheduled)",
}

WEATHER_FLAGS = [
    "Is_Raining",
    "Is_Foggy",
    "Is_Windy",
]

WEATHER_NUMS = [
    "temperature",
    "precipitation",
]

FLAG_LABELS = {
    "Is_Raining": "Rain",
    "Is_Foggy": "Fog",
    "Is_Windy": "Wind",
}

RUSH_HOURS = {7, 8, 9, 16, 17, 18}

RAIN_LABELS = [
    "Dry (0)",
    "Light (0–2.5)",
    "Moderate (2.5–7.6)",
    "Heavy (>7.6)",
]

REQUIRED_COLUMNS = [
    ROUTE_COL,
    EVENT_COL,
    TIME_COL,
    DELAY_COL,
    *WEATHER_FLAGS,
    *WEATHER_NUMS,
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)

sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="deep",
)


# ==============================================================
# 2. Output Utilities
# ==============================================================

def save_figure(fig, filename):
    """Save a figure and optionally display it."""

    path = OUTPUT_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )

    logger.info("Saved figure: %s", path)

    if SHOW_PLOTS:
        plt.show()

    plt.close(fig)


def save_table(df, filename):
    """Export a statistical summary to CSV."""

    path = OUTPUT_DIR / filename

    df.to_csv(
        path,
        index=False,
        float_format="%.4f",
    )

    logger.info("Saved table: %s", path)


def print_table(title, df):
    """Display a formatted statistical table."""

    print(f"\n=== {title} ===")
    print(df.round(2).to_string(index=False))


# ==============================================================
# 3. Data Loading and Preparation
# ==============================================================

def load_weather_data():
    """Load and validate weather-related AVL observations."""

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {CSV_PATH}"
        )

    available_columns = pd.read_csv(
        CSV_PATH,
        nrows=0,
    ).columns

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in available_columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    logger.info("Loading processed AVL dataset...")

    df = pd.read_csv(
        CSV_PATH,
        usecols=REQUIRED_COLUMNS,
        low_memory=False,
    )

    logger.info(
        "Loaded %s observations.",
        f"{len(df):,}",
    )

    # Restrict analysis to selected routes and stop events.
    df = df.loc[
        df[ROUTE_COL].isin(ROUTES)
        & df[EVENT_COL].isin(STOP_EVENTS)
    ].copy()

    if df.empty:
        raise ValueError(
            "No eligible stop observations found."
        )

    df[ROUTE_COL] = df[ROUTE_COL].map(ROUTE_LABELS)

    df[TIME_COL] = pd.to_datetime(
        df[TIME_COL],
        errors="coerce",
    )

    invalid_timestamps = df[TIME_COL].isna().sum()

    if invalid_timestamps:
        logger.warning(
            "Removing %s observations with invalid timestamps.",
            f"{invalid_timestamps:,}",
        )

        df = df.dropna(subset=[TIME_COL]).copy()

    if df.empty:
        raise ValueError(
            "No observations remain after timestamp validation."
        )

    # Preserve signed delays and missing target values.
    df[DELAY_COL] = pd.to_numeric(
        df[DELAY_COL],
        errors="coerce",
    ).replace([np.inf, -np.inf], np.nan)

    # Validate binary weather indicators.
    for col in WEATHER_FLAGS:
        values = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        invalid = (
            values.notna()
            & ~values.isin([0, 1])
        )

        if invalid.any():
            logger.warning(
                "%s invalid binary values in %s.",
                f"{invalid.sum():,}",
                col,
            )

        df[col] = (
            values.where(values.isin([0, 1]))
            .astype("Int64")
        )

    # Validate continuous weather variables.
    for col in WEATHER_NUMS:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        ).replace([np.inf, -np.inf], np.nan)

    # Negative precipitation is invalid.
    df.loc[
        df["precipitation"] < 0,
        "precipitation",
    ] = np.nan

    # Derive temporal features consistently with the models.
    df["Date"] = df[TIME_COL].dt.normalize()
    df["Event_hour"] = df[TIME_COL].dt.hour

    df["Is_Rush_Hour"] = (
        df["Event_hour"]
        .isin(RUSH_HOURS)
        .astype(int)
    )

    df["Rush_Period"] = df["Is_Rush_Hour"].map({
        0: "Non-rush hour",
        1: "Rush hour",
    })

    df = df.sort_values(TIME_COL).reset_index(drop=True)

    return df


# ==============================================================
# 4. Dataset Overview
# ==============================================================

def dataset_overview(df):
    """Report analysis scope and weather-data completeness."""

    total = len(df)
    valid_delay = df[DELAY_COL].notna().sum()
    missing_delay = df[DELAY_COL].isna().sum()

    print("\n=== Weather Analysis Dataset ===")
    print(f"Eligible stop events: {total:,}")
    print(f"Valid delay observations: {valid_delay:,}")
    print(f"Missing delay observations: {missing_delay:,}")
    print(f"Missing delay percentage: {100 * missing_delay / total:.2f}%")
    print(f"Start timestamp: {df[TIME_COL].min()}")
    print(f"End timestamp:   {df[TIME_COL].max()}")

    overview = pd.DataFrame([{
        "Eligible_Stop_Events": total,
        "Valid_Delay_Observations": valid_delay,
        "Missing_Delay_Observations": missing_delay,
        "Missing_Delay_Percent": 100 * missing_delay / total,
        "Start_Timestamp": df[TIME_COL].min(),
        "End_Timestamp": df[TIME_COL].max(),
    }])

    save_table(
        overview,
        "dataset_overview.csv",
    )

    missingness = pd.DataFrame({
        "Variable": WEATHER_FLAGS + WEATHER_NUMS,
        "Missing_Count": (
            df[WEATHER_FLAGS + WEATHER_NUMS]
            .isna()
            .sum()
            .values
        ),
    })

    missingness["Missing_Percent"] = (
        missingness["Missing_Count"] / total * 100
    )

    print_table(
        "Weather Missingness",
        missingness,
    )

    save_table(
        missingness,
        "weather_missingness.csv",
    )


# ==============================================================
# 5. Weather Frequency Analysis
# ==============================================================

def weather_frequency_table(frame, route="Overall"):
    """Calculate weather frequencies using valid observations."""

    rows = []

    for flag in WEATHER_FLAGS:

        valid = frame[flag].dropna()

        positive = int(valid.eq(1).sum())
        negative = int(valid.eq(0).sum())

        rows.append({
            "Route": route,
            "Weather_Flag": flag,
            "Weather": FLAG_LABELS[flag],
            "Total_Events": len(frame),
            "Valid_Weather_Events": len(valid),
            "Missing_Weather_Events": len(frame) - len(valid),
            "Positive_Count": positive,
            "Negative_Count": negative,
            "Frequency_Percent": (
                100 * positive / len(valid)
                if len(valid) else np.nan
            ),
        })

    return pd.DataFrame(rows)


def analyze_weather_frequency(df):
    """Analyze and visualize overall and route-level frequencies."""

    overall = weather_frequency_table(df)

    route_tables = [
        weather_frequency_table(
            df.loc[df[ROUTE_COL] == route],
            route,
        )
        for route in ROUTE_ORDER
    ]

    per_route = pd.concat(
        route_tables,
        ignore_index=True,
    )

    print_table(
        "Overall Weather Frequency",
        overall,
    )

    print_table(
        "Weather Frequency by Route",
        per_route,
    )

    save_table(
        overall,
        "weather_frequency_overall.csv",
    )

    save_table(
        per_route,
        "weather_frequency_by_route.csv",
    )

    # Overall weather frequency.
    fig, ax = plt.subplots(figsize=(7, 5))

    sns.barplot(
        data=overall,
        x="Weather",
        y="Frequency_Percent",
        ax=ax,
    )

    ax.set_title("Weather Condition Frequency")
    ax.set_xlabel("")
    ax.set_ylabel("Valid stop events (%)")
    ax.set_ylim(
        0,
        max(
            5,
            overall["Frequency_Percent"].fillna(0).max() * 1.2,
        ),
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f%%",
            padding=3,
        )

    save_figure(
        fig,
        "01_weather_frequency_overall.png",
    )

    # Weather frequency by route.
    fig, ax = plt.subplots(figsize=(12, 6))

    sns.barplot(
        data=per_route,
        x="Route",
        y="Frequency_Percent",
        hue="Weather",
        order=ROUTE_ORDER,
        ax=ax,
    )

    ax.set_title("Weather Condition Frequency by Route")
    ax.set_xlabel("")
    ax.set_ylabel("Valid stop events (%)")
    ax.tick_params(axis="x", rotation=12)
    ax.legend(title="Weather condition")

    save_figure(
        fig,
        "02_weather_frequency_by_route.png",
    )


# ==============================================================
# 6. Delay Statistics by Weather Condition
# ==============================================================

def delay_statistics(frame):
    """Calculate descriptive statistics for valid signed delays."""

    delays = frame[DELAY_COL].dropna()

    return {
        "Total_Events": len(frame),
        "Valid_Delay_Count": len(delays),
        "Missing_Delay_Count": len(frame) - len(delays),
        "Mean_Delay_sec": delays.mean(),
        "Median_Delay_sec": delays.median(),
        "Std_Delay_sec": delays.std(),
        "P90_Delay_sec": delays.quantile(0.90),
    }


def weather_delay_table(frame, route="Overall"):
    """Summarize delays for each binary weather condition."""

    rows = []

    for flag in WEATHER_FLAGS:
        for state in [0, 1]:

            subset = frame.loc[
                frame[flag].eq(state).fillna(False)
            ]

            rows.append({
                "Route": route,
                "Weather_Flag": flag,
                "Weather": FLAG_LABELS[flag],
                "State": "Yes" if state else "No",
                **delay_statistics(subset),
            })

    return pd.DataFrame(rows)


def calculate_delay_differences(table):
    """Compare mean delays with and without each condition."""

    rows = []

    for (route, flag), group in table.groupby(
        ["Route", "Weather_Flag"],
        sort=False,
    ):

        no = group.loc[group["State"] == "No"].iloc[0]
        yes = group.loc[group["State"] == "Yes"].iloc[0]

        mean_no = no["Mean_Delay_sec"]
        mean_yes = yes["Mean_Delay_sec"]

        difference = mean_yes - mean_no

        relative_difference = (
            100 * difference / mean_no
            if pd.notna(mean_no) and mean_no > 0
            else np.nan
        )

        rows.append({
            "Route": route,
            "Weather_Flag": flag,
            "Valid_Count_No": no["Valid_Delay_Count"],
            "Valid_Count_Yes": yes["Valid_Delay_Count"],
            "Mean_Delay_No_sec": mean_no,
            "Mean_Delay_Yes_sec": mean_yes,
            "Difference_sec": difference,
            "Relative_Difference_Percent": relative_difference,
        })

    return pd.DataFrame(rows)


def analyze_weather_delays(df):
    """Compare delays across weather conditions and routes."""

    overall = weather_delay_table(df)

    per_route = pd.concat(
        [
            weather_delay_table(
                df.loc[df[ROUTE_COL] == route],
                route,
            )
            for route in ROUTE_ORDER
        ],
        ignore_index=True,
    )

    differences = calculate_delay_differences(
        pd.concat(
            [overall, per_route],
            ignore_index=True,
        )
    )

    print_table(
        "Average Delay by Weather Condition",
        overall,
    )

    print_table(
        "Weather-Associated Delay Differences",
        differences,
    )

    save_table(
        overall,
        "weather_delay_overall.csv",
    )

    save_table(
        per_route,
        "weather_delay_by_route.csv",
    )

    save_table(
        differences,
        "weather_delay_differences.csv",
    )

    # Plot only conditions with valid delay observations
    # in both weather states.
    comparable_flags = [
        flag for flag in WEATHER_FLAGS
        if (
            overall.loc[
                overall["Weather_Flag"] == flag,
                "Valid_Delay_Count",
            ] > 0
        ).all()
    ]

    if not comparable_flags:
        logger.warning(
            "No weather conditions have both valid delay groups."
        )
        return

    overall_plot = overall.loc[
        overall["Weather_Flag"].isin(comparable_flags)
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.barplot(
        data=overall_plot,
        x="Weather",
        y="Mean_Delay_sec",
        hue="State",
        hue_order=["No", "Yes"],
        ax=ax,
    )

    ax.set_title("Average Delay by Weather Condition")
    ax.set_xlabel("")
    ax.set_ylabel("Mean signed delay (seconds)")
    ax.legend(title="Condition present")

    save_figure(
        fig,
        "03_weather_delay_overall.png",
    )

    # Separate panels prevent rain and wind averages
    # from being incorrectly combined.
    fig, axes = plt.subplots(
        nrows=len(comparable_flags),
        ncols=1,
        figsize=(12, 4.5 * len(comparable_flags)),
        squeeze=False,
    )

    for ax, flag in zip(axes.ravel(), comparable_flags):

        subset = per_route.loc[
            (per_route["Weather_Flag"] == flag)
            & (per_route["Valid_Delay_Count"] > 0)
        ]

        sns.barplot(
            data=subset,
            x="Route",
            y="Mean_Delay_sec",
            hue="State",
            hue_order=["No", "Yes"],
            order=ROUTE_ORDER,
            ax=ax,
        )

        ax.set_title(
            f"Average Delay by Route — {FLAG_LABELS[flag]}"
        )

        ax.set_xlabel("")
        ax.set_ylabel("Mean signed delay (seconds)")
        ax.tick_params(axis="x", rotation=12)
        ax.legend(title="Condition present")

    save_figure(
        fig,
        "04_weather_delay_by_route.png",
    )


# ==============================================================
# 7. Rain Intensity Analysis
# ==============================================================

def assign_rain_bands(df):
    """Classify preceding-hour precipitation into intensity bands."""

    precipitation = df["precipitation"]

    bands = pd.Series(
        pd.NA,
        index=df.index,
        dtype="string",
    )

    # Dry conditions must represent exactly zero precipitation.
    bands.loc[precipitation.eq(0)] = RAIN_LABELS[0]

    bands.loc[
        precipitation.gt(0)
        & precipitation.le(2.5)
    ] = RAIN_LABELS[1]

    bands.loc[
        precipitation.gt(2.5)
        & precipitation.le(7.6)
    ] = RAIN_LABELS[2]

    bands.loc[
        precipitation.gt(7.6)
    ] = RAIN_LABELS[3]

    return pd.Categorical(
        bands,
        categories=RAIN_LABELS,
        ordered=True,
    )


def analyze_rain_intensity(df):
    """Analyze signed delays across precipitation intensity bands."""

    df["RainBand"] = assign_rain_bands(df)

    rows = []

    for band in RAIN_LABELS:

        subset = df.loc[df["RainBand"] == band]

        rows.append({
            "Rain_Band": band,
            **delay_statistics(subset),
        })

    table = pd.DataFrame(rows)

    print_table(
        "Delay by Rain Intensity Band",
        table,
    )

    print(
        "\nMissing precipitation observations:",
        f"{df['precipitation'].isna().sum():,}",
    )

    save_table(
        table,
        "rain_intensity_delay.csv",
    )

    valid = table.loc[
        table["Valid_Delay_Count"] > 0
    ]

    if valid.empty:
        logger.warning(
            "No valid delays for rain intensity analysis."
        )
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=valid,
        x="Rain_Band",
        y="Mean_Delay_sec",
        order=RAIN_LABELS,
        ax=ax,
    )

    ax.set_title("Average Delay by Rain Intensity")
    ax.set_xlabel("Preceding-hour precipitation (mm)")
    ax.set_ylabel("Mean signed delay (seconds)")
    ax.tick_params(axis="x", rotation=10)

    save_figure(
        fig,
        "05_delay_by_rain_intensity.png",
    )


# ==============================================================
# 8. Rush-Hour and Weather Analysis
# ==============================================================

def analyze_rush_hour_weather(df):
    """Compare weather-associated delays across rush-hour periods."""

    rows = []

    for flag in WEATHER_FLAGS:
        for rush in [0, 1]:
            for state in [0, 1]:

                mask = (
                    df["Is_Rush_Hour"].eq(rush)
                    & df[flag].eq(state).fillna(False)
                )

                subset = df.loc[mask]

                rows.append({
                    "Weather_Flag": flag,
                    "Weather": FLAG_LABELS[flag],
                    "Rush_Period": (
                        "Rush hour" if rush
                        else "Non-rush hour"
                    ),
                    "State": "Yes" if state else "No",
                    **delay_statistics(subset),
                })

    table = pd.DataFrame(rows)

    print_table(
        "Rush-Hour and Weather Delay Statistics",
        table,
    )

    save_table(
        table,
        "rush_hour_weather_delay.csv",
    )

    for flag in WEATHER_FLAGS:

        plot_data = df.dropna(
            subset=[flag, DELAY_COL]
        ).copy()

        if plot_data[flag].nunique() < 2:
            continue

        plot_data["Weather_State"] = (
            plot_data[flag].map({
                0: "No",
                1: "Yes",
            })
        )

        # Sample each group separately so uncommon
        # weather conditions remain represented.
        sampled_groups = []

        for _, group in plot_data.groupby(
            ["Weather_State", "Rush_Period"]
        ):

            sampled_groups.append(
                group.sample(
                    n=min(
                        len(group),
                        BOXPLOT_SAMPLE // 4,
                    ),
                    random_state=RANDOM_STATE,
                )
            )

        plot_data = pd.concat(
            sampled_groups,
            ignore_index=True,
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.boxplot(
            data=plot_data,
            x="Weather_State",
            y=DELAY_COL,
            hue="Rush_Period",
            order=["No", "Yes"],
            hue_order=[
                "Non-rush hour",
                "Rush hour",
            ],
            showfliers=False,
            ax=ax,
        )

        ax.set_title(
            f"Delay Distribution by {FLAG_LABELS[flag]} "
            "and Rush-Hour Period"
        )

        ax.set_xlabel(
            f"{FLAG_LABELS[flag]} present"
        )

        ax.set_ylabel("Signed delay (seconds)")
        ax.legend(title="Period")

        save_figure(
            fig,
            f"06_rush_hour_{FLAG_LABELS[flag].lower()}.png",
        )


# ==============================================================
# 9. Daily Weather and Delay Patterns
# ==============================================================

def analyze_daily_weather(df):
    """Summarize daily delay and weather-active observations."""

    # A weather-active observation has rain or wind.
    # Moderate/heavy precipitation is already included
    # in the positive precipitation indicator.
    active_mask = (
        df["Is_Raining"].eq(1).fillna(False)
        | df["Is_Windy"].eq(1).fillna(False)
    )

    active = df.loc[active_mask].copy()

    worst_days = (
        active.groupby("Date", as_index=False)
        .agg(
            Total_Weather_Active_Events=(
                DELAY_COL,
                "size",
            ),
            Valid_Delay_Count=(
                DELAY_COL,
                "count",
            ),
            Mean_Delay_sec=(
                DELAY_COL,
                "mean",
            ),
            Median_Delay_sec=(
                DELAY_COL,
                "median",
            ),
        )
        .dropna(subset=["Mean_Delay_sec"])
        .sort_values(
            "Mean_Delay_sec",
            ascending=False,
        )
        .head(10)
    )

    print_table(
        "Top 10 Weather-Active Days by Mean Delay",
        worst_days,
    )

    save_table(
        worst_days,
        "top_weather_active_days.csv",
    )

    daily = (
        df.groupby("Date", as_index=False)
        .agg(
            Total_Events=(DELAY_COL, "size"),
            Valid_Delay_Count=(DELAY_COL, "count"),
            Mean_Delay_sec=(DELAY_COL, "mean"),
            Median_Delay_sec=(DELAY_COL, "median"),
            Valid_Rain_Events=("Is_Raining", "count"),
            Valid_Wind_Events=("Is_Windy", "count"),
            Rain_Share=("Is_Raining", "mean"),
            Wind_Share=("Is_Windy", "mean"),
        )
        .sort_values("Date")
    )

    daily["Rain_Share_Percent"] = (
        daily.pop("Rain_Share") * 100
    ).astype(float)

    daily["Wind_Share_Percent"] = (
        daily.pop("Wind_Share") * 100
    ).astype(float)

    save_table(
        daily,
        "daily_weather_delay_summary.csv",
    )

    # Daily mean delay with weather frequency overlay.
    fig, ax1 = plt.subplots(figsize=(13, 6))

    ax1.plot(
        daily["Date"],
        daily["Mean_Delay_sec"],
        marker="o",
        linewidth=2,
        color="steelblue",
        label="Mean delay",
    )

    ax1.set_xlabel("Date")
    ax1.set_ylabel(
        "Mean signed delay (seconds)",
        color="steelblue",
    )

    ax2 = ax1.twinx()

    ax2.plot(
        daily["Date"],
        daily["Rain_Share_Percent"],
        linestyle="--",
        color="darkorange",
        linewidth=1.8,
        label="Rain share",
    )

    ax2.plot(
        daily["Date"],
        daily["Wind_Share_Percent"],
        linestyle=":",
        color="seagreen",
        linewidth=1.8,
        label="Wind share",
    )

    ax2.set_ylabel("Valid stop events (%)")
    ax2.set_ylim(0, 100)
    ax2.grid(False)

    ax1.set_title(
        "Daily Average Delay and Weather Conditions"
    )

    locator = mdates.AutoDateLocator(
        minticks=5,
        maxticks=10,
    )

    ax1.xaxis.set_major_locator(locator)

    ax1.xaxis.set_major_formatter(
        mdates.DateFormatter("%d %b")
    )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper right",
    )

    fig.autofmt_xdate()

    save_figure(
        fig,
        "07_daily_delay_weather_overlay.png",
    )


# ==============================================================
# 10. Temperature Analysis
# ==============================================================

def analyze_temperature(df):
    """Examine temperature distribution and its relation to delay."""

    temperature = df["temperature"].dropna()

    summary = (
        temperature.describe()
        .rename_axis("Statistic")
        .reset_index(name="Temperature_C")
    )

    print_table(
        "Temperature Statistics",
        summary,
    )

    save_table(
        summary,
        "temperature_summary.csv",
    )

    if temperature.empty:
        logger.warning(
            "No valid temperature observations."
        )
        return

    # Temperature distribution across eligible stop events.
    fig, ax = plt.subplots(figsize=(9, 5))

    sns.histplot(
        temperature,
        bins=40,
        kde=temperature.nunique() > 1,
        ax=ax,
    )

    ax.set_title("Temperature Distribution")
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Stop events")

    save_figure(
        fig,
        "08_temperature_distribution.png",
    )

    # Remove missing delays before sampling.
    valid = df.dropna(
        subset=["temperature", DELAY_COL]
    ).copy()

    if valid.empty:
        logger.warning(
            "No valid temperature-delay pairs."
        )
        return

    pearson = valid["temperature"].corr(
        valid[DELAY_COL],
        method="pearson",
    )

    spearman = valid["temperature"].corr(
        valid[DELAY_COL],
        method="spearman",
    )

    correlation = pd.DataFrame([{
        "Valid_Observations": len(valid),
        "Pearson_Correlation": pearson,
        "Spearman_Correlation": spearman,
    }])

    print_table(
        "Temperature and Delay Correlation",
        correlation,
    )

    save_table(
        correlation,
        "temperature_delay_correlation.csv",
    )

    sampled = valid.sample(
        n=min(SCATTER_SAMPLE, len(valid)),
        random_state=RANDOM_STATE,
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.scatterplot(
        data=sampled,
        x="temperature",
        y=DELAY_COL,
        alpha=0.25,
        s=18,
        edgecolor=None,
        ax=ax,
    )

        # Restrict the displayed delay range for readability.
    # All observations remain in the statistical analysis.
    lower = valid[DELAY_COL].quantile(0.01)
    upper = valid[DELAY_COL].quantile(0.99)

    ax.set_ylim(lower, upper)

    ax.set_title(
        f"Delay vs Temperature (n = {len(sampled):,})\n"
        "Displayed range: 1st–99th delay percentiles"
    )

    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Signed delay (seconds)")

    save_figure(
        fig,
        "09_temperature_vs_delay.png",
    )

# ==============================================================
# 11. Main Execution
# ==============================================================

def main():
    """Execute the complete weather analysis workflow."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger.info("Starting weather condition analysis.")

    df = load_weather_data()

    dataset_overview(df)

    analyze_weather_frequency(df)

    analyze_weather_delays(df)

    analyze_rain_intensity(df)

    analyze_rush_hour_weather(df)

    analyze_daily_weather(df)

    analyze_temperature(df)

    logger.info(
        "Weather condition analysis completed successfully."
    )

    logger.info(
        "All results saved to: %s",
        OUTPUT_DIR.resolve(),
    )


if __name__ == "__main__":
    try:
        main()

    except Exception:
        logger.exception("Weather analysis failed.")
        raise SystemExit(1)
