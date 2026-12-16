
"""
Historical Weather Dataset Preparation
======================================

Project:
    Urban Bus Delay Prediction and Operational Optimization
    Using Explainable Machine Learning

Description:
    Retrieves historical weather data for Genoa, Italy, from the
    Open-Meteo Historical Weather API and prepares a 30-minute
    weather dataset for integration with AVL bus observations.

Study period:
    September 15, 2023 - October 16, 2023

Methodology:
    - Temperature and wind speed: linear interpolation.
    - Precipitation: preceding-hour totals assigned to the
      corresponding hourly interval on the 30-minute grid.
    - Weather codes: categorical forward assignment.
    - Windy conditions: wind speed greater than 8 m/s.
    - Rainy conditions: positive precipitation.
    - Foggy conditions: WMO weather codes 45 or 48.
    - Missing weather measurements remain missing.

Notes:
    The 30-minute dataset contains derived weather estimates,
    not independently measured half-hourly observations.

    Precipitation represents an hourly context variable and
    must not be summed across the 30-minute records.

    Historical reanalysis data are suitable for retrospective
    analysis but do not establish real-time weather availability.

Data source:
    https://open-meteo.com/en/docs/historical-weather-api

Output:
    genoa_weather_30min_corrected.csv
"""

import logging
from pathlib import Path

import pandas as pd
import requests


# ==============================================================
# 1. Configuration
# ==============================================================

API_URL = "https://archive-api.open-meteo.com/v1/archive"

LATITUDE = 44.4056
LONGITUDE = 8.9463

START_DATE = "2023-09-15"
END_DATE = "2023-10-16"

TIMEZONE = "Europe/Rome"
RESAMPLE_FREQUENCY = "30min"

WINDY_THRESHOLD_MS = 5.5
REQUEST_TIMEOUT = 60

# Temporary filename to protect the original weather dataset.
OUTPUT_CSV = Path("genoa_weather_30min_corrected.csv")

HOURLY_VARIABLES = [
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "weather_code",
]

OUTPUT_COLUMNS = [
    "time",
    "precipitation",
    "temperature",
    "Is_Windy",
    "Is_Raining",
    "Is_Foggy",
    "Weather_Label",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


# ==============================================================
# 2. Weather Code Mapping
# ==============================================================

def map_weather_code(code):
    """Convert a WMO weather code into a descriptive label."""

    if pd.isna(code):
        return pd.NA

    if code == 0:
        return "Clear"

    if code in [1, 2]:
        return "Partly Cloudy"

    if code == 3:
        return "Overcast"

    if code in [45, 48]:
        return "Foggy"

    if code in [51, 53, 55, 56, 57]:
        return "Drizzle"

    if code in [61, 63, 65, 66, 67]:
        return "Rainy"

    if code in [71, 73, 75, 77, 85, 86]:
        return "Snowy"

    if code in [80, 81, 82]:
        return "Showers"

    if code == 95:
        return "Thunderstorm"

    if code in [96, 99]:
        return "Thunderstorm + Hail"

    return "Unknown"


# ==============================================================
# 3. Historical Weather Retrieval
# ==============================================================

def fetch_open_meteo(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    timezone: str,
) -> pd.DataFrame:
    """Retrieve and validate hourly historical weather data."""

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "timezone": timezone,
        "hourly": ",".join(HOURLY_VARIABLES),
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
    }

    logger.info("Requesting historical weather data from Open-Meteo...")

    response = requests.get(
        API_URL,
        params=params,
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()
    data = response.json()

    if "hourly" not in data:
        raise ValueError("API response does not contain hourly data.")

    hourly = data["hourly"]
    required_columns = ["time"] + HOURLY_VARIABLES

    missing_columns = [
        col for col in required_columns
        if col not in hourly
    ]

    if missing_columns:
        raise ValueError(
            f"Missing API response variables: {missing_columns}"
        )

    # Validate units before applying weather thresholds.
    units = data.get("hourly_units", {})

    expected_units = {
        "temperature_2m": "°C",
        "precipitation": "mm",
        "wind_speed_10m": "m/s",
    }

    for variable, expected in expected_units.items():
        actual = units.get(variable)

        if actual != expected:
            raise ValueError(
                f"Unexpected unit for {variable}: "
                f"{actual!r}; expected {expected!r}."
            )

    df = pd.DataFrame(hourly)

    if df.empty:
        raise ValueError("The API returned an empty weather dataset.")

    logger.info("Retrieved %s hourly observations.", f"{len(df):,}")
    logger.info("Weather units: %s", units)
    logger.info("API timezone: %s", data.get("timezone"))

    return df


# ==============================================================
# 4. Hourly Weather Preparation
# ==============================================================

def prepare_hourly_weather(
    df_hourly: pd.DataFrame,
) -> pd.DataFrame:
    """Validate timestamps and convert weather variables to numeric."""

    df = df_hourly.copy()

    df["time"] = pd.to_datetime(
        df["time"],
        errors="coerce",
    )

    if df["time"].isna().any():
        raise ValueError("Invalid weather timestamps detected.")

    if df["time"].duplicated().any():
        raise ValueError("Duplicate weather timestamps detected.")

    for col in HOURLY_VARIABLES:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    # Negative precipitation and wind speeds are invalid.
    for col in ["precipitation", "wind_speed_10m"]:
        invalid = df[col] < 0

        if invalid.any():
            logger.warning(
                "%s invalid negative values found in %s.",
                f"{invalid.sum():,}",
                col,
            )

            df.loc[invalid, col] = float("nan")

    df = df.set_index("time").sort_index()

    # Explicitly represent missing hourly timestamps.
    hourly_index = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq="h",
        name="time",
    )

    df = df.reindex(hourly_index)

    logger.info(
        "Hourly weather missing values:\n%s",
        df.isna().sum().to_string(),
    )

    return df


# ==============================================================
# 5. Weather Resampling and Feature Engineering
# ==============================================================

def build_30min_weather(
    df_hourly: pd.DataFrame,
) -> pd.DataFrame:
    """Construct a 30-minute weather dataset from hourly data."""

    df = prepare_hourly_weather(df_hourly)

    time_index = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq=RESAMPLE_FREQUENCY,
        name="time",
    )

    df_30 = pd.DataFrame(index=time_index)

    # ----------------------------------------------------------
    # Continuous weather variables
    # ----------------------------------------------------------
    # Estimate intermediate values only when both surrounding
    # hourly measurements are available.
    for col in ["temperature_2m", "wind_speed_10m"]:
        values = df[col].reindex(time_index)

        interpolated = values.interpolate(
            method="time",
            limit_area="inside",
        )

        previous = df[col].reindex(
            time_index.floor("h")
        ).to_numpy()

        following = df[col].reindex(
            time_index.ceil("h")
        ).to_numpy()

        valid_endpoints = (
            pd.notna(previous) & pd.notna(following)
        )

        df_30[col] = interpolated.where(valid_endpoints)

    # ----------------------------------------------------------
    # Precipitation
    # ----------------------------------------------------------
    # Open-Meteo precipitation is accumulated over the
    # preceding hour. Assign that hourly context to the
    # corresponding half-hour timestamp without interpolation.
    precipitation_hours = time_index.ceil("h")

    df_30["precipitation"] = (
        df["precipitation"]
        .reindex(precipitation_hours)
        .to_numpy()
    )

    # ----------------------------------------------------------
    # Categorical weather codes
    # ----------------------------------------------------------
    # Retain the latest hourly code rather than interpolating
    # numerical values between unrelated weather categories.
    weather_hours = time_index.floor("h")

    df_30["weather_code"] = (
        df["weather_code"]
        .reindex(weather_hours)
        .to_numpy()
    )

    df_30["Weather_Label"] = (
        df_30["weather_code"].map(map_weather_code)
    )

    # ----------------------------------------------------------
    # Binary weather indicators
    # ----------------------------------------------------------
    # Preserve missing observations using nullable integers.
    df_30["Is_Windy"] = (
        df_30["wind_speed_10m"]
        .gt(WINDY_THRESHOLD_MS)
        .astype("Int64")
        .where(df_30["wind_speed_10m"].notna())
    )

    df_30["Is_Raining"] = (
        df_30["precipitation"]
        .gt(0)
        .astype("Int64")
        .where(df_30["precipitation"].notna())
    )

    df_30["Is_Foggy"] = (
        df_30["weather_code"]
        .isin([45, 48])
        .astype("Int64")
        .where(df_30["weather_code"].notna())
    )

    df_30 = df_30.rename(
        columns={"temperature_2m": "temperature"}
    )

    return df_30.reset_index()[OUTPUT_COLUMNS]


# ==============================================================
# 6. Dataset Validation and Summary
# ==============================================================

def validate_weather_dataset(df: pd.DataFrame) -> None:
    """Validate the generated dataset and report weather statistics."""

    if df.empty:
        raise ValueError("Generated weather dataset is empty.")

    if df["time"].duplicated().any():
        raise ValueError("Duplicate timestamps in output dataset.")

    if not df["time"].is_monotonic_increasing:
        raise ValueError("Output timestamps are not chronological.")

    intervals = df["time"].diff().dropna()

    if not intervals.eq(pd.Timedelta(minutes=30)).all():
        raise ValueError("Inconsistent 30-minute intervals detected.")

    for col in ["Is_Windy", "Is_Raining", "Is_Foggy"]:
        if not df[col].dropna().isin([0, 1]).all():
            raise ValueError(f"Invalid binary values in {col}.")

    print("\n=== Weather Dataset Overview ===")
    print(f"Total observations: {len(df):,}")
    print(f"Start timestamp:    {df['time'].min()}")
    print(f"End timestamp:      {df['time'].max()}")

    print("\n=== Weather Flag Frequency ===")

    for col in ["Is_Windy", "Is_Raining", "Is_Foggy"]:
        valid = df[col].dropna()
        count = int(valid.sum())

        percentage = (
            100 * count / len(valid)
            if len(valid) > 0 else float("nan")
        )

        print(
            f"{col:<15} {count:>6,} "
            f"({percentage:.2f}%)"
        )

    print("\n=== Weather Label Distribution ===")
    print(df["Weather_Label"].value_counts(dropna=False))

    print("\n=== Temperature Statistics (°C) ===")
    print(df["temperature"].describe().round(2))

    print("\n=== Precipitation Statistics ===")
    print(df["precipitation"].describe().round(2))

    print("\n=== Missing Values ===")
    print(df.isna().sum().to_string())


# ==============================================================
# 7. Main Execution
# ==============================================================

def main():
    """Retrieve, prepare, validate and export historical weather."""

    logger.info("Starting historical weather dataset preparation.")

    df_hourly = fetch_open_meteo(
        latitude=LATITUDE,
        longitude=LONGITUDE,
        start_date=START_DATE,
        end_date=END_DATE,
        timezone=TIMEZONE,
    )

    logger.info("Preparing 30-minute weather observations...")

    df_weather = build_30min_weather(df_hourly)

    validate_weather_dataset(df_weather)

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df_weather.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    logger.info(
        "Saved weather dataset: %s (%s rows).",
        OUTPUT_CSV,
        f"{len(df_weather):,}",
    )

    logger.info("Weather dataset preparation completed successfully.")


if __name__ == "__main__":
    try:
        main()

    except Exception:
        logger.exception("Weather dataset preparation failed.")
        raise SystemExit(1)
