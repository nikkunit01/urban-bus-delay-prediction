"""Bus data preprocessing and feature engineering for AMT Genoa.

Translate AVL event types, enrich with GTFS and weather data, aggregate
passenger counts, and generate model features.

Running this module writes:
    all_events_with_translation.csv
    monthly_processed_bus_data.csv

Required input files (in the working directory):
    merged_monthly_bus_data.csv
    stops.txt
    Percorsi_bus.xlsx
    genoa_weather_30min_corrected.csv

Save this module as Bus_data_cleaning_and_mapping.py so model imports
continue working without changes.
"""

import logging
from typing import Dict, Optional

import holidays

import numpy as np
import pandas as pd

# ---------------------------
# Config & Logging
# ---------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

# Column name constants used across the pipeline
TIME_COL   = "event date and time"
TARGET_COL = "Delay(sec)"
EVENT_COL  = "event type (EN)"

# ------------------------------------------------
# Translate event types from Italian to English
# ------------------------------------------------
def translate_event_types(df: pd.DataFrame) -> pd.DataFrame:
    """Adds column 'event type (EN)'."""
    event_translation = {
        "Cambio cartellino": "Route setup",
        "Nuova corsa": "New trip",
        "Fermata con bus localizzato": "Stop (scheduled)",
        "Fermata con bus non localizzato": "Stop (unscheduled)",
        "Fermata fuori zona nodo": "Stop (off-route)",
        "Transito": "Pass by",
        "impostazione targhe": "Sign setup",
        "Entrata capolinea": "Arrive at terminal",
        "Uscita capolinea": "Leave terminal",
        "Uscita deposito": "Leave depot",
        "Entrata deposito": "Enter depot",
        "Perdita della localizzazione": "Lost GPS",
        "Auto localizzato": "Vehicle localized",
        "Matricola Autista": "Driver ID set",
        "Nuovo cartellino": "New route sheet",
        "Esito Fonia": "Radio communication",
        "Ingresso Riordino": "Enter reshuffle area",
        "Uscita Riordino": "Exit reshuffle area",
    }
    df[EVENT_COL] = df["event type"].map(event_translation).fillna("Unknown Event")
    return df

# ------------------------------------------------
# Order weekdays
# ------------------------------------------------
def set_day_of_week_order(df: pd.DataFrame, day_column: str = "Day_of_Week") -> pd.DataFrame:
    """Makes weekday a categorical with a fixed order (useful for OHE later)."""
    if day_column in df.columns:
        days_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        df[day_column] = pd.Categorical(df[day_column], categories=days_order, ordered=True)
    return df

# ------------------------------------------------
# Route and Stop dictionaries
# ------------------------------------------------
def create_route_dict(route_data: pd.DataFrame) -> Dict:
    """Map route ID → human-readable route name."""
    return pd.Series(route_data["DESCRIZIONE"].values, index=route_data["ID_PERCORSO"]).to_dict()

def create_stop_dict(gtfs_data: pd.DataFrame) -> Dict:
    """Map normalized GTFS stop IDs to names without mutating the input."""
    keys = gtfs_data["stop_id"].astype("string").str.strip().str.lstrip("0").replace("", "0")
    if keys.isna().any() or keys.duplicated().any():
        raise ValueError("GTFS stop IDs are missing or duplicated after normalization")
    return dict(zip(keys, gtfs_data["stop_name"]))

# ------------------------------------------------
# Add lat/lon and stop names from GTFS
# ------------------------------------------------
def add_lat_lon_and_stop_names(df: pd.DataFrame, gtfs_data: pd.DataFrame) -> pd.DataFrame:
    """Map AVL AMT Bus stop code to GTFS stop_id; preserve AVL Stop ID."""
    df = df.copy()
    gtfs = gtfs_data.copy()

    amt_codes = pd.to_numeric(df["AMT Bus stop code"], errors="coerce")
    non_integer = amt_codes.notna() & (amt_codes % 1 != 0)
    if non_integer.any():
        raise ValueError(f"Non-integer AMT Bus stop codes: {int(non_integer.sum())}")
    amt_keys = amt_codes.astype("Int64").astype("string")

    gtfs_keys = gtfs["stop_id"].astype("string").str.strip().str.lstrip("0").replace("", "0")
    if gtfs_keys.isna().any() or gtfs_keys.duplicated().any():
        raise ValueError("GTFS stop IDs are missing or duplicated after normalization")

    lat_dict = dict(zip(gtfs_keys, pd.to_numeric(gtfs["stop_lat"], errors="coerce")))
    lon_dict = dict(zip(gtfs_keys, pd.to_numeric(gtfs["stop_lon"], errors="coerce")))
    name_dict = dict(zip(gtfs_keys, gtfs["stop_name"]))

    df["Stop_Latitude"] = amt_keys.map(lat_dict)
    df["Stop_Longitude"] = amt_keys.map(lon_dict)
    df["Mapped_Stop_Name"] = amt_keys.map(name_dict)

    valid = df[["Stop_Latitude", "Stop_Longitude", "Mapped_Stop_Name"]].notna().all(axis=1)
    logging.info("AMT-code GTFS mapping: %s matched, %s unmatched", f"{int(valid.sum()):,}", f"{int((~valid).sum()):,}")
    return df.loc[valid].copy()

# ------------------------------------------------
# Map route names
# ------------------------------------------------
def map_route_names(df: pd.DataFrame, route_dict: Dict) -> pd.DataFrame:
    df["Route_Name"] = df["Path ID"].map(route_dict).fillna("Unknown Route")
    return df

# ------------------------------------------------------
# Spatial helpers (for Route_Progress + Beeline)
# ------------------------------------------------------
def _haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance (meters). Accepts numpy arrays."""
    R = 6_371_000.0
    lat1 = np.deg2rad(lat1); lon1 = np.deg2rad(lon1)
    lat2 = np.deg2rad(lat2); lon2 = np.deg2rad(lon2)
    dlat = lat2 - lat1; dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    return R * (2.0*np.arcsin(np.sqrt(a)))

def _fit_route_distance_scales(train_df: pd.DataFrame) -> Dict:
    """Fit approximate route lengths from TRAIN AVL odometer observations only.

    The odometer field is distance traveled since trip departure, in meters.
    The 99th percentile is a robust scale, not a verified full route length.
    """
    odometer_col = "Value registered by odometer from the first stop of the trip"
    params = {"progress_method": "train_route_odometer_p99", "route_distance_scales_m": {}}
    if odometer_col not in train_df.columns:
        return params
    route_key = "Route_Name" if "Route_Name" in train_df.columns else None
    odo = pd.to_numeric(train_df[odometer_col], errors="coerce")
    valid = odo.notna() & np.isfinite(odo) & (odo >= 0)
    if route_key:
        for name, group in train_df.loc[valid].assign(_odo=odo[valid]).groupby(route_key):
            scale = group["_odo"].quantile(0.99)
            if pd.notna(scale) and scale > 0:
                params["route_distance_scales_m"][str(name)] = float(scale)
    else:
        scale = odo[valid].quantile(0.99)
        if pd.notna(scale) and scale > 0:
            params["route_distance_scales_m"]["__single_route__"] = float(scale)
    return params


def _odometer_route_progress(df: pd.DataFrame, params: Dict) -> pd.Series:
    """Normalize each observed trip odometer by its TRAIN-derived route scale."""
    odometer_col = "Value registered by odometer from the first stop of the trip"
    if odometer_col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    odo = pd.to_numeric(df[odometer_col], errors="coerce")
    scales = params.get("route_distance_scales_m", {})
    if "Route_Name" in df.columns:
        denominator = df["Route_Name"].astype(str).map(scales)
    else:
        denominator = pd.Series(scales.get("__single_route__"), index=df.index)
    result = (odo / denominator).clip(lower=0, upper=1)
    return result.where(odo.ge(0) & denominator.gt(0))

# ------------------------------------------------------
# 🛠 Feature Engineering (used by models)
# ------------------------------------------------------
def feature_engineering(
    df_raw: pd.DataFrame,
    upstream_norm_cap: Optional[float] = None,
    avg_delay_lookup: Optional[pd.Series] = None,
    route_params: Optional[Dict] = None,
    is_train: bool = True,
    add_rolling: bool = True,
):
    """
    Train/test-aware feature builder. Fitted statistics are derived on TRAIN
    and reused for TEST. Leakage control also depends on the calling model
    and the availability of historical delays at prediction time.
    
    Returns:
      df_fe, upstream_norm_cap, avg_delay_lookup, route_params
    """
    df = df_raw.copy()

    # Preserve the public feature_engineering() signature for existing models.
    # Create trip boundaries from events available in THIS input subset.
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
    df["Bus_Service_Date"] = df[TIME_COL].dt.strftime("%Y-%m-%d")
    group_cols = ["Bus id number", "Block number", "Bus_Service_Date"]
    df.sort_values(group_cols + [TIME_COL], kind="mergesort", inplace=True)

    # A departure event begins a new trip. If departure events have been
    # filtered out upstream (as in some model scripts), detect substantial
    # resets of the elapsed-trip clock instead. A long inactivity gap is an
    # additional conservative boundary. A change in Trip sequence also
    # signals a new journey; none of these is a perfect trip ID.
    elapsed_col = "Time from the departure of the trip (sec)"
    elapsed = pd.to_numeric(df[elapsed_col], errors="coerce") if elapsed_col in df else pd.Series(np.nan, index=df.index)
    previous_elapsed = elapsed.groupby([df[c] for c in group_cols], dropna=False).shift(1)
    previous_time = df.groupby(group_cols, dropna=False)[TIME_COL].shift(1)
    gap_seconds = (df[TIME_COL] - previous_time).dt.total_seconds()
    is_departure = (df[EVENT_COL].eq("Leave terminal") if EVENT_COL in df else pd.Series(False, index=df.index))
    elapsed_reset = elapsed.notna() & previous_elapsed.notna() & (previous_elapsed - elapsed >= 60) & (elapsed <= 120)
    long_gap = gap_seconds > 90 * 60

    # A change in the AVL Trip sequence is an additional trip boundary.
    # Compare only within the same bus, block and service date; missing
    # sequence values are not themselves treated as changes.
    sequence_col = "Trip sequence"
    sequence = (
        pd.to_numeric(df[sequence_col], errors="coerce")
        if sequence_col in df
        else pd.Series(np.nan, index=df.index)
    )
    previous_sequence = sequence.groupby(
        [df[c] for c in group_cols], dropna=False
    ).shift(1)
    sequence_change = (
        sequence.notna()
        & previous_sequence.notna()
        & sequence.ne(previous_sequence)
    )

    is_new_trip = is_departure | elapsed_reset | long_gap | sequence_change
    df["Trip_Counter"] = is_new_trip.astype(int).groupby([df[c] for c in group_cols], dropna=False).cumsum()
    df["Bus_Trip_ID"] = (
        df["Bus id number"].astype(str) + "_" +
        df["Block number"].astype(str) + "_" +
        df["Bus_Service_Date"].astype(str) + "_" +
        df["Trip_Counter"].astype(str)
    )

    df["Upstream_Delay"] = df.groupby("Bus_Trip_ID", sort=False)[TARGET_COL].shift(1).clip(lower=0)
    if is_train:
        upstream_norm_cap = df["Upstream_Delay"].quantile(0.95)
    if upstream_norm_cap is not None and pd.notna(upstream_norm_cap) and upstream_norm_cap > 0:
        df["Upstream_Delay"] = df["Upstream_Delay"].clip(0, upstream_norm_cap) / upstream_norm_cap
    else:
        df["Upstream_Delay"] = np.nan

    # Time features
    df["Event_hour"] = df[TIME_COL].dt.hour
    df["Is_Rush_Hour"] = df["Event_hour"].isin([7, 8, 9, 16, 17, 18]).astype(int)

    # Stop history delay
    if is_train:
        avg_delay_lookup = df.groupby("Stop ID")[TARGET_COL].mean()
    df["Avg_Delay_By_Stop"] = df["Stop ID"].map(avg_delay_lookup)

    # Bus_Trip_ID was constructed above and is reused by all history features.
    df.sort_values(by=["Bus_Trip_ID", TIME_COL], kind="mergesort", inplace=True)
    # Compute lag features from previously observed delays only, not previous rows.
    # df is already sorted by Bus_Trip_ID and event timestamp.
    def _known_history(g):
        history = []
        lag1, lag2, means, stds = [], [], [], []
        for value in g[TARGET_COL]:
            lag1.append(history[-1] if len(history) >= 1 else np.nan)
            lag2.append(history[-2] if len(history) >= 2 else np.nan)
            recent = history[-3:]
            means.append(float(np.mean(recent)) if recent else np.nan)
            stds.append(float(np.std(recent, ddof=1)) if len(recent) >= 2 else np.nan)
            if pd.notna(value):
                history.append(float(value))
        g = g.copy()
        g["Lag_1_Delay"] = lag1
        g["Lag_2_Delay"] = lag2
        if add_rolling:
            g["LagMean_3"] = means
            g["LagStd_3"] = stds
        return g

    df = pd.concat(
        [_known_history(g) for _, g in df.groupby("Bus_Trip_ID", sort=False)],
        axis=0,
    ).sort_index(kind="mergesort")

    # Route progress: AVL distance traveled / train-derived route distance scale.
    # Do not use Trip sequence: it identifies journeys, not stop position.
    if is_train:
        route_params = _fit_route_distance_scales(df)
    if route_params is None:
        route_params = {}
    df["Route_Progress"] = _odometer_route_progress(df, route_params)

    # Beeline distance
    def _beeline_group(g: pd.DataFrame):
        g = g.sort_values(TIME_COL).copy()
        lat = g["Stop_Latitude"].to_numpy()
        lon = g["Stop_Longitude"].to_numpy()
        lat_prev = np.roll(lat, 1); lon_prev = np.roll(lon, 1)
        lat_prev[0] = np.nan; lon_prev[0] = np.nan
        g["Beeline_Dist_From_Prev_m"] = _haversine_m(lat, lon, lat_prev, lon_prev)
        return g

    have_coords = {"Stop_Latitude", "Stop_Longitude", TIME_COL}.issubset(df.columns)
    if have_coords:
        df = df.groupby("Bus_Trip_ID", group_keys=False).apply(_beeline_group)
    else:
        df["Beeline_Dist_From_Prev_m"] = np.nan

    # === Imputation (training-derived statistics) ===
    if is_train:
        if route_params is None:
            route_params = {}
        route_params["impute_medians"] = {
            "LagMean_3": df["LagMean_3"].median() if add_rolling else 0.0,
            "LagStd_3": df["LagStd_3"].median() if add_rolling else 0.0,
            "Route_Progress": df["Route_Progress"].median(),
            "Beeline_Dist_From_Prev_m": df["Beeline_Dist_From_Prev_m"].median(),
        }

    medians = (route_params or {}).get("impute_medians", {})

    df["Upstream_Delay"] = np.where(
        df["Trip sequence"] == 0, -1, df["Upstream_Delay"].fillna(-1)
    )
    df["Avg_Delay_By_Stop"] = df["Avg_Delay_By_Stop"].fillna(
        float(avg_delay_lookup.mean()) if hasattr(avg_delay_lookup, "mean") else 0.0
    )
    df["Lag_1_Delay"] = df["Lag_1_Delay"].fillna(-1)
    df["Lag_2_Delay"] = df["Lag_2_Delay"].fillna(-1)

    if add_rolling:
        df["LagMean_3"] = df["LagMean_3"].fillna(medians.get("LagMean_3", 0.0))
        df["LagStd_3"]  = df["LagStd_3"].fillna(medians.get("LagStd_3", 0.0))

    df["Route_Progress"] = df["Route_Progress"].fillna(medians.get("Route_Progress", 0.0))
    df["Beeline_Dist_From_Prev_m"] = df["Beeline_Dist_From_Prev_m"].fillna(
        medians.get("Beeline_Dist_From_Prev_m", 0.0)
    )

    return df, upstream_norm_cap, avg_delay_lookup, route_params

# ------------------------------------------------
# Add Italian national public holiday flag
# ------------------------------------------------
def add_holiday_flag(df: pd.DataFrame) -> pd.DataFrame:
    italy_holidays = holidays.country_holidays("IT")

    df["Is_Holiday"] = (
        df[TIME_COL].dt.date
        .map(lambda date: date in italy_holidays)
        .astype(int)
    )

    return df

# ------------------------------------------------
# Main Processing Block
# ------------------------------------------------
if __name__ == "__main__":
    # Paths (adjust as needed)
    main_file_path  = "merged_monthly_bus_data.csv"
    gtfs_file_path  = "gtfs/stops.txt"        # GTFS stops: stop_id, stop_name, stop_lat, stop_lon
    route_file_path = "Percorsi_bus.xlsx"    # Has ID_PERCORSO, DESCRIZIONE
    weather_path    = "genoa_weather_30min_corrected.csv"  # Weather file

    # -------------------------------
    # Load GTFS Stop Information
    # -------------------------------
    try:
        gtfs_data = pd.read_csv(gtfs_file_path)
        _ = create_stop_dict(gtfs_data)  # not used directly below, but validates file
        logging.info(f"Loaded GTFS stops: {len(gtfs_data):,}")
    except FileNotFoundError:
        logging.error(f"GTFS file '{gtfs_file_path}' not found.")
        gtfs_data = pd.DataFrame()

    # -------------------------------
    # Load Custom Route Names
    # -------------------------------
    try:
        route_data = pd.read_excel(route_file_path)
        route_dict = create_route_dict(route_data)
        logging.info(f"Loaded route dictionary: {len(route_dict):,} entries")
    except FileNotFoundError:
        logging.error(f"Route file '{route_file_path}' not found.")
        route_dict = {}

    # -------------------------------
    # Load and Process Main Dataset
    # -------------------------------
    try:
        df = pd.read_csv(main_file_path, parse_dates=[TIME_COL], dayfirst=True)
        logging.info(f"Loaded main dataset: {len(df):,} rows")

        # Ensure datetime (and optionally align timezone before rounding!)
        df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce", dayfirst=True)
        df.sort_values(by=TIME_COL, inplace=True)

        # Translate event types
        df = translate_event_types(df)

        # Save full event dataset before any heavy filtering (for auditing)
        df.to_csv("all_events_with_translation.csv", index=False)

        # Time-based features
        df["Date"]        = df[TIME_COL].dt.date
        df["Month"]       = df[TIME_COL].dt.month
        df["Day_of_Week"] = df[TIME_COL].dt.day_name()
        df["Event_hour"]  = df[TIME_COL].dt.hour
        df = set_day_of_week_order(df)
        df = add_holiday_flag(df)

        # -------------------------------
        # Weather Enrichment
        # -------------------------------
        # Historical weather observations from Open-Meteo.
        # Wind speed is measured in m/s.
        # Is_Windy = 1 when wind speed >= 5.5 m/s
        # (Beaufort force 4 or higher).

        weather_df = pd.read_csv(weather_path)

        expected_cols = [
            "time",
            "precipitation",
            "temperature",
            "Is_Windy",
            "Is_Raining",
            "Is_Foggy",
        ]

        # Validate required weather columns.
        missing_cols = [
            col for col in expected_cols
            if col not in weather_df.columns
        ]

        if missing_cols:
            raise ValueError(
                f"Missing weather columns: {missing_cols}"
            )

        weather_df = weather_df[expected_cols].copy()

        # Validate weather timestamps.
        weather_df["time"] = pd.to_datetime(
            weather_df["time"],
            errors="coerce",
        )

        if weather_df["time"].isna().any():
            raise ValueError(
                "Invalid timestamps in weather dataset."
            )

        if weather_df["time"].duplicated().any():
            raise ValueError(
                "Duplicate timestamps in weather dataset."
            )

        # Validate continuous weather variables.
        for col in ["precipitation", "temperature"]:
            weather_df[col] = pd.to_numeric(
                weather_df[col],
                errors="coerce",
            ).replace([np.inf, -np.inf], np.nan)

        weather_df.loc[
            weather_df["precipitation"] < 0,
            "precipitation",
        ] = np.nan

        # Validate binary weather indicators.
        weather_flags = [
            "Is_Windy",
            "Is_Raining",
            "Is_Foggy",
        ]

        for col in weather_flags:
            values = pd.to_numeric(
                weather_df[col],
                errors="coerce",
            )

            weather_df[col] = (
                values.where(values.isin([0, 1]))
                .astype("Int64")
            )

        logging.info(
            "Loaded corrected weather dataset: %s observations",
            f"{len(weather_df):,}",
        )

        # Match AVL events to the nearest 30-minute
        # historical weather observation.
        # This is retrospective weather enrichment,
        # not a real-time weather forecasting procedure.
        df["rounded_time"] = df[TIME_COL].dt.round("30min")

        rows_before_merge = len(df)

        df = pd.merge(
            df,
            weather_df,
            how="left",
            left_on="rounded_time",
            right_on="time",
            validate="many_to_one",
            indicator="_weather_merge",
        )

        # Verify that weather enrichment preserves AVL rows.
        if len(df) != rows_before_merge:
            raise RuntimeError(
                "Weather merge changed the number of AVL rows."
            )

        matched = int(
            df["_weather_merge"].eq("both").sum()
        )

        unmatched = len(df) - matched

        logging.info(
            "Weather merge: %s matched, %s unmatched (%.2f%% coverage)",
            f"{matched:,}",
            f"{unmatched:,}",
            100 * matched / len(df) if len(df) else 0,
        )

        df.drop(
            columns=[
                "rounded_time",
                "time",
                "_weather_merge",
            ],
            inplace=True,
        )

        # Preserve missing weather measurements.
        # Do not interpret unknown weather as dry or calm.
        weather_columns = expected_cols[1:]

        logging.info(
            "Weather missing values after merge:\n%s",
            df[weather_columns].isna().sum().to_string(),
        )

        # Report weather frequencies across matched AVL events.
        for col in weather_flags:
            valid = df[col].dropna()

            logging.info(
                "%s: %s positive observations (%.2f%%)",
                col,
                f"{int(valid.eq(1).sum()):,}",
                100 * valid.mean() if len(valid) else float("nan"),
            )

        # -------------------------------
        # Passenger Counts (sum doors)
        # -------------------------------
        board_cols = [
            "Passengers got on from door 1", "Passengers got on from door 2",
            "Passengers got on from door 3", "Passengers got on from door 4",
        ]
        alight_cols = [
            "Passengers got off from door 1", "Passengers got off from door 2",
            "Passengers got off from door 3", "Passengers got off from door 4",
        ]
        for col in (board_cols + alight_cols):
            if col not in df.columns:
                df[col] = np.nan
        df[board_cols + alight_cols] = df[board_cols + alight_cols].apply(pd.to_numeric, errors="coerce")
        df["Total_Boardings"]  = df[board_cols].sum(axis=1, min_count=1)
        df["Total_Alightings"] = df[alight_cols].sum(axis=1, min_count=1)
        df["Total_Passengers"] = df["Total_Boardings"] + df["Total_Alightings"]

        # -------------------------------
        # Enrich with Stops & Routes
        # -------------------------------
        if not gtfs_data.empty:
            df = add_lat_lon_and_stop_names(df, gtfs_data)
        if route_dict:
            df = map_route_names(df, route_dict)

        # -------------------------------
        # Canonical seconds fields for models
        # -------------------------------
        if "Delay(sec)" in df.columns:
            df["Delay(sec)"] = pd.to_numeric(df["Delay(sec)"], errors="coerce")

        for col in ["Time from the departure of the trip (sec)", "Time from the last stop (sec)"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        logging.info(
            "Non-null counts — Delay(sec): %s | depart(sec): %s | last_stop(sec): %s",
            df["Delay(sec)"].notna().sum(),
            df.get("Time from the departure of the trip (sec)", pd.Series(dtype=float)).notna().sum(),
            df.get("Time from the last stop (sec)", pd.Series(dtype=float)).notna().sum(),
        )

        # -------------------------------
        # Drop redundant minute/raw columns
        # -------------------------------
        columns_to_drop = [
            "ID timetable version", "ID network version",
            "Delay", "Time since the departure of the trip",
            "Time since the last stop made",
            "Delay in minutes. If negative it is advance time",
            "Time from the departure of the trip (min)",
            "Time from the last stop (min)",
        ]
        df.drop(columns=columns_to_drop, inplace=True, errors="ignore")

        # -------------------------------
        # Save Final Processed Dataset
        # -------------------------------
        output_path = "monthly_processed_bus_data.csv"
        df.to_csv(output_path, index=False)
        logging.info(f"Saved cleaned dataset to {output_path} (rows: {len(df):,}).")

    except FileNotFoundError:
        logging.error(f"Main dataset file '{main_file_path}' not found.")
