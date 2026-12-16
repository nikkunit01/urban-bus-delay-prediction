"""
Network-Wide Spatial Analysis
=============================

AMT Genoa Bus Delay Prediction Project

Visualizes the spatial distribution of:
    1. Average delay per bus stop.
    2. Recorded passenger movements per bus stop.

Methodology
-----------
- Bus stops are identified using AMT bus stop codes.
- Delay statistics use scheduled and unscheduled stop events.
- Negative delays are clipped to zero.
- Missing delay measurements remain missing.
- Passenger movements represent boardings plus alightings.
- Geographic coordinates are converted from EPSG:4326
  to EPSG:3857 for basemap visualization.
- Stops with insufficient delay observations are excluded
  from the delay visualization but retained in the statistics.
- Esri World Gray Canvas is used as the basemap.

The analysis is descriptive and does not modify the input dataset.
"""

# ======================================================================
# 1. IMPORTS
# ======================================================================

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import contextily as ctx

from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter


# ======================================================================
# 2. CONFIGURATION
# ======================================================================

CSV_PATH = Path("monthly_processed_bus_data.csv")
OUTPUT_DIR = Path("results/eda/maps/network")

SHOW_PLOTS = False
FIGURE_DPI = 300

ADD_BASEMAP = True
SHOW_LANDMARKS = True

BASEMAP_PROVIDER = ctx.providers.Esri.WorldGrayCanvas

# Minimum labeled observations required for the delay map.
MIN_DELAY_OBSERVATIONS = 10

# Visualization-only upper color limits.
DELAY_COLOR_QUANTILE = 0.95
PASSENGER_COLOR_QUANTILE = 0.99

STOP_COL = "AMT Bus stop code"
STOP_NAME_COL = "Mapped_Stop_Name"
LAT_COL = "Stop_Latitude"
LON_COL = "Stop_Longitude"
DELAY_COL = "Delay(sec)"
EVENT_COL = "event type (EN)"
TIME_COL = "event date and time"

STOP_EVENTS = {
    "Stop (scheduled)",
    "Stop (unscheduled)",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 17,
    "axes.labelsize": 12,
    "figure.facecolor": "white",
})


# ======================================================================
# 3. LOAD AND PREPARE DATA
# ======================================================================

def load_network_data():
    """Load and validate the columns required for spatial analysis."""

    logging.info("Loading dataset for network spatial analysis...")

    required_columns = [
        STOP_COL,
        STOP_NAME_COL,
        LAT_COL,
        LON_COL,
        DELAY_COL,
        EVENT_COL,
        TIME_COL,
        "Total_Boardings",
        "Total_Alightings",
    ]

    df = pd.read_csv(
        CSV_PATH,
        usecols=required_columns,
        dtype={
            STOP_COL: "string",
            STOP_NAME_COL: "string",
        },
        low_memory=False,
    )

    total_events = len(df)

    logging.info(
        "Dataset loaded: %s events.",
        f"{total_events:,}",
    )

    # --------------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------------

    numeric_columns = [
        LAT_COL,
        LON_COL,
        DELAY_COL,
        "Total_Boardings",
        "Total_Alightings",
    ]

    for col in numeric_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        ).replace(
            [np.inf, -np.inf],
            np.nan,
        )

    df[TIME_COL] = pd.to_datetime(
        df[TIME_COL],
        errors="coerce",
    )

    df[STOP_COL] = df[STOP_COL].str.strip()

    df[STOP_COL] = df[STOP_COL].replace(
        "",
        pd.NA,
    )

    # --------------------------------------------------------------
    # Delay preparation
    # --------------------------------------------------------------

    df[DELAY_COL] = df[DELAY_COL].clip(lower=0)

    df["Is_Eligible_Stop"] = df[EVENT_COL].isin(
        STOP_EVENTS
    )

    df["Stop_Delay"] = df[DELAY_COL].where(
        df["Is_Eligible_Stop"]
        & df[TIME_COL].notna()
    )

    # --------------------------------------------------------------
    # Passenger movements
    # --------------------------------------------------------------

    for col in ["Total_Boardings", "Total_Alightings"]:

        df[col] = df[col].where(
            df[col] >= 0
        )

    df["Has_Passenger_Data"] = (
        df["Total_Boardings"].notna()
        | df["Total_Alightings"].notna()
    )

    df["Passenger_Movements"] = (
        df["Total_Boardings"].fillna(0)
        + df["Total_Alightings"].fillna(0)
    )

    # --------------------------------------------------------------
    # Geographic validation
    # --------------------------------------------------------------

    valid_coordinates = (
        df[LAT_COL].between(-90, 90)
        & df[LON_COL].between(-180, 180)
        & ~(
            df[LAT_COL].eq(0)
            & df[LON_COL].eq(0)
        )
    )

    valid_stop_codes = df[STOP_COL].notna()

    valid_spatial = (
        valid_coordinates
        & valid_stop_codes
    )

    spatial_df = df.loc[
        valid_spatial
    ].copy()

    logging.info(
        "Events with valid spatial information: %s",
        f"{len(spatial_df):,}",
    )

    logging.info(
        "Events excluded from spatial analysis: %s",
        f"{total_events - len(spatial_df):,}",
    )

    if spatial_df.empty:
        raise ValueError(
            "No events with valid stop codes and coordinates."
        )

    overview = pd.DataFrame({
        "Metric": [
            "Total dataset events",
            "Events with valid spatial information",
            "Events excluded from spatial analysis",
            "Events with missing or invalid coordinates",
            "Events with missing stop code",
            "Unique mapped stop codes",
            "Network labeled stop events",
            "Spatially mapped labeled stop events",
            "Total recorded passenger movements",
            "Spatially mapped passenger movements",
        ],
        "Value": [
            total_events,
            len(spatial_df),
            total_events - len(spatial_df),
            (~valid_coordinates).sum(),
            (~valid_stop_codes).sum(),
            spatial_df[STOP_COL].nunique(),
            df["Stop_Delay"].count(),
            spatial_df["Stop_Delay"].count(),
            df["Passenger_Movements"].sum(),
            spatial_df["Passenger_Movements"].sum(),
        ],
    })

    return spatial_df, overview


# ======================================================================
# 4. STOP-LEVEL SPATIAL AGGREGATION
# ======================================================================

def aggregate_stop_statistics(df):
    """Aggregate spatial and operational measurements by AMT stop code."""

    logging.info("Aggregating network stop statistics...")

    # --------------------------------------------------------------
    # Representative stop name and coordinates
    # --------------------------------------------------------------
    # Use the most frequently observed coordinate pair per stop code
    # rather than averaging potentially inconsistent coordinates.

    locations = (
        df.groupby(
            [STOP_COL, LAT_COL, LON_COL],
            as_index=False,
        )
        .size()
        .sort_values(
            ["size", LAT_COL, LON_COL],
            ascending=[False, True, True],
        )
        .drop_duplicates(STOP_COL)
        .drop(columns="size")
    )

    stop_names = (
        df.dropna(subset=[STOP_NAME_COL])
        .groupby(
            [STOP_COL, STOP_NAME_COL],
            as_index=False,
        )
        .size()
        .sort_values(
            ["size", STOP_NAME_COL],
            ascending=[False, True],
        )
        .drop_duplicates(STOP_COL)
        .drop(columns="size")
    )

    # --------------------------------------------------------------
    # Stop statistics
    # --------------------------------------------------------------

    stop_stats = df.groupby(
        STOP_COL,
        as_index=False,
    ).agg(

        Total_Events=(
            STOP_COL,
            "size",
        ),

        Eligible_Stop_Events=(
            "Is_Eligible_Stop",
            "sum",
        ),

        Labeled_Stop_Events=(
            "Stop_Delay",
            "count",
        ),

        Avg_Delay=(
            "Stop_Delay",
            "mean",
        ),

        Median_Delay=(
            "Stop_Delay",
            "median",
        ),

        P90_Delay=(
            "Stop_Delay",
            lambda x: x.quantile(0.90),
        ),

        P95_Delay=(
            "Stop_Delay",
            lambda x: x.quantile(0.95),
        ),

        Total_Boardings=(
            "Total_Boardings",
            "sum",
        ),

        Total_Alightings=(
            "Total_Alightings",
            "sum",
        ),

        Total_Passenger_Movements=(
            "Passenger_Movements",
            "sum",
        ),

        Events_With_Passenger_Data=(
            "Has_Passenger_Data",
            "sum",
        ),

    )

    stop_stats = stop_stats.merge(
        locations,
        on=STOP_COL,
        how="left",
        validate="one_to_one",
    )

    stop_stats = stop_stats.merge(
        stop_names,
        on=STOP_COL,
        how="left",
        validate="one_to_one",
    )

    stop_stats[STOP_NAME_COL] = (
        stop_stats[STOP_NAME_COL]
        .fillna("Unknown Stop")
    )

    # --------------------------------------------------------------
    # Measurement coverage
    # --------------------------------------------------------------

    stop_stats["Delay_Coverage_Pct"] = (
        stop_stats["Labeled_Stop_Events"]
        / stop_stats["Eligible_Stop_Events"].replace(
            0,
            np.nan,
        )
        * 100
    )

    stop_stats["Passenger_Data_Coverage_Pct"] = (
        stop_stats["Events_With_Passenger_Data"]
        / stop_stats["Total_Events"]
        * 100
    )

    stop_stats["Eligible_For_Delay_Map"] = (
        stop_stats["Labeled_Stop_Events"]
        >= MIN_DELAY_OBSERVATIONS
    )

    stop_stats["Eligible_For_Passenger_Map"] = (
        stop_stats["Events_With_Passenger_Data"] > 0
    )

    stop_stats = stop_stats.sort_values(
        "Total_Events",
        ascending=False,
    ).reset_index(drop=True)

    logging.info(
        "Unique spatially mapped stops: %s",
        f"{len(stop_stats):,}",
    )

    logging.info(
        "Stops eligible for delay visualization: %s",
        f"{stop_stats['Eligible_For_Delay_Map'].sum():,}",
    )

    logging.info(
        "Stops eligible for passenger visualization: %s",
        f"{stop_stats['Eligible_For_Passenger_Map'].sum():,}",
    )

    return stop_stats


# ======================================================================
# 5. GEOGRAPHIC DATA PREPARATION
# ======================================================================

def create_geodataframe(stop_stats):
    """Convert geographic coordinates to Web Mercator."""

    gdf = gpd.GeoDataFrame(
        stop_stats.copy(),
        geometry=gpd.points_from_xy(
            stop_stats[LON_COL],
            stop_stats[LAT_COL],
        ),
        crs="EPSG:4326",
    )

    return gdf.to_crs(epsg=3857)


def add_landmarks(ax, gdf):
    """Highlight airport and university-related bus stops."""

    if not SHOW_LANDMARKS:
        return

    airport_mask = gdf[STOP_NAME_COL].str.contains(
        "AEROPORTO/ARRIVI",
        case=False,
        na=False,
        regex=False,
    )

    university_mask = gdf[STOP_NAME_COL].str.contains(
        "UNIVERSIT",
        case=False,
        na=False,
        regex=False,
    )

    landmarks = gdf.loc[
        airport_mask | university_mask
    ].copy()

    if landmarks.empty:

        logging.warning(
            "No airport or university landmarks found."
        )

        return

    landmarks.plot(
        ax=ax,
        color="#D62728",
        marker="*",
        markersize=150,
        edgecolor="black",
        linewidth=0.6,
        zorder=5,
    )

    for row in landmarks.itertuples():

        ax.annotate(
            row.Mapped_Stop_Name,
            xy=(
                row.geometry.x,
                row.geometry.y,
            ),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            color="#222222",
            zorder=6,
            path_effects=[
                pe.withStroke(
                    linewidth=3,
                    foreground="white",
                )
            ],
        )


# ======================================================================
# 6. MAP VISUALIZATION
# ======================================================================

def plot_network_map(
    gdf,
    map_data,
    column,
    title,
    cmap,
    marker_sizes,
    color_label,
    upper_quantile,
    info_text,
    filename,
):
    """Create and export a network-wide spatial visualization."""

    if map_data.empty:

        logging.warning(
            "No valid observations for %s. Map skipped.",
            filename,
        )

        return

    map_data = map_data.copy()

    # --------------------------------------------------------------
    # Visualization-only color normalization
    # --------------------------------------------------------------

    upper_limit = map_data[column].quantile(
        upper_quantile
    )

    if not np.isfinite(upper_limit) or upper_limit <= 0:

        upper_limit = max(
            float(map_data[column].max()),
            1.0,
        )

    norm = Normalize(
        vmin=0,
        vmax=upper_limit,
        clip=True,
    )

    fig, ax = plt.subplots(
        figsize=(15, 12),
    )

    ax.set_facecolor("#F2F2F2")

    # --------------------------------------------------------------
    # Plot all mapped stops as background context
    # --------------------------------------------------------------

    gdf.plot(
        ax=ax,
        color="#B0B0B0",
        markersize=8,
        alpha=0.5,
        linewidth=0,
        zorder=2,
    )

    # --------------------------------------------------------------
    # Plot metric values
    # --------------------------------------------------------------

    map_data.plot(
        ax=ax,
        column=column,
        cmap=cmap,
        norm=norm,
        markersize=marker_sizes,
        alpha=0.85,
        edgecolor="#333333",
        linewidth=0.25,
        zorder=3,
    )

    # --------------------------------------------------------------
    # Map extent
    # --------------------------------------------------------------

    minx, miny, maxx, maxy = gdf.total_bounds

    pad_x = max(
        (maxx - minx) * 0.05,
        100,
    )

    pad_y = max(
        (maxy - miny) * 0.05,
        100,
    )

    ax.set_xlim(
        minx - pad_x,
        maxx + pad_x,
    )

    ax.set_ylim(
        miny - pad_y,
        maxy + pad_y,
    )

    # --------------------------------------------------------------
    # Esri World Gray Canvas basemap
    # --------------------------------------------------------------

    if ADD_BASEMAP:

        try:

            logging.info(
                "Loading Esri World Gray Canvas basemap..."
            )

            ctx.add_basemap(
                ax,
                source=BASEMAP_PROVIDER,
                reset_extent=True,
                zorder=0,
            )

        except Exception as exc:

            logging.warning(
                "Basemap could not be loaded: %s. "
                "Saving map without background tiles.",
                exc,
            )

    # --------------------------------------------------------------
    # Landmarks
    # --------------------------------------------------------------

    add_landmarks(
        ax,
        gdf,
    )

    # --------------------------------------------------------------
    # Colorbar
    # --------------------------------------------------------------

    scalar_map = plt.cm.ScalarMappable(
        cmap=cmap,
        norm=norm,
    )

    scalar_map.set_array([])

    has_values_above_limit = (
        map_data[column] > upper_limit
    ).any()

    colorbar = fig.colorbar(
        scalar_map,
        ax=ax,
        fraction=0.035,
        pad=0.02,
        shrink=0.75,
        extend=(
            "max"
            if has_values_above_limit
            else "neither"
        ),
    )

    colorbar.set_label(
        color_label,
        fontsize=11,
    )

    colorbar.ax.yaxis.set_major_formatter(
        StrMethodFormatter("{x:,.0f}")
    )

    # --------------------------------------------------------------
    # Titles and information
    # --------------------------------------------------------------

    ax.set_title(
        title,
        fontsize=18,
        fontweight="bold",
        pad=15,
    )

    ax.axis("off")

    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#B0B0B0",
            markeredgecolor="none",
            markersize=6,
            label="Mapped stop",
        ),
    ]

    if SHOW_LANDMARKS:

        legend_elements.append(
            Line2D(
                [0],
                [0],
                marker="*",
                color="none",
                markerfacecolor="#D62728",
                markeredgecolor="black",
                markersize=12,
                label="Landmark-related stop",
            )
        )

    ax.legend(
        handles=legend_elements,
        loc="upper right",
        fontsize=9,
        framealpha=0.95,
    )

    ax.text(
        0.02,
        0.02,
        info_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="bottom",
        bbox={
            "boxstyle": "round,pad=0.6",
            "facecolor": "white",
            "edgecolor": "#999999",
            "alpha": 0.95,
        },
        zorder=10,
    )

    # --------------------------------------------------------------
    # Export
    # --------------------------------------------------------------

    output_path = OUTPUT_DIR / filename

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    logging.info(
        "Saved map: %s",
        output_path,
    )

    if SHOW_PLOTS:
        plt.show()

    plt.close(fig)


# ======================================================================
# 7. MAIN EXECUTION
# ======================================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 90)
    print("AMT GENOA - NETWORK SPATIAL ANALYSIS")
    print("=" * 90)

    # --------------------------------------------------------------
    # Load and aggregate
    # --------------------------------------------------------------

    df, overview = load_network_data()

    stop_stats = aggregate_stop_statistics(
        df
    )

    gdf = create_geodataframe(
        stop_stats
    )

    # --------------------------------------------------------------
    # Network summary
    # --------------------------------------------------------------

    total_stops = len(stop_stats)

    # Event-weighted mean, not the mean of stop-level means.
    avg_delay = df["Stop_Delay"].mean()

    median_delay = df["Stop_Delay"].median()

    total_movements = df[
        "Passenger_Movements"
    ].sum()

    labeled_events = df[
        "Stop_Delay"
    ].count()

    period_start = df[TIME_COL].min()
    period_end = df[TIME_COL].max()

    if pd.notna(period_start) and pd.notna(period_end):

        period = (
            f"{period_start:%d %b %Y} - "
            f"{period_end:%d %b %Y}"
        )

    else:

        period = "September - October 2023"

    # --------------------------------------------------------------
    # Map 1: Average delay per stop
    # --------------------------------------------------------------

    delay_map = gdf.loc[
        gdf["Eligible_For_Delay_Map"]
        & gdf["Avg_Delay"].notna()
    ].copy()

    delay_info = (
        "Country: Italy\n"
        "City: Genoa\n"
        "Transit operator: AMT\n"
        f"Period: {period}\n"
        f"Mapped stops: {total_stops:,}\n"
        f"Stops displayed: {len(delay_map):,}\n"
        f"Mapped-event mean delay: {avg_delay:.1f} sec\n"
        f"Minimum labels per stop: {MIN_DELAY_OBSERVATIONS}\n"
        "Delay scope: scheduled/unscheduled stops\n"
        "Color scale capped at stop-level P95"
    )

    plot_network_map(
        gdf=gdf,
        map_data=delay_map,
        column="Avg_Delay",
        title="Average Bus Delay per Stop - Genoa",
        cmap="YlOrRd",
        marker_sizes=32,
        color_label="Average delay (seconds)",
        upper_quantile=DELAY_COLOR_QUANTILE,
        info_text=delay_info,
        filename="01_network_average_delay.png",
    )

    # --------------------------------------------------------------
    # Map 2: Recorded passenger movements
    # --------------------------------------------------------------

    passenger_map = gdf.loc[
        gdf["Eligible_For_Passenger_Map"]
    ].copy()

    if not passenger_map.empty:

        # Square-root scaling compresses extreme marker sizes
        # while keeping smaller stops visible.

        passenger_values = passenger_map[
            "Total_Passenger_Movements"
        ]

        size_cap = max(
            float(passenger_values.quantile(0.99)),
            1.0,
        )

        marker_sizes = (
            12
            + 168 * np.sqrt(
                passenger_values.clip(
                    upper=size_cap
                ) / size_cap
            )
        )

        # Draw larger markers first so smaller ones remain visible.
        passenger_map["Marker_Size"] = marker_sizes

        passenger_map = passenger_map.sort_values(
            "Marker_Size",
            ascending=False,
        )

        passenger_info = (
            "Country: Italy\n"
            "City: Genoa\n"
            "Transit operator: AMT\n"
            f"Period: {period}\n"
            f"Mapped stops: {total_stops:,}\n"
            f"Stops displayed: {len(passenger_map):,}\n"
            f"Recorded movements: {total_movements:,.0f}\n"
            "Movements = boardings + alightings\n"
            "Marker sizes: square-root scaled\n"
            "Color and size capped at stop-level P99"
        )

        plot_network_map(
            gdf=gdf,
            map_data=passenger_map,
            column="Total_Passenger_Movements",
            title="Recorded Passenger Movements per Stop - Genoa",
            cmap="viridis",
            marker_sizes=passenger_map["Marker_Size"],
            color_label="Recorded passenger movements",
            upper_quantile=PASSENGER_COLOR_QUANTILE,
            info_text=passenger_info,
            filename="02_network_passenger_movements.png",
        )

    else:

        logging.warning(
            "No stops with passenger measurements."
        )

    # --------------------------------------------------------------
    # Summary tables
    # --------------------------------------------------------------

    spatial_summary = pd.DataFrame({
        "Metric": [
            "Unique mapped stops",
            "Stops eligible for delay map",
            "Stops excluded from delay map",
            "Stops eligible for passenger map",
            "Mapped labeled stop events",
            "Mean mapped stop-event delay (sec)",
            "Median mapped stop-event delay (sec)",
            "Mapped passenger movements",
            "Minimum delay observations per stop",
        ],

        "Value": [
            total_stops,
            len(delay_map),
            total_stops - len(delay_map),
            len(passenger_map),
            labeled_events,
            avg_delay,
            median_delay,
            total_movements,
            MIN_DELAY_OBSERVATIONS,
        ],
    })

    # --------------------------------------------------------------
    # Highest average delay stops
    # --------------------------------------------------------------

    top_delay_stops = (
        stop_stats.loc[
            stop_stats["Eligible_For_Delay_Map"]
        ]
        .sort_values(
            ["Avg_Delay", "Labeled_Stop_Events"],
            ascending=[False, False],
        )
        .head(20)
        .copy()
    )

    # --------------------------------------------------------------
    # Highest passenger movement stops
    # --------------------------------------------------------------

    top_passenger_stops = (
        stop_stats.loc[
            stop_stats["Eligible_For_Passenger_Map"]
        ]
        .nlargest(
            20,
            "Total_Passenger_Movements",
        )
        .copy()
    )

    # --------------------------------------------------------------
    # Export CSV files
    # --------------------------------------------------------------

    tables = {
        "dataset_overview.csv": overview,
        "network_stop_statistics.csv": stop_stats,
        "network_spatial_summary.csv": spatial_summary,
        "top_delay_stops.csv": top_delay_stops,
        "top_passenger_stops.csv": top_passenger_stops,
    }

    for filename, table in tables.items():

        output_path = OUTPUT_DIR / filename

        table.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig",
        )

        logging.info(
            "Saved table: %s",
            output_path,
        )

    # --------------------------------------------------------------
    # Terminal output
    # --------------------------------------------------------------

    with pd.option_context(
        "display.max_columns", None,
        "display.width", 220,
        "display.max_colwidth", None,
        "display.float_format", "{:,.2f}".format,
    ):

        print("\n=== DATASET OVERVIEW ===\n")

        print(
            overview.to_string(
                index=False
            )
        )

        print("\n=== NETWORK SPATIAL SUMMARY ===\n")

        print(
            spatial_summary.to_string(
                index=False
            )
        )

        print("\n=== TOP 20 STOPS BY AVERAGE DELAY ===\n")

        print(
            top_delay_stops[[
                STOP_COL,
                STOP_NAME_COL,
                "Labeled_Stop_Events",
                "Avg_Delay",
                "Median_Delay",
                "P95_Delay",
            ]].to_string(index=False)
        )

        print("\n=== TOP 20 STOPS BY PASSENGER MOVEMENTS ===\n")

        print(
            top_passenger_stops[[
                STOP_COL,
                STOP_NAME_COL,
                "Total_Boardings",
                "Total_Alightings",
                "Total_Passenger_Movements",
                "Passenger_Data_Coverage_Pct",
            ]].to_string(index=False)
        )

    # --------------------------------------------------------------
    # Completion
    # --------------------------------------------------------------

    print("\n" + "=" * 90)
    print("NETWORK SPATIAL ANALYSIS COMPLETED")
    print("=" * 90)

    logging.info(
        "All results saved to: %s",
        OUTPUT_DIR.resolve(),
    )

    logging.info(
        "The original processed dataset was not modified."
    )


if __name__ == "__main__":
    main()