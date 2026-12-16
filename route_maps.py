"""
Route-Level Spatial Analysis
============================

AMT Genoa Bus Delay Prediction Project

Generates geographic visualizations for the three selected
study routes, highlighting:

    - Bus stop locations.
    - Stops with the highest average delay.
    - Observed departure and arrival terminals.

Methodology
-----------
- Stops are identified using AMT bus stop codes.
- Delay statistics use scheduled and unscheduled stop events.
- Negative delays are clipped to zero.
- Missing delay measurements remain missing.
- Hotspot ranking requires a minimum number of valid observations.
- Terminals are identified using observed terminal events.
- Coordinates are projected from EPSG:4326 to EPSG:3857.
- Esri World Gray Canvas is used as the basemap.
- Legends and route information are positioned outside the map.

This analysis is descriptive and does not modify the input dataset.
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

from matplotlib.lines import Line2D


# ======================================================================
# 2. CONFIGURATION
# ======================================================================

CSV_PATH = Path("monthly_processed_bus_data.csv")
OUTPUT_DIR = Path("results/eda/maps/routes")

SHOW_PLOTS = False
FIGURE_DPI = 300

ADD_BASEMAP = True
BASEMAP_PROVIDER = ctx.providers.Esri.WorldGrayCanvas

TOP_N = 4
MIN_DELAY_OBSERVATIONS = 10

ROUTES = {
    "Route 1": "DANTE --> ROTONDA",
    "Route 2": "S.EUSEBIO --> THAON DI REVEL",
    "Route 3": "S.F. DA PAOLA --> VANNUCCI",
}

ROUTE_COL = "Route_Name"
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

DEPARTURE_EVENT = "Leave terminal"
ARRIVAL_EVENT = "Arrive at terminal"

STOP_COLOR = "#4C72B0"
HOTSPOT_COLOR = "#D62728"
START_COLOR = "#2CA02C"
END_COLOR = "#9467BD"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "white",
    "axes.titlesize": 17,
})


# ======================================================================
# 3. LOAD AND PREPARE DATA
# ======================================================================

def load_route_data():
    """Load and prepare observations for the selected study routes."""

    logging.info("Loading dataset for route spatial analysis...")

    required_columns = [
        ROUTE_COL,
        STOP_COL,
        STOP_NAME_COL,
        LAT_COL,
        LON_COL,
        DELAY_COL,
        EVENT_COL,
        TIME_COL,
    ]

    df = pd.read_csv(
        CSV_PATH,
        usecols=required_columns,
        dtype={
            STOP_COL: "string",
            STOP_NAME_COL: "string",
            ROUTE_COL: "string",
        },
        low_memory=False,
    )

    logging.info(
        "Dataset loaded: %s events.",
        f"{len(df):,}",
    )

    # Keep only the three selected routes.
    df = df.loc[
        df[ROUTE_COL].isin(ROUTES.values())
    ].copy()

    logging.info(
        "Selected route events: %s",
        f"{len(df):,}",
    )

    # Numeric conversion.
    for col in [LAT_COL, LON_COL, DELAY_COL]:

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

    df[STOP_COL] = (
        df[STOP_COL]
        .str.strip()
        .replace("", pd.NA)
    )

    df[STOP_NAME_COL] = (
        df[STOP_NAME_COL]
        .str.strip()
        .replace("", pd.NA)
    )

    # Clip negative delays without replacing missing values.
    df[DELAY_COL] = df[DELAY_COL].clip(lower=0)

    df["Is_Eligible_Stop"] = df[EVENT_COL].isin(
        STOP_EVENTS
    )

    df["Stop_Delay"] = df[DELAY_COL].where(
        df["Is_Eligible_Stop"]
        & df[TIME_COL].notna()
    )

    # Validate geographic coordinates.
    valid_spatial = (
        df[STOP_COL].notna()
        & df[LAT_COL].between(-90, 90)
        & df[LON_COL].between(-180, 180)
        & ~(
            df[LAT_COL].eq(0)
            & df[LON_COL].eq(0)
        )
    )

    excluded = (~valid_spatial).sum()

    df = df.loc[valid_spatial].copy()

    logging.info(
        "Events excluded due to invalid spatial information: %s",
        f"{excluded:,}",
    )

    logging.info(
        "Valid spatial route events: %s",
        f"{len(df):,}",
    )

    logging.info(
        "Labeled stop events: %s",
        f"{df['Stop_Delay'].count():,}",
    )

    if df.empty:
        raise ValueError(
            "No valid spatial observations for the selected routes."
        )

    return df


# ======================================================================
# 4. ROUTE STOP STATISTICS
# ======================================================================

def calculate_stop_statistics(route_df):
    """Calculate stop-level statistics for an individual route."""

    # Most frequently observed coordinate pair per stop code.
    locations = (
        route_df.groupby(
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

    # Most frequently observed name per stop code.
    stop_names = (
        route_df.dropna(subset=[STOP_NAME_COL])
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

    # Aggregate stop statistics.
    stop_stats = route_df.groupby(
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

        Std_Delay=(
            "Stop_Delay",
            "std",
        ),

        Max_Delay=(
            "Stop_Delay",
            "max",
        ),

        P90_Delay=(
            "Stop_Delay",
            lambda x: x.quantile(0.90),
        ),

        P95_Delay=(
            "Stop_Delay",
            lambda x: x.quantile(0.95),
        ),

        P99_Delay=(
            "Stop_Delay",
            lambda x: x.quantile(0.99),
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

    stop_stats["Delay_Coverage_Pct"] = (
        stop_stats["Labeled_Stop_Events"]
        / stop_stats["Eligible_Stop_Events"].replace(
            0,
            np.nan,
        )
        * 100
    )

    stop_stats["Eligible_For_Hotspot_Ranking"] = (
        stop_stats["Labeled_Stop_Events"]
        >= MIN_DELAY_OBSERVATIONS
    )

    stop_stats = stop_stats.sort_values(
        "Total_Events",
        ascending=False,
    ).reset_index(drop=True)

    return stop_stats


# ======================================================================
# 5. TERMINAL IDENTIFICATION
# ======================================================================

def identify_terminals(route_df, stop_stats):
    """
    Identify the most frequently observed departure and arrival
    terminal stop codes for the selected route.

    Missing terminal events are not replaced with inferred locations.
    """

    terminal_records = []

    terminal_event_types = {
        "Departure": {
            DEPARTURE_EVENT,
        },
        "Arrival": {
            ARRIVAL_EVENT,
            "Arrive terminal",
        },
    }

    for terminal_type, event_names in terminal_event_types.items():

        terminal_events = route_df.loc[
            route_df[EVENT_COL].isin(event_names)
        ]

        if terminal_events.empty:

            logging.warning(
                "No %s terminal events found.",
                terminal_type.lower(),
            )

            continue

        counts = (
            terminal_events.groupby(STOP_COL)
            .size()
            .reset_index(name="Terminal_Event_Count")
            .sort_values(
                ["Terminal_Event_Count", STOP_COL],
                ascending=[False, True],
            )
        )

        terminal_code = counts.iloc[0][STOP_COL]

        terminal_count = int(
            counts.iloc[0]["Terminal_Event_Count"]
        )

        terminal_share = (
            terminal_count
            / len(terminal_events)
            * 100
        )

        terminal = stop_stats.loc[
            stop_stats[STOP_COL].eq(terminal_code)
        ].copy()

        if terminal.empty:
            continue

        terminal["Terminal_Type"] = terminal_type

        terminal["Terminal_Event_Count"] = (
            terminal_count
        )

        terminal["Terminal_Event_Share_Pct"] = (
            terminal_share
        )

        terminal_records.append(terminal)

        logging.info(
            "%s terminal: %s | Events: %s | Share: %.2f%%",
            terminal_type,
            terminal.iloc[0][STOP_NAME_COL],
            f"{terminal_count:,}",
            terminal_share,
        )

    if terminal_records:

        return pd.concat(
            terminal_records,
            ignore_index=True,
        )

    return pd.DataFrame(
        columns=[
            *stop_stats.columns,
            "Terminal_Type",
            "Terminal_Event_Count",
            "Terminal_Event_Share_Pct",
        ]
    )


# ======================================================================
# 6. GEOGRAPHIC DATA PREPARATION
# ======================================================================

def create_geodataframe(data):
    """Convert stop coordinates to Web Mercator."""

    gdf = gpd.GeoDataFrame(
        data.copy(),
        geometry=gpd.points_from_xy(
            data[LON_COL],
            data[LAT_COL],
        ),
        crs="EPSG:4326",
    )

    return gdf.to_crs(epsg=3857)


# ======================================================================
# 7. ROUTE MAP VISUALIZATION
# ======================================================================

def plot_route_map(
    route_df,
    route_label,
    route_name,
    stop_stats,
    hotspots,
    terminals,
    filename,
):
    """Generate a geographic visualization of route delay hotspots."""

    gdf_all = create_geodataframe(stop_stats)
    gdf_hotspots = create_geodataframe(hotspots)
    gdf_terminals = create_geodataframe(terminals)

    # --------------------------------------------------------------
    # Figure layout
    # --------------------------------------------------------------
    # Separate axes prevent the legend and information panel
    # from covering any geographic observations.

    fig = plt.figure(
        figsize=(14, 12),
        facecolor="white",
    )

    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        height_ratios=[3.5, 1.5],
        width_ratios=[2.5, 1],
        hspace=0.08,
        wspace=0.12,
    )

    ax = fig.add_subplot(gs[0, :])
    info_ax = fig.add_subplot(gs[1, 0])
    legend_ax = fig.add_subplot(gs[1, 1])

    ax.set_facecolor("#F2F2F2")

    info_ax.axis("off")
    legend_ax.axis("off")

    # --------------------------------------------------------------
    # All observed route stops
    # --------------------------------------------------------------

    gdf_all.plot(
        ax=ax,
        marker="o",
        color=STOP_COLOR,
        edgecolor="white",
        linewidth=0.6,
        markersize=45,
        alpha=0.9,
        zorder=3,
    )

    # --------------------------------------------------------------
    # Delay hotspots
    # --------------------------------------------------------------

    if not gdf_hotspots.empty:

        gdf_hotspots.plot(
            ax=ax,
            marker="o",
            color=HOTSPOT_COLOR,
            edgecolor="black",
            linewidth=0.8,
            markersize=130,
            zorder=5,
        )

        for row in gdf_hotspots.itertuples():

            ax.annotate(
                str(row.Hotspot_Rank),
                xy=(
                    row.geometry.x,
                    row.geometry.y,
                ),
                xytext=(7, 7),
                textcoords="offset points",
                fontsize=11,
                fontweight="bold",
                color="#222222",
                zorder=8,
                path_effects=[
                    pe.withStroke(
                        linewidth=3,
                        foreground="white",
                    )
                ],
            )

    # --------------------------------------------------------------
    # Departure and arrival terminals
    # --------------------------------------------------------------

    terminal_styles = {
        "Departure": {
            "color": START_COLOR,
            "marker": "*",
            "label": "Departure terminal",
        },
        "Arrival": {
            "color": END_COLOR,
            "marker": "D",
            "label": "Arrival terminal",
        },
    }

    for terminal_type, style in terminal_styles.items():

        terminal_points = gdf_terminals.loc[
            gdf_terminals["Terminal_Type"].eq(
                terminal_type
            )
        ]

        if terminal_points.empty:
            continue

        terminal_points.plot(
            ax=ax,
            marker=style["marker"],
            color=style["color"],
            edgecolor="black",
            linewidth=0.8,
            markersize=200,
            zorder=6,
        )

        for row in terminal_points.itertuples():

            offset = (
                (8, -16)
                if terminal_type == "Departure"
                else (8, 12)
            )

            ax.annotate(
                terminal_type,
                xy=(
                    row.geometry.x,
                    row.geometry.y,
                ),
                xytext=offset,
                textcoords="offset points",
                fontsize=9,
                fontweight="bold",
                color=style["color"],
                zorder=9,
                path_effects=[
                    pe.withStroke(
                        linewidth=3,
                        foreground="white",
                    )
                ],
            )

    # --------------------------------------------------------------
    # Geographic extent
    # --------------------------------------------------------------

    minx, miny, maxx, maxy = gdf_all.total_bounds

    pad_x = max(
        (maxx - minx) * 0.15,
        150,
    )

    pad_y = max(
        (maxy - miny) * 0.15,
        150,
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
    # Map title
    # --------------------------------------------------------------

    display_route = route_name.replace(
        "-->",
        "→",
    )

    ax.set_title(
        f"{route_label}: {display_route}\n"
        "Bus Stops, Delay Hotspots and Terminals",
        fontsize=17,
        fontweight="bold",
        pad=15,
    )

    ax.axis("off")

    # --------------------------------------------------------------
    # Legend - separate panel below the map
    # --------------------------------------------------------------

    legend_elements = [

        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=STOP_COLOR,
            markeredgecolor="white",
            markersize=8,
            label="Observed route stop",
        ),

    ]

    if not gdf_hotspots.empty:

        legend_elements.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=HOTSPOT_COLOR,
                markeredgecolor="black",
                markersize=10,
                label=f"Top {len(hotspots)} delay hotspots",
            )
        )

    for terminal_type, style in terminal_styles.items():

        if terminals["Terminal_Type"].eq(
            terminal_type
        ).any():

            legend_elements.append(
                Line2D(
                    [0],
                    [0],
                    marker=style["marker"],
                    color="none",
                    markerfacecolor=style["color"],
                    markeredgecolor="black",
                    markersize=12,
                    label=style["label"],
                )
            )

    legend_ax.legend(
        handles=legend_elements,
        loc="upper left",
        title="Map Legend",
        title_fontsize=11,
        fontsize=10,
        frameon=True,
        framealpha=1.0,
        facecolor="white",
        edgecolor="#999999",
        borderpad=1.0,
        labelspacing=1.2,
    )

    # --------------------------------------------------------------
    # Route information
    # --------------------------------------------------------------

    avg_delay = route_df["Stop_Delay"].mean()
    median_delay = route_df["Stop_Delay"].median()

    labeled_stops = route_df["Stop_Delay"].count()

    eligible_stops = int(
        route_df["Is_Eligible_Stop"].sum()
    )

    coverage = (
        labeled_stops / eligible_stops * 100
        if eligible_stops > 0
        else np.nan
    )

    info_lines = [
        "Genoa, Italy | AMT",
        "Study period: Sep–Oct 2023",
        f"Unique observed stops: {len(stop_stats):,}",
        f"Labeled stop events: {labeled_stops:,}",
        f"Stop-label coverage: {coverage:.2f}%",
        f"Mean delay: {avg_delay:.1f} sec",
        f"Median delay: {median_delay:.1f} sec",
        "",
        f"Top {len(hotspots)} delay hotspots",
        f"Minimum observations: {MIN_DELAY_OBSERVATIONS}",
    ]

    for row in hotspots.itertuples():

        stop_name = row.Mapped_Stop_Name

        info_lines.append(
            f"{row.Hotspot_Rank}. "
            f"{stop_name} — "
            f"{row.Avg_Delay:.1f} sec "
            f"(n={row.Labeled_Stop_Events:,})"
        )

    if not terminals.empty:

        info_lines.append("")

        for row in terminals.itertuples():

            info_lines.append(
                f"{row.Terminal_Type}: "
                f"{row.Mapped_Stop_Name}"
            )

    # Dedicated information panel below the geographic map.
    info_ax.text(
        0.02,
        0.98,
        "\n".join(info_lines),
        transform=info_ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        horizontalalignment="left",
        linespacing=1.25,
        bbox={
            "boxstyle": "round,pad=0.6",
            "facecolor": "white",
            "edgecolor": "#999999",
            "alpha": 1.0,
        },
    )

    fig.subplots_adjust(
        left=0.05,
        right=0.95,
        top=0.91,
        bottom=0.04,
    )

    # --------------------------------------------------------------
    # Export
    # --------------------------------------------------------------

    output_path = OUTPUT_DIR / filename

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
# 8. INDIVIDUAL ROUTE ANALYSIS
# ======================================================================

def analyze_route(df, route_label, route_name, route_number):
    """Analyze and visualize one selected study route."""

    print("\n" + "=" * 90)
    print(f"{route_label.upper()} - {route_name}")
    print("=" * 90)

    route_df = df.loc[
        df[ROUTE_COL].eq(route_name)
    ].copy()

    if route_df.empty:

        logging.warning(
            "No observations found for %s.",
            route_name,
        )

        return None

    # --------------------------------------------------------------
    # Stop-level statistics
    # --------------------------------------------------------------

    stop_stats = calculate_stop_statistics(
        route_df
    )

    stop_stats.insert(
        0,
        "Route_Label",
        route_label,
    )

    stop_stats.insert(
        1,
        ROUTE_COL,
        route_name,
    )

    # --------------------------------------------------------------
    # Rank delay hotspots
    # --------------------------------------------------------------

    hotspots = (
        stop_stats.loc[
            stop_stats["Eligible_For_Hotspot_Ranking"]
        ]
        .sort_values(
            ["Avg_Delay", "Labeled_Stop_Events", STOP_COL],
            ascending=[False, False, True],
        )
        .head(TOP_N)
        .copy()
        .reset_index(drop=True)
    )

    hotspots.insert(
        2,
        "Hotspot_Rank",
        range(1, len(hotspots) + 1),
    )

    # --------------------------------------------------------------
    # Identify terminals
    # --------------------------------------------------------------

    terminals = identify_terminals(
        route_df,
        stop_stats,
    )

    # --------------------------------------------------------------
    # Print route results
    # --------------------------------------------------------------

    logging.info(
        "Total route events: %s",
        f"{len(route_df):,}",
    )

    logging.info(
        "Unique observed stops: %s",
        f"{len(stop_stats):,}",
    )

    logging.info(
        "Eligible stop events: %s",
        f"{route_df['Is_Eligible_Stop'].sum():,}",
    )

    logging.info(
        "Labeled stop events: %s",
        f"{route_df['Stop_Delay'].count():,}",
    )

    logging.info(
        "Stops eligible for hotspot ranking: %s",
        f"{stop_stats['Eligible_For_Hotspot_Ranking'].sum():,}",
    )

    with pd.option_context(
        "display.max_columns", None,
        "display.width", 200,
        "display.max_colwidth", None,
        "display.float_format", "{:,.2f}".format,
    ):

        print("\n=== DELAY HOTSPOTS ===\n")

        print(
            hotspots[[
                "Hotspot_Rank",
                STOP_COL,
                STOP_NAME_COL,
                "Labeled_Stop_Events",
                "Avg_Delay",
                "Median_Delay",
                "P95_Delay",
            ]].to_string(index=False)
        )

        print("\n=== OBSERVED TERMINALS ===\n")

        if not terminals.empty:

            print(
                terminals[[
                    "Terminal_Type",
                    STOP_COL,
                    STOP_NAME_COL,
                    "Terminal_Event_Count",
                    "Terminal_Event_Share_Pct",
                ]].to_string(index=False)
            )

        else:

            print("No terminal observations available.")

    # --------------------------------------------------------------
    # Generate route map
    # --------------------------------------------------------------

    filename = (
        f"{route_number:02d}_"
        f"route_{route_number}_delay_map.png"
    )

    plot_route_map(
        route_df=route_df,
        route_label=route_label,
        route_name=route_name,
        stop_stats=stop_stats,
        hotspots=hotspots,
        terminals=terminals,
        filename=filename,
    )

    return stop_stats, hotspots, terminals


# ======================================================================
# 9. MAIN EXECUTION
# ======================================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 90)
    print("AMT GENOA - ROUTE SPATIAL ANALYSIS")
    print("=" * 90)

    df = load_route_data()

    all_stop_stats = []
    all_hotspots = []
    all_terminals = []

    # --------------------------------------------------------------
    # Analyze all three selected routes
    # --------------------------------------------------------------

    for route_number, (route_label, route_name) in enumerate(
        ROUTES.items(),
        start=1,
    ):

        results = analyze_route(
            df=df,
            route_label=route_label,
            route_name=route_name,
            route_number=route_number,
        )

        if results is None:
            continue

        stop_stats, hotspots, terminals = results

        all_stop_stats.append(stop_stats)
        all_hotspots.append(hotspots)
        all_terminals.append(terminals)

    if not all_stop_stats:

        raise ValueError(
            "No route maps or statistics were generated."
        )

    # --------------------------------------------------------------
    # Combine and export results
    # --------------------------------------------------------------

    tables = {

        "route_stop_statistics.csv": pd.concat(
            all_stop_stats,
            ignore_index=True,
        ),

        "route_delay_hotspots.csv": pd.concat(
            all_hotspots,
            ignore_index=True,
        ),

        "route_terminals.csv": pd.concat(
            all_terminals,
            ignore_index=True,
        ),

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
    # Completion
    # --------------------------------------------------------------

    print("\n" + "=" * 90)
    print("ROUTE SPATIAL ANALYSIS COMPLETED")
    print("=" * 90)

    logging.info(
        "Routes analyzed: %s/%s",
        len(all_stop_stats),
        len(ROUTES),
    )

    logging.info(
        "Total identified hotspots: %s",
        sum(len(table) for table in all_hotspots),
    )

    logging.info(
        "All results saved to: %s",
        OUTPUT_DIR.resolve(),
    )

    logging.info(
        "The original processed dataset was not modified."
    )


if __name__ == "__main__":
    main()