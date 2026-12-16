
"""
Final model comparison for urban bus delay prediction.

Compares six models across three selected AMT Genoa bus routes
using previously generated hold-out evaluation results.

Outputs:
    - Combined model performance table
    - Per-route model rankings
    - MAE improvement over Historical Average
    - Evaluation coverage, when available
    - Grouped bar charts
    - Performance heatmaps

No models are trained by this script.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_ROOT = PROJECT_ROOT / "results" / "models"
OUTDIR = MODEL_ROOT / "comparison"

OUTDIR.mkdir(parents=True, exist_ok=True)

ROUTES = {
    1: "DANTE → ROTONDA",
    2: "S.EUSEBIO → THAON DI REVEL",
    3: "S.F. DA PAOLA → VANNUCCI",
}

MODEL_FOLDERS = {
    "HA": [
        "HA",
        "HISTORICAL_AVERAGE",
        "BASELINE",
    ],
    "Linear": [
        "LINEAR",
        "LINEAR_REGRESSION",
    ],
    "RF": [
        "RANDOM_FOREST",
        "RF",
    ],
    "XGBoost": [
        "XGBOOST",
        "XGB",
    ],
    "LSTM": [
        "LSTM",
    ],
    "Graph-GRU": [
        "GRAPH_ENHANCED_GRU",
        "GRAPH_GRU",
        "GCN_GRU",
        "GNN",
        "GRAPH-GRU",
    ],
}

MODELS = list(MODEL_FOLDERS)

ROUTE_COLORS = [
    "#4477AA",
    "#EE9944",
    "#228833",
]

METRIC_ALIASES = {
    "MAE": [
        "mae",
        "mae_sec",
        "mae_seconds",
        "test_mae",
        "test_mae_sec",
        "holdout_mae",
        "holdout_mae_sec",
        "mean_absolute_error",
    ],
    "MSE": [
        "mse",
        "mse_sec2",
        "mse_seconds2",
        "test_mse",
        "test_mse_sec2",
        "holdout_mse",
        "holdout_mse_sec2",
        "mean_squared_error",
    ],
    "RMSE": [
        "rmse",
        "rmse_sec",
        "rmse_seconds",
        "test_rmse",
        "test_rmse_sec",
        "holdout_rmse",
        "holdout_rmse_sec",
        "root_mean_squared_error",
    ],
    "R2": [
        "r2",
        "r_squared",
        "r2_score",
        "test_r2",
        "holdout_r2",
        "r²",
    ],
    "Route": [
        "route",
        "route_id",
        "route_number",
        "route_name",
        "route_label",
        "route_key",
    ],
    "Test_Samples": [
        "test_samples",
        "test_rows",
        "n_test",
        "test_size",
        "n_test_samples",
        "test_sequences",
        "test_windows",
        "test_stop_samples",
        "test_stop_rows",
        "n_test_windows",
        "n_test_sequences",
    ],
    "Eligible_Test_Samples": [
        "eligible_test_samples",
        "eligible_test_stops",
        "test_eligible_stops",
        "test_eligible_samples",
        "test_eligible_targets",
        "test_eligible_stop_rows",
        "eligible_test_targets",
    ],
}

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.20,
    "legend.frameon": False,
})


# ============================================================
# 2. RESULT LOADING AND VALIDATION
# ============================================================

def normalize_name(value):
    """Normalize column and folder names for matching."""

    value = str(value).strip().lower()
    value = value.replace("²", "2")

    return re.sub(r"[^a-z0-9]", "", value)


def find_column(df, aliases):
    """Find a column using supported naming alternatives."""

    lookup = {
        normalize_name(col): col
        for col in df.columns
    }

    for alias in aliases:
        key = normalize_name(alias)

        if key in lookup:
            return lookup[key]

    return None


def parse_route(value):
    """Convert route identifiers or route names into 1, 2 or 3."""

    if pd.isna(value):
        return None

    text = str(value).strip().upper()

    if text in {"1", "1.0", "2", "2.0", "3", "3.0"}:
        return int(float(text))

    match = re.search(
        r"ROUTE[\s_-]*([123])\b",
        text,
    )

    if match:
        return int(match.group(1))

    normalized = normalize_name(text)

    if "dante" in normalized and "rotonda" in normalized:
        return 1

    if "eusebio" in normalized and "thaon" in normalized:
        return 2

    if "paola" in normalized and "vannucci" in normalized:
        return 3

    return None


def find_model_folder(model):
    """Locate a model's results directory."""

    aliases = MODEL_FOLDERS[model]

    for alias in aliases:
        candidate = MODEL_ROOT / alias

        if candidate.is_dir():
            return candidate

    available = {
        normalize_name(path.name): path
        for path in MODEL_ROOT.iterdir()
        if path.is_dir()
    }

    for alias in aliases:
        key = normalize_name(alias)

        if key in available:
            return available[key]

    raise FileNotFoundError(
        f"Could not locate results directory for {model}.\n"
        f"Expected one of: {aliases}\n"
        f"Available directories: "
        f"{[p.name for p in MODEL_ROOT.iterdir() if p.is_dir()]}"
    )


def standardize_metrics(df, model, source, route_hint=None):
    """Convert different metrics formats into one common schema."""

    df = df.copy()

    # Support files stored as Metric / Value pairs.
    metric_col = find_column(df, ["metric", "metric_name"])
    value_col = find_column(df, ["value", "metric_value"])

    if metric_col is not None and value_col is not None:

        if df[metric_col].duplicated().any():
            raise ValueError(
                f"Duplicate metric names in {source}"
            )

        df = pd.DataFrame([
            dict(zip(df[metric_col], df[value_col]))
        ])

    output = pd.DataFrame(index=df.index)

    route_col = find_column(df, METRIC_ALIASES["Route"])

    if route_col is not None:
        output["Route"] = df[route_col].map(parse_route)

        if route_hint is not None:
            output["Route"] = output["Route"].fillna(route_hint)

    elif route_hint is not None:
        output["Route"] = route_hint

    else:
        raise ValueError(
            f"No identifiable route column in {source}"
        )

    for metric in [
        "MAE",
        "MSE",
        "RMSE",
        "R2",
        "Test_Samples",
        "Eligible_Test_Samples",
    ]:

        column = find_column(
            df,
            METRIC_ALIASES[metric],
        )

        if column is None:
            output[metric] = np.nan

        else:
            output[metric] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    # Derive RMSE or MSE when one of them is missing.
    output["RMSE"] = output["RMSE"].fillna(
        np.sqrt(output["MSE"].where(output["MSE"] >= 0))
    )

    output["MSE"] = output["MSE"].fillna(
        output["RMSE"] ** 2
    )

    required = ["Route", "MAE", "MSE", "RMSE", "R2"]

    if output[required].isna().any().any():
        raise ValueError(
            f"Missing required metrics in {source}.\n"
            f"Available columns: {list(df.columns)}"
        )

    if not np.isfinite(
        output[["MAE", "MSE", "RMSE", "R2"]].to_numpy()
    ).all():
        raise ValueError(
            f"Non-finite metrics found in {source}"
        )

    if (output[["MAE", "MSE", "RMSE"]] < 0).any().any():
        raise ValueError(
            f"Negative error metrics found in {source}"
        )

    if (output["R2"] > 1.000001).any():
        raise ValueError(
            f"Invalid R² values found in {source}"
        )

    if not np.allclose(
        output["RMSE"] ** 2,
        output["MSE"],
        rtol=0.01,
        atol=0.1,
    ):
        raise ValueError(
            f"MSE and RMSE are inconsistent in {source}"
        )

    output["Route"] = output["Route"].astype(int)
    output["Model"] = model

    output["Source_File"] = str(
        source.relative_to(PROJECT_ROOT)
    )

    return output.reset_index(drop=True)


def load_model_results(model):
    """Load combined or individual route metrics."""

    folder = find_model_folder(model)

    print(f"\n{model}: {folder.relative_to(PROJECT_ROOT)}")

    combined_names = [
        "all_routes_metrics.csv",
        "all_routes_results.csv",
        "all_routes_summary.csv",
        "combined_metrics.csv",
        "model_metrics.csv",
        "metrics_summary.csv",
        "metrics.csv",
    ]

    loading_errors = []

    # First try combined results files.
    for filename in combined_names:

        source = folder / filename

        if not source.is_file():
            continue

        try:
            df = pd.read_csv(source)

            result = standardize_metrics(
                df,
                model,
                source,
            )

            if (
                len(result) == 3
                and set(result["Route"]) == set(ROUTES)
            ):
                print(f"  Loaded: {source.name}")
                return result

            loading_errors.append(
                f"{source}: expected exactly three route rows."
            )

        except (ValueError, KeyError) as exc:
            loading_errors.append(str(exc))

    # Fall back to individual route results.
    route_frames = []

    for route_id in ROUTES:

        candidates = []

        for source in folder.rglob("*.csv"):

            relative = source.relative_to(folder)

            # Identify the route from the folder or filename.
            detected_routes = {
                parse_route(part)
                for part in relative.parts
            }

            detected_routes.discard(None)

            if detected_routes != {route_id}:
                continue

            name = source.stem.lower()

            # Only inspect likely evaluation metrics files.
            if not any(
                word in name
                for word in [
                    "metric",
                    "performance",
                    "evaluation",
                    "result",
                    "summary",
                ]
            ):
                continue

            # Avoid unrelated diagnostic and training files.
            if any(
                word in name
                for word in [
                    "shap",
                    "fold",
                    "search",
                    "learning",
                    "percentile",
                    "prediction",
                    "epoch",
                    "coverage",
                    "feature",
                    "history",
                ]
            ):
                continue

            candidates.append(source)

        candidates = sorted(set(candidates))

        valid_results = []

        for source in candidates:

            try:
                df = pd.read_csv(source)

                result = standardize_metrics(
                    df,
                    model,
                    source,
                    route_hint=route_id,
                )

                if (
                    len(result) == 1
                    and result["Route"].iloc[0] == route_id
                ):
                    valid_results.append((source, result))

            except (ValueError, KeyError) as exc:
                loading_errors.append(str(exc))

        if not valid_results:

            available_csv = "\n".join(
                str(path.relative_to(PROJECT_ROOT))
                for path in sorted(folder.rglob("*.csv"))
            )

            raise FileNotFoundError(
                f"\nCould not load {model}, Route {route_id}.\n"
                f"CSV files found:\n{available_csv}\n"
                f"Loading details:\n"
                + "\n".join(loading_errors[-10:])
            )

        # Multiple identical metrics files are acceptable.
        # Conflicting results must be resolved explicitly.
        source, result = valid_results[0]

        for other_source, other_result in valid_results[1:]:

            metrics = ["MAE", "MSE", "RMSE", "R2"]

            if not np.allclose(
                result[metrics].to_numpy(),
                other_result[metrics].to_numpy(),
                rtol=1e-6,
                atol=1e-6,
            ):
                raise ValueError(
                    f"Conflicting results for {model}, "
                    f"Route {route_id}:\n"
                    f"{source}\n{other_source}\n"
                    "Keep only the intended final results "
                    "in the active model directory."
                )

        route_frames.append(result)

        print(
            f"  Route {route_id}: "
            f"{source.relative_to(folder)}"
        )

    return pd.concat(
        route_frames,
        ignore_index=True,
    )


# ============================================================
# 3. VISUALIZATION FUNCTIONS
# ============================================================

def plot_grouped_bars(
    results,
    metric,
    title,
    ylabel,
    filename,
    decimals=2,
):
    """Create grouped model comparison bars."""

    fig, ax = plt.subplots(figsize=(13, 6))

    x = np.arange(len(MODELS))
    width = 0.24

    matrix = results.pivot(
        index="Route",
        columns="Model",
        values=metric,
    ).reindex(
        index=list(ROUTES),
        columns=MODELS,
    )

    for i, route_id in enumerate(ROUTES):

        values = matrix.loc[route_id].to_numpy()

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width=width,
            color=ROUTE_COLORS[i],
            label=f"Route {route_id}",
            alpha=0.92,
        )

        ax.bar_label(
            bars,
            fmt=f"%.{decimals}f",
            padding=4,
            fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)

    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=18)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
    )

    ax.axhline(
        0,
        color="#555555",
        linewidth=0.8,
    )

    ax.margins(y=0.20)

    fig.tight_layout()

    fig.savefig(
        OUTDIR / filename,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_heatmap(
    results,
    metric,
    title,
    filename,
    cmap,
    fmt=".2f",
    suffix="",
    lower_is_better=True,
):
    """Create a route-by-model performance heatmap."""

    matrix = results.pivot(
        index="Route",
        columns="Model",
        values=metric,
    ).reindex(
        index=list(ROUTES),
        columns=MODELS,
    )

    values = matrix.to_numpy()

    fig, ax = plt.subplots(figsize=(12, 4.5))

    image = ax.imshow(
        values,
        cmap=cmap,
        aspect="auto",
    )

    ax.grid(False)

    ax.set_xticks(np.arange(len(MODELS)))
    ax.set_xticklabels(MODELS)

    ax.set_yticks(np.arange(len(ROUTES)))
    ax.set_yticklabels([
        f"Route {route_id}"
        for route_id in ROUTES
    ])

    ax.set_title(title, pad=16)

    fig.colorbar(
        image,
        ax=ax,
        fraction=0.035,
        pad=0.03,
    )

    for i in range(values.shape[0]):

        best = (
            np.nanmin(values[i])
            if lower_is_better
            else np.nanmax(values[i])
        )

        for j in range(values.shape[1]):

            value = values[i, j]

            is_best = np.isclose(
                value,
                best,
                rtol=1e-9,
                atol=1e-9,
            )

            rgba = image.cmap(image.norm(value))

            luminance = (
                0.2126 * rgba[0]
                + 0.7152 * rgba[1]
                + 0.0722 * rgba[2]
            )

            text_color = (
                "black" if luminance > 0.5 else "white"
            )

            ax.text(
                j,
                i,
                f"{value:{fmt}}{suffix}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=11,
                fontweight="bold" if is_best else "normal",
            )

            if is_best:
                rectangle = plt.Rectangle(
                    (j - 0.48, i - 0.48),
                    0.96,
                    0.96,
                    fill=False,
                    edgecolor="#333333",
                    linewidth=2,
                )

                ax.add_patch(rectangle)

    fig.tight_layout()

    fig.savefig(
        OUTDIR / filename,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# 4. LOAD ALL MODEL RESULTS
# ============================================================

if __name__ == "__main__":

    print("=" * 75)
    print("FINAL MODEL COMPARISON")
    print("=" * 75)

    print(f"\nProject directory: {PROJECT_ROOT}")
    print(f"Model directory:   {MODEL_ROOT}")

    if not MODEL_ROOT.is_dir():
        raise FileNotFoundError(
            f"Model results directory does not exist:\n"
            f"{MODEL_ROOT}"
        )

    print("\nAvailable model directories:")

    for folder in sorted(MODEL_ROOT.iterdir()):

        if folder.is_dir():
            print(f"  {folder.name}")

    frames = [
        load_model_results(model)
        for model in MODELS
    ]

    results = pd.concat(
        frames,
        ignore_index=True,
    )

    expected_rows = len(MODELS) * len(ROUTES)

    if len(results) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} model-route results, "
            f"but found {len(results)}."
        )

    if results.duplicated(
        subset=["Route", "Model"]
    ).any():
        raise ValueError(
            "Duplicate model-route results detected."
        )

    results["Route_Name"] = results["Route"].map(ROUTES)

    results["Model"] = pd.Categorical(
        results["Model"],
        categories=MODELS,
        ordered=True,
    )

    results = results.sort_values(
        ["Route", "Model"]
    ).reset_index(drop=True)


    # ========================================================
    # 5. BASELINE IMPROVEMENT AND RANKINGS
    # ========================================================

    baseline = (
        results.loc[
            results["Model"] == "HA",
            ["Route", "MAE"],
        ]
        .set_index("Route")["MAE"]
    )

    if (baseline <= 0).any():
        raise ValueError(
            "Baseline MAE must be positive."
        )

    results["HA_MAE"] = results["Route"].map(baseline)

    results["MAE_Improvement_Pct"] = (
        (
            results["HA_MAE"] - results["MAE"]
        )
        / results["HA_MAE"]
        * 100
    )

    results["MAE_Rank"] = (
        results.groupby("Route")["MAE"]
        .rank(method="min", ascending=True)
        .astype(int)
    )

    results["RMSE_Rank"] = (
        results.groupby("Route")["RMSE"]
        .rank(method="min", ascending=True)
        .astype(int)
    )

    results["R2_Rank"] = (
        results.groupby("Route")["R2"]
        .rank(method="min", ascending=False)
        .astype(int)
    )


    # ========================================================
    # 6. EVALUATION COVERAGE
    # ========================================================

    valid_coverage = (
        results["Test_Samples"].notna()
        & results["Eligible_Test_Samples"].notna()
        & (results["Eligible_Test_Samples"] > 0)
    )

    results["Test_Coverage_Pct"] = np.nan

    results.loc[
        valid_coverage,
        "Test_Coverage_Pct",
    ] = (
        results.loc[valid_coverage, "Test_Samples"]
        / results.loc[
            valid_coverage,
            "Eligible_Test_Samples",
        ]
        * 100
    )

    if (results["Test_Coverage_Pct"] > 100.0001).any():
        raise ValueError(
            "Test coverage exceeds 100%. "
            "Check sample count definitions."
        )

    print("\n" + "=" * 75)
    print("EVALUATION COVERAGE CHECK")
    print("=" * 75)

    for route_id in ROUTES:

        subset = results[
            results["Route"] == route_id
        ]

        counts = subset["Test_Samples"]

        if counts.isna().any():

            print(
                f"Route {route_id}: "
                "sample counts unavailable for some models."
            )

        elif counts.nunique() > 1:

            print(
                f"Route {route_id}: different test sample "
                f"counts ({int(counts.min())}–"
                f"{int(counts.max())})."
            )

        else:

            print(
                f"Route {route_id}: all models report "
                f"{int(counts.iloc[0])} test samples."
            )

    print(
        "\nNOTE: Equal sample counts do not prove that "
        "the evaluated observations are identical."
    )

    print(
        "The comparison uses each model's reported "
        "hold-out metrics."
    )


    # ========================================================
    # 7. SAVE COMPARISON TABLES
    # ========================================================

    output_columns = [
        "Route",
        "Route_Name",
        "Model",
        "MAE",
        "MSE",
        "RMSE",
        "R2",
        "HA_MAE",
        "MAE_Improvement_Pct",
        "MAE_Rank",
        "RMSE_Rank",
        "R2_Rank",
        "Test_Samples",
        "Eligible_Test_Samples",
        "Test_Coverage_Pct",
        "Source_File",
    ]

    results = results[output_columns]

    results.to_csv(
        OUTDIR / "all_models_comparison.csv",
        index=False,
    )

    rankings = results.sort_values(
        ["Route", "MAE_Rank", "Model"]
    )

    rankings.to_csv(
        OUTDIR / "model_rankings_by_route.csv",
        index=False,
    )

    best_models = results.loc[
        results["MAE_Rank"] == 1
    ].copy()

    best_models.to_csv(
        OUTDIR / "best_models_by_route.csv",
        index=False,
    )

    coverage_table = results[[
        "Route",
        "Route_Name",
        "Model",
        "Test_Samples",
        "Eligible_Test_Samples",
        "Test_Coverage_Pct",
    ]]

    coverage_table.to_csv(
        OUTDIR / "evaluation_coverage.csv",
        index=False,
    )

    for metric in [
        "MAE",
        "MSE",
        "RMSE",
        "R2",
        "MAE_Improvement_Pct",
    ]:

        table = results.pivot(
            index="Route",
            columns="Model",
            values=metric,
        ).reindex(
            index=list(ROUTES),
            columns=MODELS,
        )

        table.insert(
            0,
            "Route_Name",
            table.index.map(ROUTES),
        )

        table.to_csv(
            OUTDIR / f"comparison_{metric.lower()}.csv"
        )

    # Unweighted averages across the three routes.
    # These are descriptive, not pooled test-set metrics.
    summary = (
        results.groupby("Model", observed=True)
        .agg(
            Mean_Route_MAE=("MAE", "mean"),
            Mean_Route_MSE=("MSE", "mean"),
            Mean_Route_RMSE=("RMSE", "mean"),
            Mean_Route_R2=("R2", "mean"),
            Mean_MAE_Improvement_Pct=(
                "MAE_Improvement_Pct",
                "mean",
            ),
            Mean_MAE_Rank=("MAE_Rank", "mean"),
        )
        .reset_index()
        .sort_values("Mean_Route_MAE")
    )

    summary.to_csv(
        OUTDIR / "model_summary_across_routes.csv",
        index=False,
    )


    # ========================================================
    # 8. GROUPED COMPARISON CHARTS
    # ========================================================

    print("\nGenerating comparison figures...")

    plot_grouped_bars(
        results,
        metric="MAE",
        title="Model Comparison — Mean Absolute Error",
        ylabel="MAE (seconds)",
        filename="01_mae_comparison.png",
        decimals=1,
    )

    plot_grouped_bars(
        results,
        metric="MSE",
        title="Model Comparison — Mean Squared Error",
        ylabel="MSE (seconds²)",
        filename="02_mse_comparison.png",
        decimals=0,
    )

    plot_grouped_bars(
        results,
        metric="RMSE",
        title="Model Comparison — Root Mean Squared Error",
        ylabel="RMSE (seconds)",
        filename="03_rmse_comparison.png",
        decimals=1,
    )

    plot_grouped_bars(
        results,
        metric="R2",
        title="Model Comparison — Coefficient of Determination",
        ylabel="R²",
        filename="04_r2_comparison.png",
        decimals=3,
    )

    plot_grouped_bars(
        results,
        metric="MAE_Improvement_Pct",
        title="MAE Improvement over Historical Average",
        ylabel="MAE reduction (%)",
        filename="05_mae_improvement.png",
        decimals=1,
    )


    # ========================================================
    # 9. PERFORMANCE HEATMAPS
    # ========================================================

    plot_heatmap(
        results,
        metric="MAE",
        title="Mean Absolute Error by Route and Model",
        filename="06_mae_heatmap.png",
        cmap="RdYlGn_r",
        fmt=".2f",
        lower_is_better=True,
    )

    plot_heatmap(
        results,
        metric="R2",
        title="Coefficient of Determination by Route and Model",
        filename="07_r2_heatmap.png",
        cmap="YlGn",
        fmt=".4f",
        lower_is_better=False,
    )

    plot_heatmap(
        results,
        metric="MAE_Improvement_Pct",
        title="MAE Reduction relative to Historical Average",
        filename="08_mae_improvement_heatmap.png",
        cmap="PuBuGn",
        fmt=".1f",
        suffix="%",
        lower_is_better=False,
    )


    # ========================================================
    # 10. CONSOLE REPORT
    # ========================================================

    display_columns = [
        "Model",
        "MAE",
        "MSE",
        "RMSE",
        "R2",
        "MAE_Improvement_Pct",
        "MAE_Rank",
    ]

    for route_id, route_name in ROUTES.items():

        print("\n" + "=" * 75)
        print(f"ROUTE {route_id}: {route_name}")
        print("=" * 75)

        route_results = rankings.loc[
            rankings["Route"] == route_id,
            display_columns,
        ]

        print(
            route_results.to_string(
                index=False,
                formatters={
                    "MAE": "{:.2f}".format,
                    "MSE": "{:.2f}".format,
                    "RMSE": "{:.2f}".format,
                    "R2": "{:.4f}".format,
                    "MAE_Improvement_Pct": "{:.2f}%".format,
                },
            )
        )

    print("\n" + "=" * 75)
    print("BEST REPORTED MODEL PER ROUTE — BASED ON MAE")
    print("=" * 75)

    print(
        best_models[[
            "Route",
            "Model",
            "MAE",
            "RMSE",
            "R2",
            "MAE_Improvement_Pct",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n" + "=" * 75)
    print("AVERAGE PERFORMANCE ACROSS ROUTES")
    print("=" * 75)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n" + "=" * 75)
    print("MODEL COMPARISON COMPLETED")
    print("=" * 75)

    print(f"\nResults saved to:\n{OUTDIR}")
    print(f"\nModels compared: {len(MODELS)}")
    print(f"Routes compared: {len(ROUTES)}")
    print(f"Evaluations:     {len(results)}")
    print("Figures saved:   8")
    print("Tables saved:    10")
    print("\nNo models were retrained.")
