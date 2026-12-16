"""Route-specific XGBoost delay prediction for AMT Genoa.

Input:
    monthly_processed_bus_data.csv
    Bus_data_cleaning_and_mapping.py

Route selection:
    "All"     - Execute all three routes sequentially.
    "Route 1" - DANTE --> ROTONDA
    "Route 2" - S.EUSEBIO --> THAON DI REVEL
    "Route 3" - S.F. DA PAOLA --> VANNUCCI

Protocol:
    Chronological date-based hold-out; five expanding-window CV folds;
    20 seeded random configurations; fold-specific target caps and
    feature fitting.

    All operational events provide history, but only labeled
    scheduled/unscheduled stops are used for fitting and evaluation.

    Targets and predictions are clipped to [0, training stop-target 99th percentile].
    The cap is fitted on labeled scheduled/unscheduled training stops only.
    Historical delays and retrospective weather are assumed available;
    this is not a prospective real-time forecasting test.

    SHAP explains raw model outputs, before prediction clipping.

Outputs:
    results/models/XGBOOST/ROUTE_1/
    results/models/XGBOOST/ROUTE_2/
    results/models/XGBOOST/ROUTE_3/

    Each directory contains figures, evaluation metrics, hyperparameter
    search results, learning curve data and SHAP explanations.

    Existing files for executed routes are overwritten on subsequent runs.
"""

import json
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
from xgboost import XGBRegressor
from Bus_data_cleaning_and_mapping import feature_engineering


# ============================================================
# 1. CONFIGURATION
# ============================================================

CSV_PATH = "monthly_processed_bus_data.csv"

routes = {
    "Route 1": "DANTE --> ROTONDA",
    "Route 2": "S.EUSEBIO --> THAON DI REVEL",
    "Route 3": "S.F. DA PAOLA --> VANNUCCI",
}

# Choose: "All", "Route 1", "Route 2", or "Route 3"
selected_route_label = "All"

OUTPUT_ROOT = Path("results/models/XGBOOST")

FIGURE_DPI = 300
SHOW_PLOTS = False
SEED = 42

TIME_COL = "event date and time"
TARGET_COL = "Delay(sec)"
EVENT_COL = "event type (EN)"

STOP_TARGETS = {
    "Stop (scheduled)",
    "Stop (unscheduled)"
}

VALID_EVENTS = [
    "Arrive at terminal",
    "Leave terminal",
    "Pass by",
    "Stop (scheduled)",
    "Stop (unscheduled)",
    "Stop (off-route)"
]

# Final feature set
NUM_FEATURES = [
    "Time from the departure of the trip (sec)",
    "Event_hour",
    "Is_Rush_Hour",
    "Is_Windy",
    "Is_Raining",
    "Lag_1_Delay",
    "Lag_2_Delay",
    "Route_Progress",
    "Beeline_Dist_From_Prev_m",
    "LagMean_3",
    "LagStd_3",
    "Is_Weekend",
]


# ============================================================
# 2. FIGURE EXPORT
# ============================================================

def save_figure(filename, output_dir):
    """Export the active figure before displaying and closing it."""

    fig = plt.gcf()

    fig.savefig(
        output_dir / filename,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        pad_inches=0.3,
        facecolor="white"
    )

    if SHOW_PLOTS:
        plt.show()

    plt.close(fig)


# ============================================================
# 3. DATA LOADING
# ============================================================

def load_data():
    """Load and prepare the shared dataset once for all routes."""

    print("Loading processed bus dataset...")

    df = pd.read_csv(CSV_PATH, low_memory=False)

    required_columns = [
        TIME_COL,
        TARGET_COL,
        EVENT_COL,
        "Route_Name"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df[TIME_COL] = pd.to_datetime(
        df[TIME_COL],
        errors="coerce"
    )

    df[TARGET_COL] = pd.to_numeric(
        df[TARGET_COL],
        errors="coerce"
    )

    # Keep missing-delay events for historical feature construction.
    df = df.dropna(subset=[TIME_COL])

    if "Event_hour" not in df.columns:
        df["Event_hour"] = df[TIME_COL].dt.hour.astype("int16")

    # Derive weekend indicator directly from the timestamp.
    df["Is_Weekend"] = (
        df[TIME_COL].dt.dayofweek >= 5
    ).astype("int8")

    # Retain only operational events and selected study routes.
    df = df[
        df["Route_Name"].astype(str).isin(routes.values())
        & df[EVENT_COL].isin(VALID_EVENTS)
    ].copy()

    print(f"Operational events retained: {len(df):,}")

    return df


# ============================================================
# 4. ROUTE-SPECIFIC EXPERIMENT
# ============================================================

def run_route(base_data, route_label):
    """Train, evaluate and explain XGBoost for a single route."""

    selected_route = routes[route_label]

    OUTPUT_DIR = (
        OUTPUT_ROOT
        / route_label.upper().replace(" ", "_")
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.random.seed(SEED)

    print("\n" + "=" * 70)
    print(f"XGBOOST — {route_label.upper()}")
    print(f"Route: {selected_route}")
    print("=" * 70)

    # --------------------------------------------------------
    # 4.1 Route filtering
    # --------------------------------------------------------

    df = base_data[
        base_data["Route_Name"].astype(str) == selected_route
    ].copy()

    df = df.sort_values(TIME_COL)

    if df.empty:
        raise ValueError(
            f"No operational events found for {selected_route}."
        )

    # --------------------------------------------------------
    # 4.2 Chronological hold-out split (80/20)
    # --------------------------------------------------------

    # Select the complete calendar-date boundary closest to 80/20.
    dates = df[TIME_COL].dt.normalize()

    counts = dates.value_counts().sort_index()

    if len(counts) < 2:
        raise ValueError(
            "Need at least two distinct dates for date-based split."
        )

    cumulative = counts.cumsum().iloc[:-1]

    cutoff_date = (
        cumulative - 0.8 * len(df)
    ).abs().idxmin()

    train_raw = df.loc[dates <= cutoff_date].copy()
    test_raw = df.loc[dates > cutoff_date].copy()

    print(
        f"Date split: train through {cutoff_date.date()}, "
        f"test from {test_raw[TIME_COL].min().date()}"
    )

    # Preserve uncapped training data for fold-specific preprocessing.
    train_raw_uncapped = train_raw.copy()

    print(
        f"Total rows={len(df):,} | "
        f"Train={len(train_raw):,} | "
        f"Test={len(test_raw):,}"
    )

    # Train-only target cap fitted on eligible stop events.
    delay_q99 = (
        train_raw.loc[train_raw[EVENT_COL].isin(STOP_TARGETS), TARGET_COL]
        .replace([np.inf, -np.inf], np.nan)
        .clip(lower=0)
        .quantile(0.99)
    )

    if not np.isfinite(delay_q99):
        raise ValueError("Training data has no valid delay cap.")

    def _clean(d):
        """Apply the training-derived target cap."""

        d = d.copy()

        d[TARGET_COL] = np.clip(
            d[TARGET_COL],
            0,
            delay_q99
        )

        return d

    print(f"Training stop target q99: {delay_q99:.2f} sec")

    train_raw = _clean(train_raw)
    test_raw = _clean(test_raw)

    # --------------------------------------------------------
    # 4.3 Feature engineering
    # --------------------------------------------------------

    train_fe, up_cap, avg_map, route_params = feature_engineering(
        train_raw,
        is_train=True
    )

    test_fe, _, _, _ = feature_engineering(
        test_raw,
        upstream_norm_cap=up_cap,
        avg_delay_lookup=avg_map,
        route_params=route_params,
        is_train=False
    )

    # Ensure weekend indicator is available after feature engineering.
    for d in (train_fe, test_fe):

        if "Is_Weekend" not in d.columns:

            if TIME_COL in d.columns:

                d["Is_Weekend"] = (
                    pd.to_datetime(d[TIME_COL]).dt.dayofweek >= 5
                ).astype("int8")

            else:
                raise ValueError(
                    "Is_Weekend missing and timestamp "
                    "not available after FE."
                )

        # Remove excluded features if present.
        d.drop(
            columns=[
                "Upstream_Delay",
                "Avg_Delay_By_Stop",
                "precipitation",
                "Is_Foggy",
                "Time from the last stop (sec)"
            ],
            inplace=True,
            errors="ignore"
        )

    # --------------------------------------------------------
    # 4.4 Build stops-only machine learning tables
    # --------------------------------------------------------

    def build_ml(fe_df: pd.DataFrame):
        """Select fixed features and labeled target stop events."""

        keep = NUM_FEATURES + [TARGET_COL, EVENT_COL]

        missing = [
            c for c in keep
            if c not in fe_df.columns
        ]

        if missing:
            raise ValueError(f"Missing model columns: {missing}")

        out = fe_df[keep].copy()

        out = out[
            out[EVENT_COL].isin(STOP_TARGETS)
        ].drop(columns=[EVENT_COL])

        # Labels are required for training and evaluation.
        out = out.dropna(subset=[TARGET_COL])

        return out

    train_tbl = build_ml(train_fe)
    test_tbl = build_ml(test_fe)

    X_train = train_tbl.drop(columns=[TARGET_COL])
    y_train = train_tbl[TARGET_COL].copy()

    X_test = test_tbl.drop(columns=[TARGET_COL])
    y_test = test_tbl[TARGET_COL].copy()

    if X_train.empty or X_test.empty:
        raise ValueError(
            "No labeled stops in training or test data."
        )

    print(
        f"Train shape: {X_train.shape} | "
        f"Test shape: {X_test.shape}"
    )

    # --------------------------------------------------------
    # 4.5 Fold-wise time-series cross-validation
    # --------------------------------------------------------

    def cv_leak_safe_scores(
        base_df: pd.DataFrame,
        n_splits=5,
        params=None
    ):
        """Evaluate one configuration using fold-specific fitting."""

        tscv = TimeSeriesSplit(n_splits=n_splits)

        rows = []

        for tr_idx, te_idx in tscv.split(base_df):

            tr_raw = (
                base_df.iloc[tr_idx]
                .copy()
                .sort_values(TIME_COL)
            )

            te_raw = (
                base_df.iloc[te_idx]
                .copy()
                .sort_values(TIME_COL)
            )

            _delay_q99 = (
                tr_raw.loc[tr_raw[EVENT_COL].isin(STOP_TARGETS), TARGET_COL]
                .replace([np.inf, -np.inf], np.nan)
                .clip(lower=0)
                .quantile(0.99)
            )

            if not np.isfinite(_delay_q99):
                raise ValueError("CV training fold has no valid stop delay cap.")

            def _clean_fold(d):
                """Apply the fold-training target cap."""

                d = d.copy()

                d[TARGET_COL] = np.clip(
                    d[TARGET_COL],
                    0,
                    _delay_q99
                )

                return d

            tr_raw = _clean_fold(tr_raw)
            te_raw = _clean_fold(te_raw)

            tr_fe, _cap, _map, _route = feature_engineering(
                tr_raw,
                is_train=True
            )

            te_fe, _, _, _ = feature_engineering(
                te_raw,
                upstream_norm_cap=_cap,
                avg_delay_lookup=_map,
                route_params=_route,
                is_train=False
            )

            # Ensure consistent feature availability.
            for d in (tr_fe, te_fe):

                if "Is_Weekend" not in d.columns:

                    if TIME_COL in d.columns:

                        d["Is_Weekend"] = (
                            pd.to_datetime(d[TIME_COL])
                            .dt.dayofweek >= 5
                        ).astype("int8")

                    else:
                        raise ValueError(
                            "Is_Weekend missing and timestamp "
                            "not available in fold FE."
                        )

                d.drop(
                    columns=[
                        "Upstream_Delay",
                        "Avg_Delay_By_Stop",
                        "precipitation",
                        "Is_Foggy",
                        "Time from the last stop (sec)"
                    ],
                    inplace=True,
                    errors="ignore"
                )

            tr_tbl = build_ml(tr_fe)
            te_tbl = build_ml(te_fe)

            Xtr = tr_tbl.drop(columns=[TARGET_COL])
            ytr = tr_tbl[TARGET_COL].copy()

            Xte = te_tbl.drop(columns=[TARGET_COL])
            yte = te_tbl[TARGET_COL].copy()

            model = XGBRegressor(
                random_state=SEED,
                tree_method="hist",
                objective="reg:squarederror",
                n_jobs=-1,
                verbosity=0,
                **(params or {})
            )

            model.fit(Xtr, ytr)

            preds = np.clip(
                model.predict(Xte),
                0,
                _delay_q99
            )

            rows.append({
                "mae": mean_absolute_error(yte, preds),
                "mse": mean_squared_error(yte, preds),
                "r2": r2_score(yte, preds),
            })

        return pd.DataFrame(rows)

    # --------------------------------------------------------
    # 4.6 Seeded random hyperparameter search
    # --------------------------------------------------------

    rng = np.random.RandomState(SEED)

    def sample_params():
        """Draw one configuration from the original search space."""

        return {
            "n_estimators": int(rng.randint(120, 320)),
            "max_depth": int(rng.randint(3, 10)),
            "learning_rate": float(rng.uniform(0.02, 0.25)),
            "gamma": float(rng.uniform(0.0, 3.0)),
            "reg_alpha": float(rng.uniform(0.0, 1.0)),
            "reg_lambda": float(rng.uniform(0.0, 1.0)),
            "subsample": float(rng.uniform(0.7, 1.0)),
            "colsample_bytree": float(rng.uniform(0.7, 1.0)),
        }

    best_params = None
    best_mae = float("inf")

    search_results = []

    for iteration in range(20):

        p = sample_params()

        cv_df = cv_leak_safe_scores(
            train_raw_uncapped,
            n_splits=5,
            params=p
        )

        mae = cv_df["mae"].mean()

        search_results.append({
            "iteration": iteration + 1,
            "cv_mae": mae,
            **p
        })

        print(
            f"Search {iteration + 1}/20: "
            f"CV MAE={mae:.2f} sec"
        )

        if mae < best_mae:

            best_mae = mae
            best_params = p
            best_cv_scores = cv_df.copy()

    print(
        "\nBest CV params (mean MAE):",
        round(best_mae, 2)
    )

    print("Best params:", best_params)

    pd.DataFrame(search_results).to_csv(
        OUTPUT_DIR / "random_search.csv",
        index=False
    )

    best_cv_scores.to_csv(
        OUTPUT_DIR / "best_cv_folds.csv",
        index=False
    )

    with (OUTPUT_DIR / "best_params.json").open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(best_params, file, indent=4)

    # --------------------------------------------------------
    # 4.7 Train final XGBoost model
    # --------------------------------------------------------

    final_model = XGBRegressor(
        random_state=SEED,
        tree_method="hist",
        objective="reg:squarederror",
        n_jobs=-1,
        verbosity=0,
        **best_params
    )

    final_model.fit(X_train, y_train)

    # --------------------------------------------------------
    # 4.8 Hold-out evaluation
    # --------------------------------------------------------

    y_pred = np.clip(
        final_model.predict(X_test),
        0,
        delay_q99
    )

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(
        "\nHold-out (Stops-only): "
        "MAE={:.2f} sec | "
        "MSE={:.2f} sec² | "
        "R²={:.4f}".format(mae, mse, r2)
    )

    # --------------------------------------------------------
    # 4.9 Learning curve with fold-wise feature engineering
    # --------------------------------------------------------

    train_fractions = np.linspace(0.3, 1.0, 5)

    train_sizes = []
    train_scores = []
    val_scores = []

    for fraction in train_fractions:

        subset_size = int(
            len(train_raw_uncapped) * fraction
        )

        subset = train_raw_uncapped.iloc[:subset_size].copy()

        if len(subset) < 12:
            continue

        tscv = TimeSeriesSplit(n_splits=5)

        fold_train_r2 = []
        fold_val_r2 = []
        fold_train_sizes = []

        for tr_idx, val_idx in tscv.split(subset):

            tr_raw = (
                subset.iloc[tr_idx]
                .copy()
                .sort_values(TIME_COL)
            )

            val_raw = (
                subset.iloc[val_idx]
                .copy()
                .sort_values(TIME_COL)
            )

            # Fit target cap using eligible fold-training stop events only.
            fold_cap = (
                tr_raw.loc[tr_raw[EVENT_COL].isin(STOP_TARGETS), TARGET_COL]
                .replace([np.inf, -np.inf], np.nan)
                .clip(lower=0)
                .quantile(0.99)
            )

            if not np.isfinite(fold_cap):
                continue

            for d in (tr_raw, val_raw):

                d[TARGET_COL] = d[TARGET_COL].clip(
                    lower=0,
                    upper=fold_cap
                )

            # Fit feature engineering separately for each fold.
            tr_fe, cap, avg_map, route_params = feature_engineering(
                tr_raw,
                is_train=True
            )

            val_fe, _, _, _ = feature_engineering(
                val_raw,
                upstream_norm_cap=cap,
                avg_delay_lookup=avg_map,
                route_params=route_params,
                is_train=False
            )

            tr_tbl = build_ml(tr_fe)
            val_tbl = build_ml(val_fe)

            if len(tr_tbl) < 2 or len(val_tbl) < 2:
                continue

            Xtr = tr_tbl.drop(columns=[TARGET_COL])
            ytr = tr_tbl[TARGET_COL]

            Xval = val_tbl.drop(columns=[TARGET_COL])
            yval = val_tbl[TARGET_COL]

            model = XGBRegressor(
                random_state=SEED,
                tree_method="hist",
                objective="reg:squarederror",
                n_jobs=-1,
                verbosity=0,
                **best_params
            )

            model.fit(Xtr, ytr)

            train_pred = np.clip(
                model.predict(Xtr),
                0,
                fold_cap
            )

            val_pred = np.clip(
                model.predict(Xval),
                0,
                fold_cap
            )

            fold_train_r2.append(
                r2_score(ytr, train_pred)
            )

            fold_val_r2.append(
                r2_score(yval, val_pred)
            )

            fold_train_sizes.append(len(Xtr))

        if fold_train_r2:

            train_sizes.append(
                np.mean(fold_train_sizes)
            )

            train_scores.append(
                np.mean(fold_train_r2)
            )

            val_scores.append(
                np.mean(fold_val_r2)
            )

    plt.figure(figsize=(8, 5))

    plt.plot(
        train_sizes,
        train_scores,
        marker="o",
        label="Train R²"
    )

    plt.plot(
        train_sizes,
        val_scores,
        marker="o",
        label="Validation R²"
    )

    plt.title(
        "Learning Curve (Fold-wise Feature Engineering)"
    )

    plt.xlabel("Training Examples (Labeled Stops)")
    plt.ylabel("R²")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    save_figure(
        "01_learning_curve.png",
        OUTPUT_DIR
    )

    pd.DataFrame({
        "mean_training_samples": train_sizes,
        "train_r2": train_scores,
        "validation_r2": val_scores
    }).to_csv(
        OUTPUT_DIR / "learning_curve.csv",
        index=False
    )

    # --------------------------------------------------------
    # 4.10 Error distribution
    # --------------------------------------------------------

    errors = np.abs(y_test - y_pred)

    plt.figure(figsize=(8, 5))

    plt.hist(errors, bins=50)

    plt.title("Error Distribution")
    plt.xlabel("Absolute Error (sec)")
    plt.ylabel("Frequency")
    plt.tight_layout()

    save_figure(
        "02_error_distribution.png",
        OUTPUT_DIR
    )

    # Restricted view for errors between 0 and 600 seconds.
    plt.figure(figsize=(8, 5))

    plt.hist(
        errors,
        bins=50,
        range=(0, 600)
    )

    plt.title("Error Distribution (0–600 sec)")
    plt.xlabel("Absolute Error (sec)")
    plt.ylabel("Frequency")
    plt.tight_layout()

    save_figure(
        "03_error_distribution_600s.png",
        OUTPUT_DIR
    )

    # --------------------------------------------------------
    # 4.11 Predicted versus actual delay
    # --------------------------------------------------------

    plt.figure(figsize=(6, 6))

    plt.scatter(
        y_test,
        y_pred,
        alpha=0.3
    )

    axmax = float(
        max(y_test.max(), y_pred.max())
    )

    plt.plot(
        [0, axmax],
        [0, axmax],
        "--"
    )

    plt.xlabel("Actual Delay (sec)")
    plt.ylabel("Predicted Delay (sec)")
    plt.title("Predicted vs Actual Delay")
    plt.tight_layout()

    save_figure(
        "04_predicted_vs_actual.png",
        OUTPUT_DIR
    )

    # --------------------------------------------------------
    # 4.12 Export evaluation metrics
    # --------------------------------------------------------

    pd.DataFrame([{
        "route": selected_route,
        "train_end": str(cutoff_date.date()),
        "test_start": str(test_raw[TIME_COL].min().date()),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "target_cap_sec": delay_q99,
        "cv_mae_sec": best_mae,
        "test_mae_sec": mae,
        "test_mse_sec2": mse,
        "test_r2": r2,
    }]).to_csv(
        OUTPUT_DIR / "metrics.csv",
        index=False
    )

    print("\nPercentile Error Summary:")

    percentile_rows = []

    for p in [50, 75, 90, 95, 99]:

        value = np.percentile(errors, p)

        print(
            f"{p}th percentile error: "
            f"{value:.2f} sec"
        )

        percentile_rows.append({
            "percentile": p,
            "absolute_error_sec": value
        })

    pd.DataFrame(percentile_rows).to_csv(
        OUTPUT_DIR / "error_percentiles.csv",
        index=False
    )

    # --------------------------------------------------------
    # 4.13 SHAP explainability analysis
    # --------------------------------------------------------

    if len(X_test) > 0:

        # Background observations sampled from training data.
        bg_size = min(200, len(X_train))

        bg_idx = np.random.default_rng(42).choice(
            X_train.index,
            size=bg_size,
            replace=False
        )

        X_bg = X_train.loc[bg_idx]

        # Explanation observations sampled from hold-out data.
        samp_size = min(800, len(X_test))

        samp_idx = np.random.default_rng(123).choice(
            X_test.index,
            size=samp_size,
            replace=False
        )

        X_sample = X_test.loc[samp_idx]
        y_sample = y_test.loc[samp_idx]

        explainer = shap.TreeExplainer(
            final_model,
            data=X_bg,
            feature_perturbation="interventional",
            model_output="raw",
        )

        shap_values = explainer.shap_values(X_sample)

        if isinstance(shap_values, list):

            class_idx = 1 if len(shap_values) > 1 else 0

            sv = shap_values[class_idx]

            base_val = explainer.expected_value[class_idx]

        else:

            sv = shap_values

            base_val = explainer.expected_value

        # Global feature importance.
        shap.summary_plot(
            sv,
            X_sample,
            plot_type="bar",
            max_display=20,
            plot_size=(12, 7),
            show=False
        )

        save_figure(
            "05_shap_importance.png",
            OUTPUT_DIR
        )

        # Feature impact and direction.
        shap.summary_plot(
            sv,
            X_sample,
            max_display=20,
            plot_size=(12, 7),
            show=False
        )

        save_figure(
            "06_shap_summary.png",
            OUTPUT_DIR
        )

        # Export numerical SHAP importance.
        pd.DataFrame({
            "feature": X_sample.columns,
            "mean_abs_shap": np.abs(sv).mean(axis=0)
        }).sort_values(
            "mean_abs_shap",
            ascending=False
        ).to_csv(
            OUTPUT_DIR / "shap_importance.csv",
            index=False
        )

        # Select a representative median raw-error observation.
        y_pred_sample = final_model.predict(X_sample)

        err = np.abs(
            y_sample.values - y_pred_sample
        )

        mid = np.argsort(err)[len(err) // 2]

        exp = shap.Explanation(
            values=sv[mid],
            base_values=base_val,
            data=X_sample.iloc[mid].values,
            feature_names=list(X_sample.columns)
        )

        shap.plots.waterfall(
            exp,
            max_display=15,
            show=False
        )

        plt.gcf().set_size_inches(15, 8)

        save_figure(
            "07_shap_waterfall.png",
            OUTPUT_DIR
        )

        # ----------------------------------------------------
        # 4.14 Export SHAP example metadata
        # ----------------------------------------------------

        example_index = X_sample.index[mid]

        metadata_cols = [
            "Stop ID",
            "Mapped_Stop_Name",
            "Trip sequence",
            "Path ID",
            TIME_COL,
            "Route_Name"
        ]

        example = test_fe.loc[
            [example_index],
            metadata_cols
        ].copy()

        example["actual_clipped_delay_sec"] = (
            y_sample.iloc[mid]
        )

        example["raw_prediction_sec"] = (
            y_pred_sample[mid]
        )

        example["clipped_prediction_sec"] = np.clip(
            y_pred_sample[mid],
            0,
            delay_q99
        )

        print(
            "\n=== SHAP Example Observation "
            "— Stop Information ==="
        )

        print(example.to_string(index=False))

        example.to_csv(
            OUTPUT_DIR / "shap_example.csv",
            index=False
        )

    print(f"\nResults saved to: {OUTPUT_DIR.resolve()}")

    print(f"{route_label} completed successfully.")


# ============================================================
# 5. MAIN EXECUTION
# ============================================================

def main():
    """Execute all three routes or one selected route."""

    if selected_route_label == "All":

        selected_routes = list(routes.keys())

    elif selected_route_label in routes:

        selected_routes = [selected_route_label]

    else:

        raise ValueError(
            f"Invalid route selection: {selected_route_label}. "
            f"Choose from: All, {', '.join(routes.keys())}"
        )

    print("=" * 70)
    print("AMT GENOA — XGBOOST DELAY PREDICTION")
    print("=" * 70)

    print(
        f"Selected routes: {', '.join(selected_routes)}"
    )

    # Load the dataset once instead of once per route.
    base_data = load_data()

    # Each route is trained and evaluated independently.
    for route_label in selected_routes:

        run_route(
            base_data,
            route_label
        )

    print("\n" + "=" * 70)
    print("XGBOOST EXECUTION COMPLETED")
    print("=" * 70)

    print(
        f"Routes completed: {', '.join(selected_routes)}"
    )

    print(
        f"Results directory: {OUTPUT_ROOT.resolve()}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()