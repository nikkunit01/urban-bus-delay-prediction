
"""
Random Forest Regression for AMT Genoa bus delay prediction.

Methodology:
    - Fixed chronological train/test split.
    - All valid operational events retained for feature engineering.
    - Training and evaluation on stops with observed delays.
    - Consistent 12-feature specification.
    - Training-only target capping and feature imputation.
    - Training-derived missingness indicators.
    - Randomized hyperparameter search with TimeSeriesSplit.
    - Fold-wise feature engineering and preprocessing.
    - Cross-validation restricted to the training period.
    - Leakage-aware learning curves.
    - SHAP and impurity-based feature importance.

Input:
    monthly_processed_bus_data.csv

Dependencies:
    Bus_data_cleaning_and_mapping.py

Output:
    results/models/RANDOM_FOREST/ROUTE_1/
    results/models/RANDOM_FOREST/ROUTE_2/
    results/models/RANDOM_FOREST/ROUTE_3/

The original dataset is not modified.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.ensemble import RandomForestRegressor

from Bus_data_cleaning_and_mapping import feature_engineering


# ============================================================
# 1. Configuration
# ============================================================

SEED = 42

CSV_PATH = Path("monthly_processed_bus_data.csv")
OUTPUT_ROOT = Path("results/models/RANDOM_FOREST")

ROUTES = {
    "Route 1": "DANTE --> ROTONDA",
    "Route 2": "S.EUSEBIO --> THAON DI REVEL",
    "Route 3": "S.F. DA PAOLA --> VANNUCCI",
}

# Options: "All", "Route 1", "Route 2", "Route 3"
selected_route_label = "All"

TEST_START = pd.Timestamp("2023-10-10 00:00:00")

TIME_COL = "event date and time"
TARGET_COL = "Delay(sec)"
EVENT_COL = "event type (EN)"
ROUTE_COL = "Route_Name"

STOP_TARGETS = [
    "Stop (scheduled)",
    "Stop (unscheduled)",
]

VALID_EVENTS = [
    "Arrive at terminal",
    "Leave terminal",
    "Pass by",
    "Stop (scheduled)",
    "Stop (unscheduled)",
    "Stop (off-route)",
]

TARGET_QUANTILE = 0.99

N_SPLITS = 5
N_TRIALS = 30

LEARNING_FRACTIONS = np.linspace(0.1, 1.0, 5)

SHAP_SAMPLE_SIZE = 300

SHOW_PLOTS = False
FIGURE_DPI = 300

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s",
)


# ============================================================
# 2. Final feature specification
# ============================================================

FEATURES = [
    "Time from the departure of the trip (sec)",
    "Event_hour",
    "Is_Rush_Hour",
    "Is_Raining",
    "Is_Windy",
    "Lag_1_Delay",
    "Lag_2_Delay",
    "Route_Progress",
    "Beeline_Dist_From_Prev_m",
    "LagMean_3",
    "LagStd_3",
    "Is_Weekend",
]

BINARY_FEATURES = [
    "Is_Rush_Hour",
    "Is_Raining",
    "Is_Windy",
    "Is_Weekend",
]


# ============================================================
# 3. Figure saving
# ============================================================

def save_figure(filename, output_dir):
    """Save the current figure and optionally display it."""

    plt.tight_layout()

    plt.savefig(
        output_dir / filename,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )

    if SHOW_PLOTS:
        plt.show()

    plt.close()


# ============================================================
# 4. Load and prepare dataset
# ============================================================

def load_data():

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {CSV_PATH.resolve()}"
        )

    logging.info("Loading dataset...")

    df = pd.read_csv(
        CSV_PATH,
        low_memory=False,
    )

    logging.info(
        "Loaded AVL events: %s",
        f"{len(df):,}",
    )

    required_columns = [
        TIME_COL,
        TARGET_COL,
        EVENT_COL,
        ROUTE_COL,
        "Bus id number",
        "Block number",
        "Trip sequence",
        "Stop ID",
        "AMT Bus stop code",
        "Stop_Latitude",
        "Stop_Longitude",
        "Time from the departure of the trip (sec)",
        "Is_Raining",
        "Is_Windy",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Missing required columns: {missing_columns}"
        )

    df[TIME_COL] = pd.to_datetime(
        df[TIME_COL],
        errors="coerce",
    )

    df[TARGET_COL] = pd.to_numeric(
        df[TARGET_COL],
        errors="coerce",
    ).replace([np.inf, -np.inf], np.nan)

    logging.info(
        "Invalid timestamps: %s",
        f"{df[TIME_COL].isna().sum():,}",
    )

    # Remove invalid timestamps only.
    # Preserve missing delay observations for FE.
    df = df.dropna(subset=[TIME_COL])

    df = df.loc[
        df[ROUTE_COL].isin(ROUTES.values())
        & df[EVENT_COL].isin(VALID_EVENTS)
    ].copy()

    df["Event_hour"] = (
        df[TIME_COL].dt.hour.astype("int8")
    )

    df["Is_Weekend"] = (
        df[TIME_COL].dt.dayofweek >= 5
    ).astype("int8")

    df = df.sort_values(
        TIME_COL,
        kind="mergesort",
    ).reset_index(drop=True)

    logging.info(
        "Operational events across selected routes: %s",
        f"{len(df):,}",
    )

    logging.info(
        "Missing delays retained for FE: %s",
        f"{df[TARGET_COL].isna().sum():,}",
    )

    return df


# ============================================================
# 5. Build stops-only supervised tables
# ============================================================

def build_ml_table(fe_df):

    required = FEATURES + [TARGET_COL, EVENT_COL]

    missing = [
        col for col in required
        if col not in fe_df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing engineered features: {missing}"
        )

    mask = (
        fe_df[EVENT_COL].isin(STOP_TARGETS)
        & fe_df[TARGET_COL].notna()
    )

    table = fe_df.loc[
        mask,
        FEATURES + [TARGET_COL],
    ].copy()

    for col in FEATURES:

        table[col] = pd.to_numeric(
            table[col],
            errors="coerce",
        ).replace([np.inf, -np.inf], np.nan)

    for col in BINARY_FEATURES:

        table[col] = table[col].where(
            table[col].isin([0, 1])
        )

    return table


# ============================================================
# 6. Shared train/validation preprocessing
# ============================================================

def prepare_split(train_raw, eval_raw):
    """
    Fit target caps, feature engineering and imputation
    exclusively on the supplied training partition.

    Used for:
        - Hyperparameter search
        - Learning curves
        - Final holdout evaluation
    """

    train_raw = train_raw.copy().sort_values(
        TIME_COL,
        kind="mergesort",
    )

    eval_raw = eval_raw.copy().sort_values(
        TIME_COL,
        kind="mergesort",
    )

    if train_raw.empty or eval_raw.empty:
        raise ValueError("Empty training/evaluation partition.")

    if train_raw[TIME_COL].max() >= eval_raw[TIME_COL].min():
        raise ValueError(
            "Training and evaluation timestamps overlap."
        )

    train_mask = (
        train_raw[EVENT_COL].isin(STOP_TARGETS)
        & train_raw[TARGET_COL].notna()
    )

    eval_mask = (
        eval_raw[EVENT_COL].isin(STOP_TARGETS)
        & eval_raw[TARGET_COL].notna()
    )

    expected_train = int(train_mask.sum())
    expected_eval = int(eval_mask.sum())

    if expected_train == 0 or expected_eval == 0:
        raise ValueError(
            "No observed stop targets in partition."
        )

    # Fit target cap using training stop targets only.
    delay_cap = float(
        train_raw.loc[train_mask, TARGET_COL]
        .clip(lower=0)
        .quantile(TARGET_QUANTILE)
    )

    if not np.isfinite(delay_cap) or delay_cap < 0:
        raise ValueError(
            f"Invalid target cap: {delay_cap}"
        )

    # Apply training cap to both operational streams.
    # NaN targets remain NaN.
    train_raw[TARGET_COL] = (
        train_raw[TARGET_COL]
        .clip(lower=0, upper=delay_cap)
    )

    eval_raw[TARGET_COL] = (
        eval_raw[TARGET_COL]
        .clip(lower=0, upper=delay_cap)
    )

    # Fit centralized FE on training only.
    train_fe, upstream_cap, delay_map, route_params = (
        feature_engineering(
            train_raw,
            is_train=True,
            add_rolling=True,
        )
    )

    eval_fe, _, _, _ = feature_engineering(
        eval_raw,
        upstream_norm_cap=upstream_cap,
        avg_delay_lookup=delay_map,
        route_params=route_params,
        is_train=False,
        add_rolling=True,
    )

    train_tbl = build_ml_table(train_fe)
    eval_tbl = build_ml_table(eval_fe)

    if len(train_tbl) != expected_train:
        raise RuntimeError(
            "Training target count changed during FE."
        )

    if len(eval_tbl) != expected_eval:
        raise RuntimeError(
            "Evaluation target count changed during FE."
        )

    X_train = train_tbl[FEATURES].copy()
    X_eval = eval_tbl[FEATURES].copy()

    y_train = train_tbl[TARGET_COL].to_numpy(dtype=float)
    y_eval = eval_tbl[TARGET_COL].to_numpy(dtype=float)

    # Record missingness before model-level imputation.
    diagnostics = pd.DataFrame({
        "feature": FEATURES,
        "train_missing": [
            int(X_train[c].isna().sum())
            for c in FEATURES
        ],
        "eval_missing": [
            int(X_eval[c].isna().sum())
            for c in FEATURES
        ],
        "train_unique_values": [
            int(X_train[c].nunique())
            for c in FEATURES
        ],
    })

    all_missing = [
        c for c in FEATURES
        if X_train[c].isna().all()
    ]

    if all_missing:
        raise ValueError(
            f"Completely missing training features: {all_missing}"
        )

    # Missingness indicators are determined from TRAIN only.
    missing_cols = [
        c for c in FEATURES
        if X_train[c].isna().any()
    ]

    for col in missing_cols:

        flag = col + "_isnan"

        X_train[flag] = (
            X_train[col].isna().astype("int8")
        )

        X_eval[flag] = (
            X_eval[col].isna().astype("int8")
        )

    # Train-only imputation.
    imputation_values = {}

    for col in FEATURES:

        if col in BINARY_FEATURES:

            value = float(
                X_train[col].mode().iloc[0]
            )

        else:

            value = float(
                X_train[col].median()
            )

        imputation_values[col] = value

        X_train[col] = X_train[col].fillna(value)
        X_eval[col] = X_eval[col].fillna(value)

    final_features = list(X_train.columns)

    X_train = X_train[final_features].astype(float)
    X_eval = X_eval[final_features].astype(float)

    if not np.isfinite(X_train.to_numpy()).all():
        raise ValueError(
            "Nonfinite training features remain."
        )

    if not np.isfinite(X_eval.to_numpy()).all():
        raise ValueError(
            "Nonfinite evaluation features remain."
        )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_eval": X_eval,
        "y_eval": y_eval,
        "target_cap": delay_cap,
        "features": final_features,
        "missingness_features": [
            c + "_isnan" for c in missing_cols
        ],
        "imputation_values": imputation_values,
        "diagnostics": diagnostics,
    }


# ============================================================
# 7. Random Forest hyperparameter sampling
# ============================================================

def sample_params(rng):

    mf_mode = rng.choice(
        ["sqrt", "log2", "float"]
    )

    max_features = (
        float(rng.uniform(0.3, 1.0))
        if mf_mode == "float"
        else str(mf_mode)
    )

    ms_mode = rng.choice(
        ["0.6", "0.8", "none"]
    )

    max_samples = (
        None
        if ms_mode == "none"
        else float(ms_mode)
    )

    return {
        "n_estimators": int(
            rng.randint(400, 900)
        ),
        "max_depth": int(
            rng.randint(6, 18)
        ),
        "min_samples_split": int(
            rng.randint(2, 12)
        ),
        "min_samples_leaf": int(
            rng.randint(2, 10)
        ),
        "max_features": max_features,
        "bootstrap": True,
        "max_samples": max_samples,
        "random_state": SEED,
        "n_jobs": -1,
    }


# ============================================================
# 8. Chronological CV partitions
# ============================================================

def chronological_folds(train_raw):
    """
    Split unique timestamps instead of individual rows.

    This prevents events sharing the same timestamp
    from appearing on opposite sides of a CV boundary.
    """

    timestamps = (
        train_raw[TIME_COL]
        .drop_duplicates()
        .sort_values()
        .to_numpy()
    )

    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS
    )

    folds = []

    for fold_id, (tr_idx, va_idx) in enumerate(
        splitter.split(timestamps),
        start=1,
    ):

        train_start = timestamps[tr_idx[0]]
        train_end = timestamps[tr_idx[-1]]

        val_start = timestamps[va_idx[0]]
        val_end = timestamps[va_idx[-1]]

        tr_raw = train_raw.loc[
            train_raw[TIME_COL].between(
                train_start,
                train_end,
            )
        ].copy()

        va_raw = train_raw.loc[
            train_raw[TIME_COL].between(
                val_start,
                val_end,
            )
        ].copy()

        folds.append(
            (fold_id, tr_raw, va_raw)
        )

    return folds


# ============================================================
# 9. Fold-wise random search
# ============================================================

def random_search(folds, output_dir):

    rng = np.random.RandomState(SEED)

    cached_folds = []

    # Feature engineering does not depend on RF parameters.
    # Prepare each fold once and reuse it across trials.
    print("\n--- Preparing CV Folds ---")

    for fold_id, tr_raw, va_raw in folds:

        logging.info(
            "Preparing CV fold %d/%d...",
            fold_id,
            N_SPLITS,
        )

        prepared = prepare_split(
            tr_raw,
            va_raw,
        )

        prepared["fold"] = fold_id
        prepared["train_end"] = str(
            tr_raw[TIME_COL].max()
        )
        prepared["validation_start"] = str(
            va_raw[TIME_COL].min()
        )
        prepared["validation_end"] = str(
            va_raw[TIME_COL].max()
        )

        cached_folds.append(prepared)

        print(
            f"Fold {fold_id}: "
            f"Train={len(prepared['y_train']):,} | "
            f"Validation={len(prepared['y_eval']):,} | "
            f"Cap={prepared['target_cap']:.2f}"
        )

    best_params = None
    best_cv_mae = float("inf")
    best_fold_results = None

    search_results = []

    print("\n--- Randomized Hyperparameter Search ---")

    for trial in range(1, N_TRIALS + 1):

        params = sample_params(rng)

        fold_results = []

        for fold in cached_folds:

            model = RandomForestRegressor(
                **params
            )

            model.fit(
                fold["X_train"],
                fold["y_train"],
            )

            pred = np.clip(
                model.predict(fold["X_eval"]),
                0,
                fold["target_cap"],
            )

            fold_mae = float(
                mean_absolute_error(
                    fold["y_eval"],
                    pred,
                )
            )

            fold_results.append({
                "fold": fold["fold"],
                "train_samples": len(
                    fold["y_train"]
                ),
                "validation_samples": len(
                    fold["y_eval"]
                ),
                "train_end": fold["train_end"],
                "validation_start": (
                    fold["validation_start"]
                ),
                "validation_end": (
                    fold["validation_end"]
                ),
                "target_cap_seconds": (
                    fold["target_cap"]
                ),
                "MAE": fold_mae,
            })

        scores = [
            row["MAE"]
            for row in fold_results
        ]

        cv_mae = float(np.mean(scores))
        cv_std = float(np.std(scores))

        search_results.append({
            "trial": trial,
            **params,
            "mean_cv_mae": cv_mae,
            "std_cv_mae": cv_std,
        })

        improved = cv_mae < best_cv_mae

        if improved:

            best_cv_mae = cv_mae
            best_params = params.copy()
            best_fold_results = fold_results

        print(
            f"Trial {trial:02d}/{N_TRIALS} | "
            f"CV MAE={cv_mae:.2f} sec | "
            f"Best={best_cv_mae:.2f} sec"
            + (" *" if improved else ""),
            flush=True,
        )

        # Save progress after each completed trial.
        pd.DataFrame(search_results).to_csv(
            output_dir / "random_search.csv",
            index=False,
        )

    pd.DataFrame(best_fold_results).to_csv(
        output_dir / "best_cv_folds.csv",
        index=False,
    )

    with (output_dir / "best_params.json").open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            best_params,
            f,
            indent=2,
            allow_nan=False,
        )

    print(f"\nBest CV MAE: {best_cv_mae:.2f} sec")
    print("Best parameters:", best_params)

    return best_params, best_cv_mae, cached_folds


# ============================================================
# 10. Fold-wise learning curve
# ============================================================

def build_learning_curve(
    folds,
    cached_folds,
    best_params,
    route_label,
    output_dir,
):
    """
    Refit FE and target caps at each training fraction.

    Validation remains chronologically after training.
    No final holdout observations are used.
    """

    results = []

    print("\n--- Learning Curve ---")

    for fraction in LEARNING_FRACTIONS:

        for fold_id, tr_raw, va_raw in folds:

            if np.isclose(fraction, 1.0):

                prepared = cached_folds[fold_id - 1]

            else:

                timestamps = (
                    tr_raw[TIME_COL]
                    .drop_duplicates()
                    .sort_values()
                    .to_numpy()
                )

                n_timestamps = max(
                    1,
                    int(len(timestamps) * fraction),
                )

                cutoff = timestamps[
                    n_timestamps - 1
                ]

                subset = tr_raw.loc[
                    tr_raw[TIME_COL] <= cutoff
                ].copy()

                prepared = prepare_split(
                    subset,
                    va_raw,
                )

            model = RandomForestRegressor(
                **best_params
            )

            model.fit(
                prepared["X_train"],
                prepared["y_train"],
            )

            train_pred = np.clip(
                model.predict(prepared["X_train"]),
                0,
                prepared["target_cap"],
            )

            val_pred = np.clip(
                model.predict(prepared["X_eval"]),
                0,
                prepared["target_cap"],
            )

            train_r2 = float(
                r2_score(
                    prepared["y_train"],
                    train_pred,
                )
            )

            val_r2 = float(
                r2_score(
                    prepared["y_eval"],
                    val_pred,
                )
            )

            results.append({
                "training_fraction": float(fraction),
                "fold": fold_id,
                "train_samples": len(
                    prepared["y_train"]
                ),
                "validation_samples": len(
                    prepared["y_eval"]
                ),
                "target_cap_seconds": (
                    prepared["target_cap"]
                ),
                "train_r2": train_r2,
                "validation_r2": val_r2,
            })

        print(
            f"Completed training fraction: "
            f"{fraction:.0%}",
            flush=True,
        )

    curve_df = pd.DataFrame(results)

    curve_df.to_csv(
        output_dir / "learning_curve_folds.csv",
        index=False,
    )

    summary = (
        curve_df.groupby("training_fraction")
        .agg(
            mean_train_samples=("train_samples", "mean"),
            train_r2_mean=("train_r2", "mean"),
            train_r2_std=("train_r2", "std"),
            validation_r2_mean=("validation_r2", "mean"),
            validation_r2_std=("validation_r2", "std"),
        )
        .reset_index()
    )

    summary.to_csv(
        output_dir / "learning_curve.csv",
        index=False,
    )

    x = summary["mean_train_samples"].to_numpy()
    train_mean = summary["train_r2_mean"].to_numpy()
    train_std = summary["train_r2_std"].to_numpy()

    val_mean = summary["validation_r2_mean"].to_numpy()
    val_std = summary["validation_r2_std"].to_numpy()

    plt.figure(figsize=(9, 6))

    plt.plot(
        x,
        train_mean,
        "o-",
        label="Training R²",
    )

    plt.plot(
        x,
        val_mean,
        "o-",
        label="Validation R²",
    )

    plt.fill_between(
        x,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.15,
    )

    plt.fill_between(
        x,
        val_mean - val_std,
        val_mean + val_std,
        alpha=0.15,
    )

    plt.xlabel("Mean Training Samples Across Folds")
    plt.ylabel("R² Score")

    plt.title(
        f"Random Forest — {route_label}\n"
        "Chronological Learning Curve"
    )

    plt.legend()
    plt.grid(alpha=0.25)

    save_figure(
        "01_learning_curve.png",
        output_dir,
    )


# ============================================================
# 11. Route-specific model
# ============================================================

def run_route(base_data, route_label):

    np.random.seed(SEED)

    route_name = ROUTES[route_label]

    output_dir = OUTPUT_ROOT / (
        route_label.upper().replace(" ", "_")
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = base_data.loc[
        base_data[ROUTE_COL].eq(route_name)
    ].copy()

    if df.empty:
        raise ValueError(
            f"No operational events for {route_name}"
        )

    print("\n" + "=" * 70)
    print(f"RANDOM FOREST — {route_label}")
    print(route_name)
    print("=" * 70)

    # ========================================================
    # 12. Fixed chronological holdout
    # ========================================================

    train_raw = df.loc[
        df[TIME_COL] < TEST_START
    ].copy()

    test_raw = df.loc[
        df[TIME_COL] >= TEST_START
    ].copy()

    if train_raw.empty or test_raw.empty:
        raise ValueError(
            "Empty chronological holdout partition."
        )

    print("\n--- Operational Dataset ---")
    print(f"Total events:    {len(df):,}")
    print(f"Training events: {len(train_raw):,}")
    print(f"Testing events:  {len(test_raw):,}")

    print(
        "Training missing delays:",
        f"{train_raw[TARGET_COL].isna().sum():,}",
    )

    print(
        "Testing missing delays:",
        f"{test_raw[TARGET_COL].isna().sum():,}",
    )

    print("\nTraining period:")
    print(
        f"{train_raw[TIME_COL].min()} "
        f"to {train_raw[TIME_COL].max()}"
    )

    print("\nTesting period:")
    print(
        f"{test_raw[TIME_COL].min()} "
        f"to {test_raw[TIME_COL].max()}"
    )

    # ========================================================
    # 13. Training-only hyperparameter search
    # ========================================================

    folds = chronological_folds(train_raw)

    best_params, best_cv_mae, cached_folds = (
        random_search(
            folds,
            output_dir,
        )
    )

    # ========================================================
    # 14. Final train/test feature engineering
    # ========================================================

    logging.info(
        "Preparing final holdout feature matrices..."
    )

    prepared = prepare_split(
        train_raw,
        test_raw,
    )

    X_train = prepared["X_train"]
    y_train = prepared["y_train"]

    X_test = prepared["X_eval"]
    y_test = prepared["y_eval"]

    delay_cap = prepared["target_cap"]

    print("\n--- Target Capping ---")
    print(f"Training target q99: {delay_cap:.2f} sec")

    print("\n--- Supervised Dataset ---")

    print(
        f"Total labeled stop events: "
        f"{len(y_train) + len(y_test):,}"
    )

    print(f"Training samples: {len(y_train):,}")
    print(f"Testing samples:  {len(y_test):,}")

    print("\n--- Feature Specification ---")
    print(f"Base features: {len(FEATURES)}")
    print(f"Final model inputs: {X_train.shape[1]}")

    print(
        "Missingness indicators:",
        prepared["missingness_features"],
    )

    print(f"Training matrix: {X_train.shape}")
    print(f"Testing matrix:  {X_test.shape}")

    print(
        prepared["diagnostics"].to_string(
            index=False
        )
    )

    prepared["diagnostics"].to_csv(
        output_dir / "feature_diagnostics.csv",
        index=False,
    )

    # ========================================================
    # 15. Final model fitting
    # ========================================================

    logging.info("Fitting final Random Forest...")

    final_model = RandomForestRegressor(
        **best_params
    )

    final_model.fit(
        X_train,
        y_train,
    )

    y_pred = np.clip(
        final_model.predict(X_test),
        0,
        delay_cap,
    )

    # ========================================================
    # 16. Holdout evaluation
    # ========================================================

    mae = float(
        mean_absolute_error(y_test, y_pred)
    )

    mse = float(
        mean_squared_error(y_test, y_pred)
    )

    rmse = float(np.sqrt(mse))

    r2 = float(
        r2_score(y_test, y_pred)
    )

    print("\n--- Holdout Performance ---")
    print(f"MAE:  {mae:.2f} sec")
    print(f"MSE:  {mse:.2f} sec²")
    print(f"RMSE: {rmse:.2f} sec")
    print(f"R²:   {r2:.4f}")

    signed_errors = y_pred - y_test
    absolute_errors = np.abs(signed_errors)

    percentiles = [50, 75, 90, 95, 99]

    error_percentiles = pd.DataFrame({
        "percentile": percentiles,
        "absolute_error_seconds": np.percentile(
            absolute_errors,
            percentiles,
        ),
    })

    print("\n--- Absolute Error Percentiles ---")

    print(
        error_percentiles.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    error_percentiles.to_csv(
        output_dir / "error_percentiles.csv",
        index=False,
    )

    metrics = {
        "model": "Random Forest",
        "route_label": route_label,
        "route_name": route_name,
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "target_cap_seconds": delay_cap,
        "best_cv_mae": best_cv_mae,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }

    pd.DataFrame([metrics]).to_csv(
        output_dir / "metrics.csv",
        index=False,
    )

    # ========================================================
    # 17. Save model configuration
    # ========================================================

    model_config = {
        "model": "Random Forest",
        "dataset": CSV_PATH.name,
        "route_label": route_label,
        "route_name": route_name,
        "random_seed": SEED,
        "test_start": str(TEST_START),
        "train_start": str(
            train_raw[TIME_COL].min()
        ),
        "train_end": str(
            train_raw[TIME_COL].max()
        ),
        "test_end": str(
            test_raw[TIME_COL].max()
        ),
        "valid_events": VALID_EVENTS,
        "target_events": STOP_TARGETS,
        "target_quantile": TARGET_QUANTILE,
        "target_cap_seconds": delay_cap,
        "evaluation_target": (
            "Nonnegative delay capped at training q99"
        ),
        "base_features": FEATURES,
        "model_features": prepared["features"],
        "missingness_features": (
            prepared["missingness_features"]
        ),
        "missingness_policy": "training_only",
        "numerical_imputation": "training_median",
        "binary_imputation": "training_mode",
        "imputation_values": (
            prepared["imputation_values"]
        ),
        "standardization": False,
        "cv_method": "TimeSeriesSplit",
        "cv_scope": "training_period_only",
        "cv_split_unit": "unique_timestamps",
        "cv_folds": N_SPLITS,
        "random_search_trials": N_TRIALS,
        "best_cv_mae": best_cv_mae,
        "best_params": best_params,
        "shap_sample_size": min(
            SHAP_SAMPLE_SIZE,
            len(X_test),
        ),
        "shap_output": (
            "Raw Random Forest prediction before clipping"
        ),
    }

    with (output_dir / "model_config.json").open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            model_config,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    # ========================================================
    # 18. Absolute error distribution
    # ========================================================

    plt.figure(figsize=(9, 5))

    plt.hist(
        absolute_errors,
        bins=50,
        color="steelblue",
        edgecolor="white",
        alpha=0.85,
    )

    plt.axvline(
        mae,
        color="red",
        linestyle="--",
        label=f"MAE = {mae:.2f} sec",
    )

    plt.xlabel("Absolute Error (sec)")
    plt.ylabel("Frequency")

    plt.title(
        f"Random Forest — {route_label}\n"
        "Absolute Error Distribution"
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.25)

    save_figure(
        "02_error_distribution.png",
        output_dir,
    )

    # ========================================================
    # 19. Absolute errors up to 600 sec
    # ========================================================

    within_600 = absolute_errors[
        absolute_errors <= 600
    ]

    above_600 = int(
        np.sum(absolute_errors > 600)
    )

    plt.figure(figsize=(9, 5))

    plt.hist(
        within_600,
        bins=50,
        range=(0, 600),
        color="steelblue",
        edgecolor="white",
        alpha=0.85,
    )

    if mae <= 600:

        plt.axvline(
            mae,
            color="red",
            linestyle="--",
            label=f"MAE = {mae:.2f} sec",
        )

        plt.legend(loc="upper center")

    plt.text(
        0.98,
        0.95,
        f"Errors above 600 sec: {above_600:,}",
        transform=plt.gca().transAxes,
        horizontalalignment="right",
        verticalalignment="top",
    )

    plt.xlabel("Absolute Error (sec)")
    plt.ylabel("Frequency")

    plt.title(
        f"Random Forest — {route_label}\n"
        "Absolute Error Distribution (0–600 sec)"
    )

    plt.grid(axis="y", alpha=0.25)

    save_figure(
        "03_error_distribution_600s.png",
        output_dir,
    )

    # ========================================================
    # 20. Predicted vs actual
    # ========================================================

    plt.figure(figsize=(7, 7))

    plt.scatter(
        y_test,
        y_pred,
        alpha=0.4,
        s=20,
        color="steelblue",
        edgecolors="none",
    )

    axis_max = max(
        float(y_test.max()),
        float(y_pred.max()),
        1.0,
    )

    plt.plot(
        [0, axis_max],
        [0, axis_max],
        "--",
        color="red",
        label="Perfect prediction",
    )

    plt.xlim(0, axis_max * 1.05)
    plt.ylim(0, axis_max * 1.05)

    plt.xlabel("Actual Delay (sec)")
    plt.ylabel("Predicted Delay (sec)")

    plt.title(
        f"Random Forest — {route_label}\n"
        "Predicted vs Actual Delay"
    )

    plt.text(
        0.05,
        0.95,
        f"MAE = {mae:.2f} sec\n"
        f"RMSE = {rmse:.2f} sec\n"
        f"R² = {r2:.4f}",
        transform=plt.gca().transAxes,
        verticalalignment="top",
        bbox={
            "boxstyle": "round",
            "facecolor": "white",
            "alpha": 0.9,
        },
    )

    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)

    save_figure(
        "04_predicted_vs_actual.png",
        output_dir,
    )

    # ========================================================
    # 21. Random Forest impurity-based importance
    # ========================================================

    importance = pd.DataFrame({
        "feature": X_train.columns,
        "importance": final_model.feature_importances_,
    }).sort_values(
        "importance",
        ascending=False,
    )

    importance.to_csv(
        output_dir / "feature_importance.csv",
        index=False,
    )

    print("\n--- Random Forest Feature Importance ---")

    print(
        importance.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    plot_importance = importance.sort_values(
        "importance"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        plot_importance["feature"],
        plot_importance["importance"],
        color="steelblue",
    )

    plt.xlabel("Mean Decrease in Impurity")

    plt.title(
        f"Random Forest — {route_label}\n"
        "Impurity-Based Feature Importance"
    )

    plt.grid(axis="x", alpha=0.25)

    save_figure(
        "05_feature_importance.png",
        output_dir,
    )

    # ========================================================
    # 22. SHAP explainability
    # ========================================================

    logging.info("Computing SHAP values...")

    # Deterministic holdout sample to limit RF SHAP runtime.
    X_shap = X_test.sample(
        n=min(SHAP_SAMPLE_SIZE, len(X_test)),
        random_state=SEED,
    )

    explainer = shap.TreeExplainer(
        final_model
    )

    shap_values = explainer(
        X_shap
    )

    shap_array = np.asarray(
        shap_values.values
    )

    shap_importance = pd.DataFrame({
        "feature": X_shap.columns,
        "mean_absolute_shap": np.abs(
            shap_array
        ).mean(axis=0),
    }).sort_values(
        "mean_absolute_shap",
        ascending=False,
    )

    shap_importance.to_csv(
        output_dir / "shap_importance.csv",
        index=False,
    )

    print("\n--- SHAP Feature Importance ---")

    print(
        shap_importance.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # SHAP global importance
    shap.plots.bar(
        shap_values,
        max_display=len(X_shap.columns),
        show=False,
    )

    plt.gcf().set_size_inches(10, 7)

    plt.title(
        f"Random Forest — {route_label}\n"
        "SHAP Feature Importance"
    )

    save_figure(
        "06_shap_importance.png",
        output_dir,
    )

    # SHAP summary
    shap.plots.beeswarm(
        shap_values,
        max_display=len(X_shap.columns),
        show=False,
    )

    plt.gcf().set_size_inches(10, 7)

    plt.title(
        f"Random Forest — {route_label}\n"
        "SHAP Summary"
    )

    save_figure(
        "07_shap_summary.png",
        output_dir,
    )

    # SHAP local explanation
    example = shap_values[0]

    shap.plots.waterfall(
        example,
        max_display=len(X_shap.columns),
        show=False,
    )

    plt.gcf().set_size_inches(10, 7)

    plt.title(
        f"Random Forest — {route_label}\n"
        "SHAP Local Explanation"
    )

    save_figure(
        "08_shap_waterfall.png",
        output_dir,
    )

    # Export local contributions without AVL identifiers.
    example_df = pd.DataFrame({
        "feature": X_shap.columns,
        "feature_value": (
            X_shap.iloc[0].to_numpy(dtype=float)
        ),
        "shap_value": shap_array[0],
    })

    example_df["base_value"] = float(
        np.asarray(example.base_values).item()
    )

    example_df["raw_prediction"] = float(
        final_model.predict(X_shap.iloc[[0]])[0]
    )

    example_df.to_csv(
        output_dir / "shap_example.csv",
        index=False,
    )

    # ========================================================
    # 23. Signed error distribution
    # ========================================================

    plt.figure(figsize=(9, 5))

    plt.hist(
        signed_errors,
        bins=50,
        color="steelblue",
        edgecolor="white",
        alpha=0.85,
    )

    plt.axvline(
        0,
        color="red",
        linestyle="--",
        label="Zero error",
    )

    plt.xlabel("Prediction Error (sec)")
    plt.ylabel("Frequency")

    plt.title(
        f"Random Forest — {route_label}\n"
        "Signed Error Distribution"
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.25)

    save_figure(
        "09_signed_error_distribution.png",
        output_dir,
    )

    # ========================================================
    # 24. Learning curve
    # ========================================================

    build_learning_curve(
        folds,
        cached_folds,
        best_params,
        route_label,
        output_dir,
    )

    print("\n--- Completed ---")

    print(
        f"Results saved to: {output_dir.resolve()}"
    )

    return metrics


# ============================================================
# 25. Main execution
# ============================================================

def main():

    if (
        selected_route_label != "All"
        and selected_route_label not in ROUTES
    ):

        raise ValueError(
            f"Invalid route selection: "
            f"{selected_route_label}"
        )

    base_data = load_data()

    if selected_route_label == "All":
        route_labels = list(ROUTES.keys())
    else:
        route_labels = [selected_route_label]

    all_metrics = []

    for route_label in route_labels:

        metrics = run_route(
            base_data,
            route_label,
        )

        all_metrics.append(metrics)

    summary_df = pd.DataFrame(all_metrics)

    print("\n" + "=" * 70)
    print("RANDOM FOREST — PERFORMANCE SUMMARY")
    print("=" * 70)

    print(
        summary_df[
            [
                "route_label",
                "train_samples",
                "test_samples",
                "best_cv_mae",
                "MAE",
                "MSE",
                "RMSE",
                "R2",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    if selected_route_label == "All":

        summary_df.to_csv(
            OUTPUT_ROOT / "all_routes_metrics.csv",
            index=False,
        )

        print(
            "\nCombined metrics saved to: "
            f"{OUTPUT_ROOT / 'all_routes_metrics.csv'}"
        )

    logging.info(
        "Random Forest evaluation completed."
    )


if __name__ == "__main__":
    main()
