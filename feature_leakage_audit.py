"""
Feature leakage audit for the AMT Genoa project.

Read-only diagnostic:
- Does not modify the processed dataset.
- Does not train or modify any predictive model.
- Tests historical feature causality and train/test isolation.
"""

import copy
import numpy as np
import pandas as pd

from Bus_data_cleaning_and_mapping import feature_engineering


# ============================================================
# Configuration
# ============================================================

CSV_PATH = "monthly_processed_bus_data.csv"

TIME_COL = "event date and time"
TARGET_COL = "Delay(sec)"
EVENT_COL = "event type (EN)"

TEST_START = pd.Timestamp("2023-10-10 00:00:00")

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

HISTORY_FEATURES = [
    "Lag_1_Delay",
    "Lag_2_Delay",
    "LagMean_3",
    "LagStd_3",
]

AUDIT_FEATURES = HISTORY_FEATURES + [
    "Route_Progress",
    "Beeline_Dist_From_Prev_m",
]


# ============================================================
# Load data
# ============================================================

print("Loading dataset...")

df = pd.read_csv(CSV_PATH, low_memory=False)

df[TIME_COL] = pd.to_datetime(
    df[TIME_COL], errors="coerce"
)

df[TARGET_COL] = pd.to_numeric(
    df[TARGET_COL], errors="coerce"
).replace([np.inf, -np.inf], np.nan)

df = df.dropna(subset=[TIME_COL])

df = df.loc[
    df["Route_Name"].isin(ROUTES.values())
    & df[EVENT_COL].isin(VALID_EVENTS)
].copy()

df = df.sort_values(
    TIME_COL, kind="mergesort"
).reset_index(drop=True)

print(f"Operational events: {len(df):,}")


# ============================================================
# Comparison helper
# ============================================================

def check_features(before, after, indices, features, label):

    a = before.loc[indices, features].to_numpy(dtype=float)
    b = after.loc[indices, features].to_numpy(dtype=float)

    passed = np.allclose(
        a,
        b,
        rtol=0,
        atol=1e-8,
        equal_nan=True,
    )

    print(f"{label}: {'PASS' if passed else 'FAIL'}")

    if not passed:
        for i, feature in enumerate(features):
            changed = ~np.isclose(
                a[:, i],
                b[:, i],
                rtol=0,
                atol=1e-8,
                equal_nan=True,
            )

            if changed.any():
                print(
                    f"  {feature}: "
                    f"{changed.sum():,} changed rows"
                )

    return passed


# ============================================================
# Route-level audit
# ============================================================

for route_label, route_name in ROUTES.items():

    print("\n" + "=" * 65)
    print(f"{route_label}: {route_name}")
    print("=" * 65)

    route_df = df.loc[
        df["Route_Name"].eq(route_name)
    ].copy()

    train_raw = route_df.loc[
        route_df[TIME_COL] < TEST_START
    ].copy()

    test_raw = route_df.loc[
        route_df[TIME_COL] >= TEST_START
    ].copy()

    train_targets = train_raw.loc[
        train_raw[EVENT_COL].isin(STOP_TARGETS),
        TARGET_COL,
    ].dropna()

    delay_cap = train_targets.clip(lower=0).quantile(0.99)

    train_raw[TARGET_COL] = train_raw[TARGET_COL].clip(
        lower=0, upper=delay_cap
    )

    test_raw[TARGET_COL] = test_raw[TARGET_COL].clip(
        lower=0, upper=delay_cap
    )

    print(f"Training events: {len(train_raw):,}")
    print(f"Testing events:  {len(test_raw):,}")
    print(f"Training target cap: {delay_cap:.2f} sec")

    # Fit feature engineering exclusively on training data.
    train_fe, upstream_cap, delay_map, route_params = (
        feature_engineering(train_raw, is_train=True)
    )

    params_snapshot = copy.deepcopy(route_params)
    delay_map_snapshot = delay_map.copy(deep=True)

    def transform_test(data):
        result, _, _, _ = feature_engineering(
            data,
            upstream_norm_cap=upstream_cap,
            avg_delay_lookup=delay_map,
            route_params=route_params,
            is_train=False,
        )
        return result

    test_fe = transform_test(test_raw)

    # Select a labeled stop with previous delay history.
    candidates = test_fe.loc[
        test_fe[EVENT_COL].isin(STOP_TARGETS)
        & test_fe[TARGET_COL].notna()
        & test_fe["Lag_1_Delay"].ne(-1)
        & test_fe["Lag_2_Delay"].ne(-1)
    ].sort_values(TIME_COL)

    if candidates.empty:
        print("SKIPPED: No suitable labeled stop found.")
        continue

    selected_idx = candidates.index[len(candidates) // 2]

    selected_time = test_fe.loc[selected_idx, TIME_COL]
    selected_trip = test_fe.loc[selected_idx, "Bus_Trip_ID"]

    print(f"Selected event: {selected_time}")

    # --------------------------------------------------------
    # TEST 1: Current target independence
    # --------------------------------------------------------

    modified = test_raw.copy()

    modified.loc[selected_idx, TARGET_COL] += 1000

    modified_fe = transform_test(modified)

    check_features(
        test_fe,
        modified_fe,
        [selected_idx],
        AUDIT_FEATURES,
        "TEST 1 - Current target independence",
    )

    # --------------------------------------------------------
    # TEST 2: Future target independence
    # --------------------------------------------------------

    modified = test_raw.copy()

    future_mask = (
        modified[TIME_COL] > selected_time
    ) & modified[TARGET_COL].notna()

    modified.loc[future_mask, TARGET_COL] += 1000

    modified_fe = transform_test(modified)

    earlier_indices = test_fe.index[
        test_fe[TIME_COL] <= selected_time
    ]

    check_features(
        test_fe,
        modified_fe,
        earlier_indices,
        AUDIT_FEATURES,
        "TEST 2 - Future target independence",
    )

    # --------------------------------------------------------
    # TEST 3: Trip isolation
    # --------------------------------------------------------

    modified = test_raw.copy()

    trip_indices = test_fe.index[
        test_fe["Bus_Trip_ID"].eq(selected_trip)
        & test_fe[TARGET_COL].notna()
    ]

    modified.loc[trip_indices, TARGET_COL] += 1000

    modified_fe = transform_test(modified)

    other_trip_indices = test_fe.index[
        test_fe["Bus_Trip_ID"].ne(selected_trip)
    ]

    check_features(
        test_fe,
        modified_fe,
        other_trip_indices,
        AUDIT_FEATURES,
        "TEST 3 - Trip isolation",
    )

    # --------------------------------------------------------
    # TEST 4: Training artifact isolation
    # --------------------------------------------------------

    pd.testing.assert_series_equal(
        delay_map,
        delay_map_snapshot,
    )

    def compare_params(a, b):

        if isinstance(a, dict):
            return (
                isinstance(b, dict)
                and a.keys() == b.keys()
                and all(
                    compare_params(a[k], b[k])
                    for k in a
                )
            )

        if pd.isna(a) and pd.isna(b):
            return True

        return a == b

    unchanged = compare_params(
        route_params,
        params_snapshot,
    )

    print(
        "TEST 4 - Training artifact isolation: "
        f"{'PASS' if unchanged else 'FAIL'}"
    )

    # --------------------------------------------------------
    # TEST 5: Identical timestamps within trips
    # --------------------------------------------------------

    ordered = test_fe.sort_values(
        ["Bus_Trip_ID", TIME_COL],
        kind="mergesort",
    ).copy()

    same_timestamp = ordered.duplicated(
        subset=["Bus_Trip_ID", TIME_COL],
        keep=False,
    )

    labeled_stops = (
        ordered[EVENT_COL].isin(STOP_TARGETS)
        & ordered[TARGET_COL].notna()
    )

    # Count earlier observed delays at the same timestamp.
    observed = ordered[TARGET_COL].notna().astype(int)

    previous_same_time = (
        observed.groupby(
            [
                ordered["Bus_Trip_ID"],
                ordered[TIME_COL],
            ]
        ).cumsum() - observed
    )

    potentially_affected = (
        labeled_stops & previous_same_time.gt(0)
    )

    print("\nTEST 5 - Identical timestamp diagnostic")

    print(
        "Events sharing a trip timestamp: "
        f"{same_timestamp.sum():,}"
    )

    print(
        "Labeled stops sharing a trip timestamp: "
        f"{(same_timestamp & labeled_stops).sum():,}"
    )

    print(
        "Labeled stops with an earlier observed delay "
        "at the same timestamp: "
        f"{potentially_affected.sum():,}"
    )

    print(
        f"Total labeled test stops: "
        f"{labeled_stops.sum():,}"
    )


print("\n" + "=" * 65)
print("AUDIT COMPLETED")
print("No dataset or model files were modified.")
print("=" * 65)