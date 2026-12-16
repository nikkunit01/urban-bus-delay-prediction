"""
Merge raw AMT Genoa AVL files into a single dataset.

The script:
    - Reads raw vendor CSV files.
    - Validates the expected 28-column schema.
    - Removes accidental header rows.
    - Preserves source-file information.
    - Parses and validates timestamps.
    - Sorts all records chronologically.
    - Exports the merged dataset and an audit report.

No feature engineering, GTFS mapping or weather integration
is performed at this stage.
"""

from pathlib import Path
import pandas as pd


# ============================================================
# Configuration
# ============================================================

RAW_DATA_DIR = Path("data/raw")

OUTPUT_CSV = Path("merged_monthly_bus_data.csv")

AUDIT_DIR = Path("results/preprocessing")

FILE_PATTERN = "*.csv"

TIME_COL = "event date and time"

EXPECTED_COLUMNS = 28

# Protect the existing merged dataset.
OVERWRITE_OUTPUT = False


# ============================================================
# Canonical AMT vendor schema
# ============================================================

HEADERS = [
    "Bus id number",
    "event type",
    "event date and time",
    "Block number",
    "ID timetable version",
    "ID network version",
    "Trip sequence",
    "Stop ID",
    "AMT Bus stop code",
    "Stop name",
    "Path ID",
    "Number of passengers on board",
    "Value registered by odometer from the first stop of the trip",
    "Value registered by odometer from the last stop",
    "Delay",
    "Time since the departure of the trip",
    "Time since the last stop made",
    "Passengers got on from door 1",
    "Passengers got off from door 1",
    "Passengers got on from door 2",
    "Passengers got off from door 2",
    "Passengers got on from door 3",
    "Passengers got off from door 3",
    "Passengers got on from door 4",
    "Passengers got off from door 4",
    "Delay in minutes. If negative it is advance time",
    "Time from the departure of the trip (min)",
    "Time from the last stop (min)"
]


# ============================================================
# Read and validate an individual raw file
# ============================================================

def read_raw_csv(path):

    print(f"\nReading: {path.name}")

    # Automatic delimiter detection.
    # Preserve identifiers and original values as strings.
    df = pd.read_csv(
        path,
        header=None,
        sep=None,
        engine="python",
        dtype=str,
        on_bad_lines="error"
    )

    original_rows = len(df)
    detected_columns = df.shape[1]

    # Validate schema rather than silently truncating or padding.
    if detected_columns != EXPECTED_COLUMNS:
        raise ValueError(
            f"{path.name}: expected {EXPECTED_COLUMNS} columns, "
            f"but detected {detected_columns}."
        )

    df.columns = HEADERS

    # Remove accidental header rows.
    header_mask = (
        df[TIME_COL]
        .astype(str)
        .str.strip()
        .str.casefold()
        .eq(TIME_COL.casefold())
    )

    removed_headers = int(header_mask.sum())

    df = df.loc[~header_mask].copy()

    # Parse timestamps using day-first date conventions.
    df[TIME_COL] = pd.to_datetime(
        df[TIME_COL],
        errors="coerce",
        dayfirst=True
    )

    invalid_timestamps = int(df[TIME_COL].isna().sum())

    df = df.dropna(subset=[TIME_COL]).copy()

    if df.empty:
        raise ValueError(
            f"{path.name}: no valid records remain after validation."
        )

    # Preserve source-file traceability.
    df["source_file"] = path.name

    audit = {
        "Source_File": path.name,
        "Detected_Columns": detected_columns,
        "Original_Rows": original_rows,
        "Removed_Header_Rows": removed_headers,
        "Invalid_Timestamps": invalid_timestamps,
        "Retained_Rows": len(df),
        "First_Timestamp": df[TIME_COL].min(),
        "Last_Timestamp": df[TIME_COL].max()
    }

    print(f"  Original rows:       {original_rows:,}")
    print(f"  Detected columns:    {detected_columns}")
    print(f"  Removed headers:     {removed_headers:,}")
    print(f"  Invalid timestamps:  {invalid_timestamps:,}")
    print(f"  Retained rows:       {len(df):,}")

    return df, audit


# ============================================================
# Main merging pipeline
# ============================================================

def main():

    print("=" * 65)
    print("AMT GENOA — RAW AVL DATA MERGING")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Validate paths and configuration
    # --------------------------------------------------------

    if len(HEADERS) != EXPECTED_COLUMNS:
        raise ValueError("Canonical schema length is incorrect.")

    if not RAW_DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Raw data directory not found: "
            f"{RAW_DATA_DIR.resolve()}"
        )

    if OUTPUT_CSV.exists() and not OVERWRITE_OUTPUT:
        raise FileExistsError(
            f"Output already exists: {OUTPUT_CSV.resolve()}\n"
            "Choose a different output filename or explicitly "
            "enable OVERWRITE_OUTPUT."
        )

    files = sorted(
        path for path in RAW_DATA_DIR.glob(FILE_PATTERN)
        if path.is_file()
        and path.resolve() != OUTPUT_CSV.resolve()
    )

    if not files:
        raise FileNotFoundError(
            f"No matching CSV files found in "
            f"{RAW_DATA_DIR.resolve()}"
        )

    print(f"\nInput directory: {RAW_DATA_DIR.resolve()}")
    print(f"Files discovered: {len(files)}")

    # --------------------------------------------------------
    # 2. Read and validate all raw files
    # --------------------------------------------------------

    parts = []
    audit_records = []

    for path in files:

        try:
            df, audit = read_raw_csv(path)

        except Exception as exc:
            raise RuntimeError(
                f"Merge aborted because {path.name} "
                f"could not be processed.\n"
                "No new merged dataset was exported."
            ) from exc

        parts.append(df)
        audit_records.append(audit)

    # --------------------------------------------------------
    # 3. Combine and sort chronologically
    # --------------------------------------------------------

    print("\nCombining validated files...")

    merged = pd.concat(
        parts,
        ignore_index=True
    )

    del parts

    merged = (
        merged
        .sort_values(TIME_COL, kind="stable")
        .reset_index(drop=True)
    )

    audit_df = pd.DataFrame(audit_records)

    # --------------------------------------------------------
    # 4. Dataset validation
    # --------------------------------------------------------

    total_original = int(audit_df["Original_Rows"].sum())

    total_headers = int(
        audit_df["Removed_Header_Rows"].sum()
    )

    total_invalid = int(
        audit_df["Invalid_Timestamps"].sum()
    )

    expected_rows = (
        total_original
        - total_headers
        - total_invalid
    )

    if len(merged) != expected_rows:
        raise RuntimeError(
            "Row count validation failed."
        )

    if merged[TIME_COL].isna().any():
        raise RuntimeError(
            "Invalid timestamps remain in the merged dataset."
        )

    if not merged[TIME_COL].is_monotonic_increasing:
        raise RuntimeError(
            "Chronological sorting validation failed."
        )

    if list(merged.columns) != HEADERS + ["source_file"]:
        raise RuntimeError(
            "Final dataset schema validation failed."
        )

    # Diagnose exact duplicates without removing them.
    # Exclude source_file so duplicates across files are detected.
    duplicate_rows = int(
        merged.duplicated(
            subset=HEADERS,
            keep="first"
        ).sum()
    )

    unique_buses = merged["Bus id number"].nunique()

    unique_paths = merged["Path ID"].nunique()

    unique_stops = merged["AMT Bus stop code"].nunique()

    # --------------------------------------------------------
    # 5. Merge summary
    # --------------------------------------------------------

    summary = {
        "Files_Discovered": len(files),
        "Files_Merged": len(audit_records),
        "Original_Rows": total_original,
        "Removed_Header_Rows": total_headers,
        "Invalid_Timestamps": total_invalid,
        "Merged_Rows": len(merged),
        "Exact_Duplicate_Rows": duplicate_rows,
        "Unique_Buses": unique_buses,
        "Unique_Path_IDs": unique_paths,
        "Unique_AMT_Stop_Codes": unique_stops,
        "Final_Columns": len(merged.columns),
        "First_Timestamp": merged[TIME_COL].min(),
        "Last_Timestamp": merged[TIME_COL].max()
    }

    summary_df = pd.DataFrame([summary])

    # --------------------------------------------------------
    # 6. Export dataset and audit reports
    # --------------------------------------------------------

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    AUDIT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    merged.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8"
    )

    audit_df.to_csv(
        AUDIT_DIR / "raw_file_merge_audit.csv",
        index=False
    )

    summary_df.to_csv(
        AUDIT_DIR / "raw_merge_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # 7. Final report
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("MERGED DATASET SUMMARY")
    print("=" * 65)

    print(f"Files discovered:       {len(files):,}")
    print(f"Files merged:           {len(audit_records):,}")
    print(f"Original records:       {total_original:,}")
    print(f"Removed header rows:    {total_headers:,}")
    print(f"Invalid timestamps:     {total_invalid:,}")
    print(f"Final merged records:   {len(merged):,}")
    print(f"Exact duplicate rows:   {duplicate_rows:,}")
    print(f"Unique buses:           {unique_buses:,}")
    print(f"Unique Path IDs:        {unique_paths:,}")
    print(f"Unique AMT stop codes:  {unique_stops:,}")
    print(f"Final columns:          {len(merged.columns)}")

    print("\nStudy period:")
    print(f"  Start: {merged[TIME_COL].min()}")
    print(f"  End:   {merged[TIME_COL].max()}")

    print("\nValidation:")
    print("  [PASS] Expected schema")
    print("  [PASS] Row count consistency")
    print("  [PASS] Valid timestamps")
    print("  [PASS] Chronological ordering")

    print("\nNote: duplicate records were reported, not removed.")

    print("\nSaved outputs:")
    print(f"  {OUTPUT_CSV.resolve()}")
    print(f"  {AUDIT_DIR / 'raw_file_merge_audit.csv'}")
    print(f"  {AUDIT_DIR / 'raw_merge_summary.csv'}")

    print("\nRaw data merging completed successfully.")
    print("=" * 65)


if __name__ == "__main__":
    main()