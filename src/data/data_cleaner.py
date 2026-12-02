
from pathlib import Path
import re
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "support_tickets_humans_only.parquet"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

REPORT_DIR = PROJECT_ROOT / "reports" / "data_cleaning"

CLEANED_FILE = (
    PROCESSED_DIR
    / "support_tickets_cleaned.parquet"
)

CLEANING_LOG_FILE = (
    PROCESSED_DIR
    / "cleaning_log.csv"
)

CLEANING_SUMMARY_FILE = (
    REPORT_DIR
    / "cleaning_summary.txt"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Possible text columns containing customer descriptions.
TEXT_COLUMN_HINTS = [
    "description",
    "subject",
    "message",
    "summary",
    "comment",
    "text",
    "body",
]

# Timestamp columns: names containing these words will be parsed.
TIMESTAMP_HINTS = [
    "created_at",
    "updated_at",
    "resolved_at",
    "closed_at",
    "first_response_at",
    "timestamp",
    "date",
]

# Potential numeric columns based on names.
NUMERIC_COLUMN_HINTS = [
    "hours",
    "minutes",
    "days",
    "age",
    "tenure",
    "count",
    "score",
    "number",
    "reopen",
    "response_time",
    "resolution_time",
    "target",
    "margin",
]

# Common representations of missing values.
MISSING_TOKENS = {
    "",
    "na",
    "n/a",
    "nan",
    "none",
    "null",
    "unknown",
    "not available",
}

# Negative values in these types of columns are suspicious.
NON_NEGATIVE_HINTS = [
    "hours",
    "minutes",
    "days",
    "age",
    "tenure",
    "count",
    "response_time",
    "resolution_time",
    "reopen",
    "target",
]


# ============================================================
# 3. CREATE OUTPUT DIRECTORIES
# ============================================================

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 4. CLEANING LOG
# ============================================================

cleaning_log = []


def log_action(
    action,
    column,
    affected_rows,
    details
):

    cleaning_log.append(
        {
            "action": action,
            "column": column,
            "affected_rows": int(affected_rows),
            "details": details,
        }
    )


# ============================================================
# 5. LOAD DATASET
# ============================================================

def load_dataset():

    print("=" * 70)
    print("DATA CLEANING PIPELINE")
    print("=" * 70)

    if not RAW_FILE.exists():

        raise FileNotFoundError(
            f"Raw dataset not found:\n{RAW_FILE}\n\n"
            "Complete Module 6 before running this script."
        )

    print(f"Loading raw dataset: {RAW_FILE}")

    dataframe = pd.read_parquet(RAW_FILE)

    print("Dataset loaded successfully.")
    print(f"Rows: {len(dataframe):,}")
    print(f"Columns: {len(dataframe.columns)}")

    return dataframe


# ============================================================
# 6. REMOVE EXACT DUPLICATE ROWS
# ============================================================

def remove_exact_duplicates(dataframe):

    print("\nRemoving exact duplicate rows...")

    before_rows = len(dataframe)

    dataframe = dataframe.drop_duplicates(
        keep="first"
    ).copy()

    removed_rows = before_rows - len(dataframe)

    log_action(
        action="remove_exact_duplicates",
        column="ALL",
        affected_rows=removed_rows,
        details="Removed exact duplicate records; kept first occurrence."
    )

    print(f"Rows before: {before_rows:,}")
    print(f"Rows after : {len(dataframe):,}")
    print(f"Removed    : {removed_rows:,}")

    return dataframe


# ============================================================
# 7. CLEAN EMPTY VALUES
# ============================================================

def clean_empty_values(dataframe):

    print("\nCleaning empty and placeholder values...")

    total_replacements = 0

    object_columns = dataframe.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    for column in object_columns:

        series = dataframe[column]

        # Convert string values to Pandas string dtype
        series = series.astype("string")

        # Trim leading and trailing spaces
        trimmed = series.str.strip()

        trim_changes = int(
            (
                series.notna()
                & (series != trimmed)
            ).sum()
        )

        if trim_changes > 0:

            log_action(
                action="trim_whitespace",
                column=column,
                affected_rows=trim_changes,
                details="Removed leading and trailing whitespace."
            )

        # Convert known placeholders to missing values
        lowered = trimmed.str.lower()

        missing_mask = lowered.isin(
            MISSING_TOKENS
        )

        missing_replacements = int(
            missing_mask.sum()
        )

        trimmed = trimmed.mask(
            missing_mask,
            pd.NA
        )

        total_replacements += missing_replacements

        if missing_replacements > 0:

            log_action(
                action="replace_missing_tokens",
                column=column,
                affected_rows=missing_replacements,
                details=(
                    "Converted blank and common placeholder "
                    "strings to missing values."
                )
            )

        dataframe[column] = trimmed

    print(
        "Placeholder values converted to missing: "
        f"{total_replacements:,}"
    )

    return dataframe


# ============================================================
# 8. NORMALIZE TEXT WHITESPACE
# ============================================================

def normalize_text_whitespace(dataframe):

    print("\nNormalizing text whitespace...")

    object_columns = dataframe.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in object_columns:

        column_lower = column.lower()

        # Apply whitespace normalization to likely text fields.
        is_text_column = any(
            hint in column_lower
            for hint in TEXT_COLUMN_HINTS
        )

        if not is_text_column:

            continue

        series = dataframe[column].astype("string")

        normalized = series.str.replace(
            r"\s+",
            " ",
            regex=True
        ).str.strip()

        changed_count = int(
            (
                series.notna()
                & (series != normalized)
            ).sum()
        )

        dataframe[column] = normalized

        if changed_count > 0:

            log_action(
                action="normalize_text_whitespace",
                column=column,
                affected_rows=changed_count,
                details=(
                    "Normalized repeated whitespace and line breaks."
                )
            )

        print(
            f"{column}: normalized "
            f"{changed_count:,} rows"
        )

    return dataframe


# ============================================================
# 9. CONVERT TIMESTAMP COLUMNS
# ============================================================

def clean_timestamps(dataframe):

    print("\nCleaning timestamp columns...")

    timestamp_columns = []

    for column in dataframe.columns:

        column_lower = column.lower()

        if any(
            hint in column_lower
            for hint in TIMESTAMP_HINTS
        ):

            timestamp_columns.append(column)

    for column in timestamp_columns:

        original = dataframe[column]

        parsed = pd.to_datetime(
            original,
            errors="coerce",
            utc=True
        )

        invalid_count = int(
            (
                original.notna()
                & parsed.isna()
            ).sum()
        )

        dataframe[column] = parsed

        log_action(
            action="convert_timestamp",
            column=column,
            affected_rows=invalid_count,
            details=(
                "Converted to UTC datetime. "
                "Invalid non-missing timestamps became missing."
            )
        )

        print(
            f"{column}: invalid timestamps "
            f"{invalid_count:,}"
        )

    return dataframe


# ============================================================
# 10. CONVERT NUMERIC COLUMNS
# ============================================================

def clean_numeric_columns(dataframe):

    print("\nCleaning numeric columns...")

    numeric_columns = []

    for column in dataframe.columns:

        column_lower = column.lower()

        if any(
            hint in column_lower
            for hint in NUMERIC_COLUMN_HINTS
        ):

            numeric_columns.append(column)

    for column in numeric_columns:

        original = dataframe[column]

        converted = pd.to_numeric(
            original,
            errors="coerce"
        )

        invalid_count = int(
            (
                original.notna()
                & converted.isna()
            ).sum()
        )

        dataframe[column] = converted

        if invalid_count > 0:

            log_action(
                action="convert_numeric",
                column=column,
                affected_rows=invalid_count,
                details=(
                    "Non-numeric values converted to missing."
                )
            )

        print(
            f"{column}: non-numeric values "
            f"{invalid_count:,}"
        )

    return dataframe


# ============================================================
# 11. FLAG SUSPICIOUS NEGATIVE VALUES
# ============================================================

def flag_negative_values(dataframe):

    print("\nChecking suspicious negative values...")

    negative_records = []

    for column in dataframe.columns:

        column_lower = column.lower()

        if not any(
            hint in column_lower
            for hint in NON_NEGATIVE_HINTS
        ):

            continue

        numeric_values = pd.to_numeric(
            dataframe[column],
            errors="coerce"
        )

        negative_mask = (
            numeric_values < 0
        ).fillna(False)

        negative_count = int(
            negative_mask.sum()
        )

        if negative_count > 0:

            negative_records.append(
                {
                    "column": column,
                    "negative_count": negative_count,
                }
            )

            log_action(
                action="flag_negative_values",
                column=column,
                affected_rows=negative_count,
                details=(
                    "Negative values flagged for investigation. "
                    "Values were not automatically deleted."
                )
            )

            print(
                f"{column}: {negative_count:,} negative values"
            )

    negative_report = pd.DataFrame(
        negative_records,
        columns=[
            "column",
            "negative_count"
        ]
    )

    negative_report.to_csv(
        REPORT_DIR / "negative_values_report.csv",
        index=False
    )

    return negative_report


# ============================================================
# 12. DUPLICATE TICKET ID CHECK
# ============================================================

def check_duplicate_ids(dataframe):

    print("\nChecking duplicate ticket identifiers...")

    id_candidates = [
        column
        for column in dataframe.columns
        if column.lower() in [
            "ticket_id",
            "id",
            "issue_id",
        ]
    ]

    duplicate_report = []

    for column in id_candidates:

        duplicate_mask = dataframe[column].duplicated(
            keep=False
        )

        duplicate_count = int(
            dataframe[column].duplicated().sum()
        )

        print(
            f"{column}: duplicate entries "
            f"{duplicate_count:,}"
        )

        duplicate_report.append(
            {
                "column": column,
                "duplicate_count": duplicate_count,
                "rows_with_duplicate_id": int(
                    duplicate_mask.sum()
                ),
            }
        )

        # Do not delete duplicate identifiers automatically.
        log_action(
            action="check_duplicate_ids",
            column=column,
            affected_rows=duplicate_count,
            details=(
                "Duplicate identifiers reported but not removed. "
                "Requires dataset-specific investigation."
            )
        )

    report = pd.DataFrame(
        duplicate_report,
        columns=[
            "column",
            "duplicate_count",
            "rows_with_duplicate_id",
        ]
    )

    report.to_csv(
        REPORT_DIR / "duplicate_id_report.csv",
        index=False
    )

    return report


# ============================================================
# 13. CREATE CLEANING LOG
# ============================================================

def save_cleaning_log():

    print("\nSaving cleaning log...")

    log_dataframe = pd.DataFrame(
        cleaning_log,
        columns=[
            "action",
            "column",
            "affected_rows",
            "details",
        ]
    )

    log_dataframe.to_csv(
        CLEANING_LOG_FILE,
        index=False
    )

    print(f"Cleaning log saved: {CLEANING_LOG_FILE}")

    return log_dataframe


# ============================================================
# 14. CREATE CLEANING SUMMARY
# ============================================================

def save_cleaning_summary(
    original_dataframe,
    cleaned_dataframe,
    log_dataframe,
    negative_report,
    duplicate_report,
):

    print("\nCreating cleaning summary...")

    original_rows = len(original_dataframe)

    cleaned_rows = len(cleaned_dataframe)

    rows_removed = original_rows - cleaned_rows

    original_missing = int(
        original_dataframe.isna().sum().sum()
    )

    cleaned_missing = int(
        cleaned_dataframe.isna().sum().sum()
    )

    summary_lines = [
        "DATA CLEANING SUMMARY",
        "=" * 70,
        "",
        f"Original rows: {original_rows:,}",
        f"Cleaned rows: {cleaned_rows:,}",
        f"Rows removed: {rows_removed:,}",
        f"Original columns: {len(original_dataframe.columns)}",
        f"Cleaned columns: {len(cleaned_dataframe.columns)}",
        f"Original missing cells: {original_missing:,}",
        f"Cleaned missing cells: {cleaned_missing:,}",
        "",
        "CLEANING ACTIONS",
        "-" * 70,
    ]

    if log_dataframe.empty:

        summary_lines.append(
            "No cleaning actions recorded."
        )

    else:

        for _, row in log_dataframe.iterrows():

            summary_lines.append(
                f"{row['action']} | "
                f"{row['column']} | "
                f"{row['affected_rows']} | "
                f"{row['details']}"
            )

    summary_lines.extend(
        [
            "",
            "NEGATIVE VALUE REPORT",
            "-" * 70,
        ]
    )

    if negative_report.empty:

        summary_lines.append(
            "No suspicious negative values found."
        )

    else:

        for _, row in negative_report.iterrows():

            summary_lines.append(
                f"{row['column']}: "
                f"{row['negative_count']:,}"
            )

    summary_lines.extend(
        [
            "",
            "DUPLICATE IDENTIFIER REPORT",
            "-" * 70,
        ]
    )

    if duplicate_report.empty:

        summary_lines.append(
            "No recognized ID columns found."
        )

    else:

        for _, row in duplicate_report.iterrows():

            summary_lines.append(
                f"{row['column']}: "
                f"{row['duplicate_count']:,} duplicates"
            )

    summary_lines.extend(
        [
            "",
            "IMPORTANT",
            "-" * 70,
            "Raw data was not modified.",
            "Exact duplicate rows were removed.",
            "Duplicate identifiers were reported but retained.",
            "Negative numeric values were flagged, not deleted.",
            "Missing target labels were retained.",
            "This cleaning pipeline is conservative.",
        ]
    )

    with open(
        CLEANING_SUMMARY_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(summary_lines)
        )

    print(
        f"Cleaning summary saved: "
        f"{CLEANING_SUMMARY_FILE}"
    )


# ============================================================
# 15. SAVE CLEANED DATASET
# ============================================================

def save_cleaned_dataset(dataframe):

    print("\nSaving cleaned dataset...")

    dataframe.to_parquet(
        CLEANED_FILE,
        index=False
    )

    file_size_mb = (
        CLEANED_FILE.stat().st_size
        / (1024 * 1024)
    )

    print(f"Cleaned dataset saved: {CLEANED_FILE}")
    print(f"File size: {file_size_mb:.2f} MB")

    return CLEANED_FILE


# ============================================================
# 16. MAIN PIPELINE
# ============================================================

def main():

    # Load original data
    original_dataframe = load_dataset()

    # Create independent working copy
    dataframe = original_dataframe.copy()

    # Step 1: remove exact duplicates
    dataframe = remove_exact_duplicates(
        dataframe
    )

    # Step 2: clean blanks and placeholder values
    dataframe = clean_empty_values(
        dataframe
    )

    # Step 3: normalize likely text columns
    dataframe = normalize_text_whitespace(
        dataframe
    )

    # Step 4: parse timestamp fields
    dataframe = clean_timestamps(
        dataframe
    )

    # Step 5: convert numeric fields
    dataframe = clean_numeric_columns(
        dataframe
    )

    # Step 6: flag negative values
    negative_report = flag_negative_values(
        dataframe
    )

    # Step 7: report duplicate IDs without deleting
    duplicate_report = check_duplicate_ids(
        dataframe
    )

    # Step 8: save cleaning log
    log_dataframe = save_cleaning_log()

    # Step 9: save cleaned dataset
    save_cleaned_dataset(
        dataframe
    )

    # Step 10: save summary
    save_cleaning_summary(
        original_dataframe=original_dataframe,
        cleaned_dataframe=dataframe,
        log_dataframe=log_dataframe,
        negative_report=negative_report,
        duplicate_report=duplicate_report,
    )

    # Final verification
    print("\n" + "=" * 70)
    print("CLEANING PIPELINE COMPLETED")
    print("=" * 70)

    print(f"Original rows: {len(original_dataframe):,}")
    print(f"Cleaned rows : {len(dataframe):,}")
    print(f"Removed rows : {len(original_dataframe) - len(dataframe):,}")

    print("\nOutput files:")

    print(CLEANED_FILE)
    print(CLEANING_LOG_FILE)
    print(CLEANING_SUMMARY_FILE)


if __name__ == "__main__":
    main()
