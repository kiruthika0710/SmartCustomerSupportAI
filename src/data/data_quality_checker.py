
from pathlib import Path
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "support_tickets_humans_only.parquet"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "data_quality"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. EXPECTED COLUMNS AND QUALITY RULES
# ============================================================

ID_COLUMNS = ["ticket_id"]

TEXT_COLUMNS = [
    "issue_description",
    "category",
    "priority",
    "assigned_team",
]

TIMESTAMP_COLUMNS = [
    "created_at",
    "first_resolved_at",
    "resolved_at",
    "closed_at",
]

NON_NEGATIVE_COLUMNS = [
    "customer_age",
    "customer_tenure_months",
    "previous_tickets",
    "issue_complexity_score",
    "reopen_count",
    "first_response_time_hours",
    "resolution_time_hours",
    "paused_hours",
    "resolution_wallclock_hours",
    "sla_target_hours",
    "customer_satisfaction_score",
]

# Additional expected ranges
RANGE_RULES = {
    "customer_age": (0, 120),
    "customer_tenure_months": (0, 1200),
    "issue_complexity_score": (1, 10),
    "customer_satisfaction_score": (1, 5),
    "reopen_count": (0, None),
    "previous_tickets": (0, None),
    "first_response_time_hours": (0, None),
    "resolution_time_hours": (0, None),
    "paused_hours": (0, None),
    "resolution_wallclock_hours": (0, None),
    "sla_target_hours": (0, None),
}

TARGET_COLUMNS = [
    "category",
    "priority",
    "assigned_team",
    "sla_breached",
]


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_dataset():

    print("=" * 70)
    print("DATA QUALITY ASSESSMENT")
    print("=" * 70)

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            f"Dataset file not found:\n{DATA_FILE}\n\n"
            "Please complete Module 6 first."
        )

    print(f"Loading: {DATA_FILE}")

    dataframe = pd.read_parquet(DATA_FILE)

    print("Dataset loaded.")

    print(f"Rows: {len(dataframe):,}")
    print(f"Columns: {len(dataframe.columns)}")

    return dataframe


# ============================================================
# 4. MISSING VALUE QUALITY CHECK
# ============================================================

def check_missing_values(dataframe):

    print("\nChecking missing values...")

    report = pd.DataFrame(
        {
            "column": dataframe.columns,
            "missing_count": dataframe.isna().sum().values,
            "missing_percentage": (
                dataframe.isna().mean().values * 100
            ).round(2),
            "non_missing_count": dataframe.notna().sum().values,
        }
    )

    report = report.sort_values(
        by="missing_percentage",
        ascending=False
    )

    report.to_csv(
        REPORT_DIR / "missing_values_report.csv",
        index=False
    )

    print("\nTop 10 missing-value columns:")

    print(report.head(10).to_string(index=False))

    return report


# ============================================================
# 5. DUPLICATE RECORD CHECK
# ============================================================

def check_duplicates(dataframe):

    print("\nChecking duplicate records...")

    full_row_duplicates = int(
        dataframe.duplicated().sum()
    )

    duplicate_id_count = 0

    if "ticket_id" in dataframe.columns:

        duplicate_id_count = int(
            dataframe["ticket_id"].duplicated().sum()
        )

    report = {
        "total_rows": len(dataframe),
        "full_row_duplicates": full_row_duplicates,
        "duplicate_ticket_ids": duplicate_id_count,
    }

    print(f"Full-row duplicates: {full_row_duplicates:,}")
    print(f"Duplicate ticket IDs: {duplicate_id_count:,}")

    with open(
        REPORT_DIR / "duplicate_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("DUPLICATE QUALITY REPORT\n")
        file.write("=" * 50 + "\n")

        for key, value in report.items():

            file.write(f"{key}: {value}\n")

    return report


# ============================================================
# 6. EMPTY TEXT CHECK
# ============================================================

def check_empty_text(dataframe):

    print("\nChecking empty text and string values...")

    records = []

    text_like_columns = dataframe.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    for column in text_like_columns:

        series = dataframe[column]

        empty_count = int(
            series.fillna("").astype(str).str.strip().eq("").sum()
        )

        records.append(
            {
                "column": column,
                "empty_string_count": empty_count,
            }
        )

    report = pd.DataFrame(records)

    report.to_csv(
        REPORT_DIR / "empty_text_report.csv",
        index=False
    )

    if not report.empty:

        print(report.sort_values(
            "empty_string_count",
            ascending=False
        ).head(15).to_string(index=False))

    return report


# ============================================================
# 7. INVALID NUMERIC VALUES
# ============================================================

def check_numeric_ranges(dataframe):

    print("\nChecking numerical values and ranges...")

    records = []

    for column, (minimum, maximum) in RANGE_RULES.items():

        if column not in dataframe.columns:

            continue

        numeric_values = pd.to_numeric(
            dataframe[column],
            errors="coerce"
        )

        invalid_count = 0

        if minimum is not None:

            invalid_count += int(
                (numeric_values < minimum).fillna(False).sum()
            )

        if maximum is not None:

            invalid_count += int(
                (numeric_values > maximum).fillna(False).sum()
            )

        non_numeric_count = int(
            (
                dataframe[column].notna()
                & numeric_values.isna()
            ).sum()
        )

        records.append(
            {
                "column": column,
                "minimum_allowed": minimum,
                "maximum_allowed": maximum,
                "invalid_range_count": invalid_count,
                "non_numeric_count": non_numeric_count,
            }
        )

        print(
            f"{column}: "
            f"{invalid_count:,} invalid range values, "
            f"{non_numeric_count:,} non-numeric values"
        )

    report = pd.DataFrame(records)

    report.to_csv(
        REPORT_DIR / "numeric_quality_report.csv",
        index=False
    )

    return report


# ============================================================
# 8. TIMESTAMP QUALITY CHECK
# ============================================================

def check_timestamps(dataframe):

    print("\nChecking timestamp columns...")

    records = []

    parsed_timestamps = {}

    for column in TIMESTAMP_COLUMNS:

        if column not in dataframe.columns:

            continue

        parsed = pd.to_datetime(
            dataframe[column],
            errors="coerce",
            utc=True
        )

        parsed_timestamps[column] = parsed

        invalid_count = int(
            (
                dataframe[column].notna()
                & parsed.isna()
            ).sum()
        )

        missing_count = int(
            dataframe[column].isna().sum()
        )

        records.append(
            {
                "column": column,
                "missing_count": missing_count,
                "invalid_timestamp_count": invalid_count,
            }
        )

        print(
            f"{column}: "
            f"missing={missing_count:,}, "
            f"invalid={invalid_count:,}"
        )

    # Check whether resolution/closure occurs before ticket creation
    if (
        "created_at" in parsed_timestamps
        and "resolved_at" in parsed_timestamps
    ):

        created = parsed_timestamps["created_at"]
        resolved = parsed_timestamps["resolved_at"]

        resolved_before_created = int(
            (
                resolved.notna()
                & created.notna()
                & (resolved < created)
            ).sum()
        )

        print(
            "Resolved before created: "
            f"{resolved_before_created:,}"
        )

        records.append(
            {
                "column": "resolved_at_vs_created_at",
                "missing_count": 0,
                "invalid_timestamp_count": (
                    resolved_before_created
                ),
            }
        )

    report = pd.DataFrame(records)

    report.to_csv(
        REPORT_DIR / "timestamp_quality_report.csv",
        index=False
    )

    return report


# ============================================================
# 9. TARGET LABEL QUALITY CHECK
# ============================================================

def check_target_quality(dataframe):

    print("\nChecking target labels...")

    records = []

    for target in TARGET_COLUMNS:

        if target not in dataframe.columns:

            print(f"Target column not found: {target}")

            continue

        missing_count = int(
            dataframe[target].isna().sum()
        )

        unique_count = int(
            dataframe[target].nunique(dropna=True)
        )

        records.append(
            {
                "target": target,
                "missing_count": missing_count,
                "missing_percentage": round(
                    dataframe[target].isna().mean() * 100,
                    2
                ),
                "unique_classes": unique_count,
            }
        )

        print(
            f"{target}: "
            f"missing={missing_count:,}, "
            f"classes={unique_count}"
        )

    report = pd.DataFrame(records)

    report.to_csv(
        REPORT_DIR / "target_quality_report.csv",
        index=False
    )

    return report


# ============================================================
# 10. SLA QUALITY CHECK
# ============================================================

def check_sla_quality(dataframe):

    print("\nChecking SLA fields...")

    records = []

    sla_columns = [
        "sla_target_hours",
        "sla_breached",
        "sla_breach_margin",
    ]

    for column in sla_columns:

        if column not in dataframe.columns:

            print(f"Column not found: {column}")

            continue

        records.append(
            {
                "column": column,
                "missing_count": int(
                    dataframe[column].isna().sum()
                ),
                "unique_values": int(
                    dataframe[column].nunique(dropna=True)
                ),
            }
        )

    report = pd.DataFrame(records)

    report.to_csv(
        REPORT_DIR / "sla_quality_report.csv",
        index=False
    )

    # Validate breach labels against observed values
    if "sla_breached" in dataframe.columns:

        print("\nSLA breach label distribution:")

        print(
            dataframe["sla_breached"]
            .value_counts(dropna=False)
            .to_string()
        )

    # Negative breach margins can be valid depending on how
    # the dataset defines margin. We report them, not delete them.
    if "sla_breach_margin" in dataframe.columns:

        negative_margin_count = int(
            (
                dataframe["sla_breach_margin"] < 0
            ).fillna(False).sum()
        )

        print(
            "Negative SLA breach margins: "
            f"{negative_margin_count:,}"
        )

    return report


# ============================================================
# 11. QUALITY SUMMARY
# ============================================================

def create_quality_summary(
    dataframe,
    missing_report,
    duplicate_report,
    numeric_report,
    timestamp_report,
    target_report,
):

    print("\nCreating quality summary...")

    total_rows = len(dataframe)

    total_missing_cells = int(
        dataframe.isna().sum().sum()
    )

    total_cells = int(
        dataframe.shape[0] * dataframe.shape[1]
    )

    missing_percentage = (
        total_missing_cells / total_cells * 100
        if total_cells > 0
        else 0
    )

    duplicate_rows = duplicate_report[
        "full_row_duplicates"
    ]

    duplicate_ids = duplicate_report[
        "duplicate_ticket_ids"
    ]

    numeric_issues = (
        int(numeric_report["invalid_range_count"].sum())
        if not numeric_report.empty
        else 0
    )

    timestamp_issues = (
        int(timestamp_report["invalid_timestamp_count"].sum())
        if not timestamp_report.empty
        else 0
    )

    missing_target_labels = (
        int(target_report["missing_count"].sum())
        if not target_report.empty
        else 0
    )

    summary = {
        "total_rows": total_rows,
        "total_columns": len(dataframe.columns),
        "total_cells": total_cells,
        "total_missing_cells": total_missing_cells,
        "missing_cells_percentage": round(
            missing_percentage,
            2
        ),
        "full_row_duplicates": duplicate_rows,
        "duplicate_ticket_ids": duplicate_ids,
        "numeric_range_issues": numeric_issues,
        "timestamp_issues": timestamp_issues,
        "missing_target_labels": missing_target_labels,
    }

    # A simple transparent quality score.
    # It is not a standardized industry score.
    checks = [
        duplicate_rows == 0,
        duplicate_ids == 0,
        numeric_issues == 0,
        timestamp_issues == 0,
        missing_target_labels == 0,
    ]

    quality_score = (
        sum(checks) / len(checks) * 100
    )

    summary["quality_score"] = round(
        quality_score,
        2
    )

    summary["quality_score_definition"] = (
        "Percentage of five selected checks that have zero issues. "
        "This is a project-specific audit score, not an industry standard."
    )

    output_file = REPORT_DIR / "quality_summary.txt"

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("DATA QUALITY SUMMARY\n")
        file.write("=" * 70 + "\n\n")

        for key, value in summary.items():

            file.write(f"{key}: {value}\n")

    print("\n" + "=" * 70)
    print("DATA QUALITY SUMMARY")
    print("=" * 70)

    for key, value in summary.items():

        print(f"{key}: {value}")

    print(f"\nSummary saved: {output_file}")

    return summary


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    dataframe = load_dataset()

    missing_report = check_missing_values(dataframe)

    duplicate_report = check_duplicates(dataframe)

    empty_text_report = check_empty_text(dataframe)

    numeric_report = check_numeric_ranges(dataframe)

    timestamp_report = check_timestamps(dataframe)

    target_report = check_target_quality(dataframe)

    sla_report = check_sla_quality(dataframe)

    quality_summary = create_quality_summary(
        dataframe=dataframe,
        missing_report=missing_report,
        duplicate_report=duplicate_report,
        numeric_report=numeric_report,
        timestamp_report=timestamp_report,
        target_report=target_report,
    )

    print("\n" + "=" * 70)
    print("DATA QUALITY ASSESSMENT COMPLETED")
    print("=" * 70)

    print(f"\nReports location: {REPORT_DIR}")


if __name__ == "__main__":
    main()
