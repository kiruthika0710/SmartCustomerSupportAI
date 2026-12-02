from pathlib import Path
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

CLEANED_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "support_tickets_cleaned.parquet"
)

CLEANING_LOG_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaning_log.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "data_validation"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def save_csv(dataframe, filename):
    """Save a DataFrame into the validation report folder."""

    output_path = REPORT_DIR / filename
    dataframe.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")


def find_id_column(dataframe):
    """Find a likely ticket identifier column."""

    candidates = [
        "ticket_id",
        "id",
        "issue_id",
        "ticketid",
        "issueid",
    ]

    lower_columns = {
        column.lower(): column
        for column in dataframe.columns
    }

    for candidate in candidates:
        if candidate in lower_columns:
            return lower_columns[candidate]

    return None


def find_target_columns(dataframe):
    """Find likely ML target columns."""

    target_keywords = [
        "priority",
        "severity",
        "category",
        "assigned_team",
        "team",
        "sla_breached",
        "sla_violation",
        "breached",
    ]

    targets = []

    for column in dataframe.columns:
        column_lower = column.lower()

        if any(
            keyword in column_lower
            for keyword in target_keywords
        ):
            targets.append(column)

    return targets


# ============================================================
# 3. LOAD DATASETS
# ============================================================

def load_datasets():

    print("=" * 70)
    print("MODULE 10 - DATA CLEANING VALIDATION")
    print("=" * 70)

    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Raw dataset not found:\n{RAW_FILE}"
        )

    if not CLEANED_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found:\n{CLEANED_FILE}\n\n"
            "Please complete Module 9 and run data_cleaner.py first."
        )

    print("\nLoading raw dataset...")

    raw_df = pd.read_parquet(RAW_FILE)

    print("Loading cleaned dataset...")

    cleaned_df = pd.read_parquet(CLEANED_FILE)

    print("\nDatasets loaded successfully.")

    return raw_df, cleaned_df


# ============================================================
# 4. DATASET SIZE COMPARISON
# ============================================================

def compare_dataset_sizes(raw_df, cleaned_df):

    print("\n" + "=" * 70)
    print("DATASET SIZE COMPARISON")
    print("=" * 70)

    raw_rows, raw_columns = raw_df.shape
    cleaned_rows, cleaned_columns = cleaned_df.shape

    removed_rows = raw_rows - cleaned_rows

    if raw_rows > 0:
        row_retention = (
            cleaned_rows / raw_rows
        ) * 100
    else:
        row_retention = 0

    results = pd.DataFrame([
        {
            "dataset": "Raw Dataset",
            "rows": raw_rows,
            "columns": raw_columns,
        },
        {
            "dataset": "Cleaned Dataset",
            "rows": cleaned_rows,
            "columns": cleaned_columns,
        },
    ])

    save_csv(results, "dataset_size_comparison.csv")

    print(f"Raw rows: {raw_rows:,}")
    print(f"Cleaned rows: {cleaned_rows:,}")
    print(f"Rows removed: {removed_rows:,}")
    print(f"Raw columns: {raw_columns}")
    print(f"Cleaned columns: {cleaned_columns}")
    print(f"Row retention: {row_retention:.2f}%")

    return {
        "raw_rows": raw_rows,
        "cleaned_rows": cleaned_rows,
        "removed_rows": removed_rows,
        "raw_columns": raw_columns,
        "cleaned_columns": cleaned_columns,
        "row_retention": row_retention,
    }


# ============================================================
# 5. SCHEMA VALIDATION
# ============================================================

def validate_schema(raw_df, cleaned_df):

    print("\n" + "=" * 70)
    print("SCHEMA VALIDATION")
    print("=" * 70)

    raw_columns = set(raw_df.columns)
    cleaned_columns = set(cleaned_df.columns)

    missing_columns = raw_columns - cleaned_columns
    additional_columns = cleaned_columns - raw_columns

    schema_results = []

    for column in raw_df.columns:

        exists_in_cleaned = column in cleaned_columns

        schema_results.append({
            "column": column,
            "exists_in_raw": True,
            "exists_in_cleaned": exists_in_cleaned,
            "status": (
                "PRESERVED"
                if exists_in_cleaned
                else "MISSING FROM CLEANED DATA"
            ),
        })

    for column in additional_columns:

        schema_results.append({
            "column": column,
            "exists_in_raw": False,
            "exists_in_cleaned": True,
            "status": "NEW COLUMN IN CLEANED DATA",
        })

    schema_df = pd.DataFrame(schema_results)

    save_csv(schema_df, "schema_validation.csv")

    print(f"Raw columns: {len(raw_columns)}")
    print(f"Cleaned columns: {len(cleaned_columns)}")
    print(f"Missing columns: {len(missing_columns)}")
    print(f"Additional columns: {len(additional_columns)}")

    if missing_columns:
        print("\nColumns missing from cleaned dataset:")

        for column in sorted(missing_columns):
            print(f" - {column}")

    if additional_columns:
        print("\nAdditional columns in cleaned dataset:")

        for column in sorted(additional_columns):
            print(f" - {column}")

    return missing_columns, additional_columns


# ============================================================
# 6. DUPLICATE VALIDATION
# ============================================================

def validate_duplicates(raw_df, cleaned_df):

    print("\n" + "=" * 70)
    print("DUPLICATE VALIDATION")
    print("=" * 70)

    raw_duplicates = int(raw_df.duplicated().sum())
    cleaned_duplicates = int(cleaned_df.duplicated().sum())

    raw_id_duplicates = 0
    cleaned_id_duplicates = 0
    id_column = find_id_column(raw_df)

    if id_column:

        if id_column in cleaned_df.columns:

            raw_id_duplicates = int(
                raw_df[id_column].duplicated().sum()
            )

            cleaned_id_duplicates = int(
                cleaned_df[id_column].duplicated().sum()
            )

        else:

            print(
                f"Warning: ID column '{id_column}' "
                "is missing from cleaned dataset."
            )

    results = pd.DataFrame([
        {
            "check": "Exact duplicate rows",
            "raw_count": raw_duplicates,
            "cleaned_count": cleaned_duplicates,
        },
        {
            "check": "Duplicate ticket IDs",
            "raw_count": raw_id_duplicates,
            "cleaned_count": cleaned_id_duplicates,
        },
    ])

    save_csv(results, "duplicate_comparison.csv")

    print(f"Raw exact duplicates: {raw_duplicates:,}")
    print(f"Cleaned exact duplicates: {cleaned_duplicates:,}")

    if id_column:
        print(f"ID column detected: {id_column}")
        print(f"Raw duplicate IDs: {raw_id_duplicates:,}")
        print(
            f"Cleaned duplicate IDs: "
            f"{cleaned_id_duplicates:,}"
        )
    else:
        print("No ticket ID column detected.")

    return {
        "raw_duplicates": raw_duplicates,
        "cleaned_duplicates": cleaned_duplicates,
        "id_column": id_column,
        "raw_id_duplicates": raw_id_duplicates,
        "cleaned_id_duplicates": cleaned_id_duplicates,
    }


# ============================================================
# 7. MISSING VALUE COMPARISON
# ============================================================

def compare_missing_values(raw_df, cleaned_df):

    print("\n" + "=" * 70)
    print("MISSING VALUE COMPARISON")
    print("=" * 70)

    all_columns = list(
        dict.fromkeys(
            list(raw_df.columns) +
            list(cleaned_df.columns)
        )
    )

    records = []

    for column in all_columns:

        raw_missing = (
            int(raw_df[column].isna().sum())
            if column in raw_df.columns
            else None
        )

        cleaned_missing = (
            int(cleaned_df[column].isna().sum())
            if column in cleaned_df.columns
            else None
        )

        raw_percentage = (
            (raw_missing / len(raw_df)) * 100
            if raw_missing is not None and len(raw_df) > 0
            else None
        )

        cleaned_percentage = (
            (cleaned_missing / len(cleaned_df)) * 100
            if cleaned_missing is not None
            and len(cleaned_df) > 0
            else None
        )

        records.append({
            "column": column,
            "raw_missing": raw_missing,
            "cleaned_missing": cleaned_missing,
            "raw_missing_percentage": raw_percentage,
            "cleaned_missing_percentage": cleaned_percentage,
        })

    missing_df = pd.DataFrame(records)

    save_csv(
        missing_df,
        "missing_values_before_after.csv"
    )

    raw_total_missing = int(raw_df.isna().sum().sum())
    cleaned_total_missing = int(
        cleaned_df.isna().sum().sum()
    )

    print(f"Raw missing cells: {raw_total_missing:,}")
    print(
        f"Cleaned missing cells: "
        f"{cleaned_total_missing:,}"
    )

    return raw_total_missing, cleaned_total_missing


# ============================================================
# 8. DATA TYPE COMPARISON
# ============================================================

def compare_data_types(raw_df, cleaned_df):

    print("\n" + "=" * 70)
    print("DATA TYPE COMPARISON")
    print("=" * 70)

    all_columns = list(
        dict.fromkeys(
            list(raw_df.columns) +
            list(cleaned_df.columns)
        )
    )

    records = []

    for column in all_columns:

        raw_type = (
            str(raw_df[column].dtype)
            if column in raw_df.columns
            else "NOT PRESENT"
        )

        cleaned_type = (
            str(cleaned_df[column].dtype)
            if column in cleaned_df.columns
            else "NOT PRESENT"
        )

        records.append({
            "column": column,
            "raw_dtype": raw_type,
            "cleaned_dtype": cleaned_type,
            "dtype_changed": raw_type != cleaned_type,
        })

    dtype_df = pd.DataFrame(records)

    save_csv(dtype_df, "data_type_comparison.csv")

    changed_count = int(
        dtype_df["dtype_changed"].sum()
    )

    print(f"Columns compared: {len(all_columns)}")
    print(f"Data type changes: {changed_count}")

    return dtype_df


# ============================================================
# 9. TARGET DISTRIBUTION COMPARISON
# ============================================================

def compare_target_distributions(raw_df, cleaned_df):

    print("\n" + "=" * 70)
    print("TARGET DISTRIBUTION COMPARISON")
    print("=" * 70)

    targets = find_target_columns(raw_df)

    if not targets:

        print(
            "No likely target columns detected. "
            "Check the dataset's actual column names."
        )

        return

    for target in targets:

        if target not in cleaned_df.columns:

            print(
                f"Skipping {target}: "
                "not present in cleaned dataset."
            )

            continue

        raw_counts = (
            raw_df[target]
            .value_counts(dropna=False)
        )

        cleaned_counts = (
            cleaned_df[target]
            .value_counts(dropna=False)
        )

        labels = set(raw_counts.index) | set(
            cleaned_counts.index
        )

        records = []

        for label in labels:

            records.append({
                "label": str(label),
                "raw_count": int(
                    raw_counts.get(label, 0)
                ),
                "cleaned_count": int(
                    cleaned_counts.get(label, 0)
                ),
            })

        distribution_df = pd.DataFrame(records)

        distribution_df = distribution_df.sort_values(
            "label"
        )

        safe_name = (
            target.lower()
            .replace(" ", "_")
            .replace("/", "_")
        )

        save_csv(
            distribution_df,
            f"target_{safe_name}_comparison.csv"
        )

        print(f"\nTarget: {target}")

        print(distribution_df.to_string(index=False))


# ============================================================
# 10. CLEANING LOG VALIDATION
# ============================================================

def validate_cleaning_log():

    print("\n" + "=" * 70)
    print("CLEANING LOG VALIDATION")
    print("=" * 70)

    if not CLEANING_LOG_FILE.exists():

        print("Cleaning log not found.")
        print(
            "This is not necessarily a failure, but "
            "Module 9 should be checked."
        )

        return None

    log_df = pd.read_csv(CLEANING_LOG_FILE)

    save_csv(log_df, "cleaning_log_validation.csv")

    print(f"Cleaning log records: {len(log_df):,}")
    print("\nCleaning log preview:")

    print(log_df.head(10).to_string(index=False))

    return log_df


# ============================================================
# 11. GENERATE FINAL VALIDATION REPORT
# ============================================================

def generate_summary(
    size_results,
    schema_results,
    duplicate_results,
    raw_missing,
    cleaned_missing,
    dtype_df,
    cleaning_log,
):

    report_path = (
        REPORT_DIR / "validation_summary.txt"
    )

    schema_missing, schema_additional = schema_results

    with open(report_path, "w", encoding="utf-8") as file:

        file.write("=" * 70 + "\n")
        file.write("MODULE 10 - DATA VALIDATION SUMMARY\n")
        file.write("=" * 70 + "\n\n")

        file.write("1. DATASET SIZE\n")
        file.write("-" * 50 + "\n")

        file.write(
            f"Raw rows: {size_results['raw_rows']:,}\n"
        )

        file.write(
            f"Cleaned rows: "
            f"{size_results['cleaned_rows']:,}\n"
        )

        file.write(
            f"Rows removed: "
            f"{size_results['removed_rows']:,}\n"
        )

        file.write(
            f"Row retention: "
            f"{size_results['row_retention']:.2f}%\n\n"
        )

        file.write("2. SCHEMA VALIDATION\n")
        file.write("-" * 50 + "\n")

        file.write(
            f"Missing columns: "
            f"{len(schema_missing)}\n"
        )

        file.write(
            f"Additional columns: "
            f"{len(schema_additional)}\n\n"
        )

        file.write("3. DUPLICATE VALIDATION\n")
        file.write("-" * 50 + "\n")

        file.write(
            f"Raw exact duplicates: "
            f"{duplicate_results['raw_duplicates']:,}\n"
        )

        file.write(
            f"Cleaned exact duplicates: "
            f"{duplicate_results['cleaned_duplicates']:,}\n"
        )

        file.write(
            f"Raw duplicate IDs: "
            f"{duplicate_results['raw_id_duplicates']:,}\n"
        )

        file.write(
            f"Cleaned duplicate IDs: "
            f"{duplicate_results['cleaned_id_duplicates']:,}\n\n"
        )

        file.write("4. MISSING VALUES\n")
        file.write("-" * 50 + "\n")

        file.write(
            f"Raw missing cells: {raw_missing:,}\n"
        )

        file.write(
            f"Cleaned missing cells: "
            f"{cleaned_missing:,}\n\n"
        )

        file.write("5. DATA TYPE VALIDATION\n")
        file.write("-" * 50 + "\n")

        file.write(
            f"Columns compared: {len(dtype_df)}\n"
        )

        file.write(
            f"Data type changes: "
            f"{int(dtype_df['dtype_changed'].sum())}\n\n"
        )

        file.write("6. CLEANING LOG\n")
        file.write("-" * 50 + "\n")

        if cleaning_log is not None:

            file.write(
                f"Cleaning log records: "
                f"{len(cleaning_log):,}\n"
            )

        else:

            file.write(
                "Cleaning log was not available.\n"
            )

        file.write("\n")
        file.write("7. VALIDATION INTERPRETATION\n")
        file.write("-" * 50 + "\n")

        if size_results["cleaned_rows"] <= 0:

            file.write(
                "WARNING: Cleaned dataset is empty.\n"
            )

        if schema_missing:

            file.write(
                "WARNING: Some raw columns are missing "
                "from the cleaned dataset.\n"
            )

        else:

            file.write(
                "All raw columns are preserved.\n"
            )

        if duplicate_results["cleaned_duplicates"] > 0:

            file.write(
                "WARNING: Exact duplicate rows remain "
                "in the cleaned dataset.\n"
            )

        else:

            file.write(
                "No exact duplicate rows remain.\n"
            )

        file.write(
            "\nNOTE: This report validates data changes. "
            "It does not automatically certify that the "
            "dataset is suitable for ML. Target leakage, "
            "label quality, temporal integrity and "
            "domain-specific rules must be evaluated "
            "in later modules.\n"
        )

    print(f"\nFinal report saved: {report_path}")


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    raw_df, cleaned_df = load_datasets()

    size_results = compare_dataset_sizes(
        raw_df,
        cleaned_df
    )

    schema_results = validate_schema(
        raw_df,
        cleaned_df
    )

    duplicate_results = validate_duplicates(
        raw_df,
        cleaned_df
    )

    raw_missing, cleaned_missing = (
        compare_missing_values(
            raw_df,
            cleaned_df
        )
    )

    dtype_df = compare_data_types(
        raw_df,
        cleaned_df
    )

    compare_target_distributions(
        raw_df,
        cleaned_df
    )

    cleaning_log = validate_cleaning_log()

    generate_summary(
        size_results,
        schema_results,
        duplicate_results,
        raw_missing,
        cleaned_missing,
        dtype_df,
        cleaning_log,
    )

    print("\n" + "=" * 70)
    print("MODULE 10 COMPLETED")
    print("=" * 70)

    print("\nGenerated validation reports:")

    for file in sorted(REPORT_DIR.iterdir()):

        if file.is_file():
            print(f" - {file.name}")

    print("\nNext step: review validation_summary.txt")


if __name__ == "__main__":
    main()