
from pathlib import Path
import pandas as pd


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "support_tickets_humans_only.parquet"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "data_profile"

TARGET_REPORT_DIR = REPORT_DIR / "target_distributions"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
TARGET_REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. TARGET COLUMNS
# ==========================================================

TARGET_COLUMNS = [
    "category",
    "priority",
    "assigned_team",
    "sla_breached",
]


# ==========================================================
# 3. COLUMN DESCRIPTION DICTIONARY
# ==========================================================

COLUMN_DESCRIPTIONS = {
    "ticket_id": "Unique identifier assigned to a support ticket",
    "created_at": "Timestamp when the ticket was created",
    "issue_description": "Text description of the customer's issue",
    "category": "Category or type of support issue",
    "priority": "Priority level assigned to the support ticket",
    "assigned_team": "Support team assigned to handle the ticket",
    "sla_target_hours": "Target time allowed for ticket handling",
    "sla_breached": "Indicates whether the ticket breached its SLA",
    "resolution_time_hours": "Actual time taken to resolve the ticket",
    "issue_complexity_score": "Score representing ticket complexity",
}


# ==========================================================
# 4. LOAD DATA
# ==========================================================

def load_dataset():

    print("=" * 70)
    print("DATASET LOADING")
    print("=" * 70)

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Run the Module 6 download script first."
        )

    print(f"Loading dataset: {DATA_FILE}")

    dataframe = pd.read_parquet(DATA_FILE)

    print("Dataset loaded successfully.")

    return dataframe


# ==========================================================
# 5. BASIC DATASET INFORMATION
# ==========================================================

def inspect_basic_information(dataframe):

    print("\n" + "=" * 70)
    print("BASIC DATASET INFORMATION")
    print("=" * 70)

    rows, columns = dataframe.shape

    print(f"Total rows    : {rows:,}")
    print(f"Total columns : {columns}")

    print("\nColumn names:")

    for index, column in enumerate(dataframe.columns, start=1):

        print(f"{index}. {column}")

    print("\nData types:")

    print(dataframe.dtypes.to_string())

    print("\nFirst 5 records:")

    print(dataframe.head().to_string())


# ==========================================================
# 6. DATA DICTIONARY
# ==========================================================

def create_data_dictionary(dataframe):

    print("\nCreating data dictionary...")

    dictionary_records = []

    for column in dataframe.columns:

        dictionary_records.append(
            {
                "column_name": column,
                "data_type": str(dataframe[column].dtype),
                "description": COLUMN_DESCRIPTIONS.get(
                    column,
                    "Description requires further investigation"
                ),
                "non_null_count": int(
                    dataframe[column].notna().sum()
                ),
                "missing_count": int(
                    dataframe[column].isna().sum()
                ),
                "missing_percentage": round(
                    dataframe[column].isna().mean() * 100,
                    2
                ),
                "unique_values": int(
                    dataframe[column].nunique(dropna=True)
                ),
            }
        )

    dictionary_dataframe = pd.DataFrame(dictionary_records)

    output_file = REPORT_DIR / "data_dictionary.csv"

    dictionary_dataframe.to_csv(
        output_file,
        index=False
    )

    print(f"Data dictionary saved: {output_file}")

    return dictionary_dataframe


# ==========================================================
# 7. MISSING VALUE ANALYSIS
# ==========================================================

def analyze_missing_values(dataframe):

    print("\nAnalyzing missing values...")

    missing_dataframe = pd.DataFrame(
        {
            "column_name": dataframe.columns,
            "missing_count": dataframe.isna().sum().values,
            "missing_percentage": (
                dataframe.isna().mean().values * 100
            ).round(2),
            "non_missing_count": dataframe.notna().sum().values,
        }
    )

    missing_dataframe = missing_dataframe.sort_values(
        by="missing_percentage",
        ascending=False
    )

    output_file = REPORT_DIR / "missing_values.csv"

    missing_dataframe.to_csv(
        output_file,
        index=False
    )

    print(f"Missing-value report saved: {output_file}")

    print("\nTop 15 columns by missing values:")

    print(
        missing_dataframe.head(15).to_string(index=False)
    )

    return missing_dataframe


# ==========================================================
# 8. DUPLICATE ANALYSIS
# ==========================================================

def analyze_duplicates(dataframe):

    print("\n" + "=" * 70)
    print("DUPLICATE ANALYSIS")
    print("=" * 70)

    total_duplicates = int(dataframe.duplicated().sum())

    print(f"Full-row duplicates: {total_duplicates:,}")

    if "ticket_id" in dataframe.columns:

        duplicate_ticket_ids = int(
            dataframe["ticket_id"].duplicated().sum()
        )

        print(
            f"Duplicate ticket IDs: "
            f"{duplicate_ticket_ids:,}"
        )

    duplicate_report = {
        "total_rows": len(dataframe),
        "full_row_duplicates": total_duplicates,
    }

    if "ticket_id" in dataframe.columns:

        duplicate_report["duplicate_ticket_ids"] = (
            duplicate_ticket_ids
        )

    output_file = REPORT_DIR / "duplicate_analysis.txt"

    with open(output_file, "w", encoding="utf-8") as file:

        file.write("DUPLICATE ANALYSIS\n")
        file.write("=" * 50 + "\n")

        for key, value in duplicate_report.items():

            file.write(f"{key}: {value}\n")

    print(f"Duplicate report saved: {output_file}")


# ==========================================================
# 9. TARGET VARIABLE ANALYSIS
# ==========================================================

def analyze_target_variables(dataframe):

    print("\n" + "=" * 70)
    print("TARGET VARIABLE ANALYSIS")
    print("=" * 70)

    for target in TARGET_COLUMNS:

        if target not in dataframe.columns:

            print(f"\nTarget not found: {target}")

            continue

        print(f"\nTarget: {target}")

        target_series = dataframe[target]

        print(f"Missing values: {target_series.isna().sum():,}")

        distribution = target_series.value_counts(
            dropna=False
        )

        print(distribution.head(30).to_string())

        # Save target distribution
        target_distribution = (
            target_series.value_counts(dropna=False)
            .rename_axis("class")
            .reset_index(name="count")
        )

        target_distribution["percentage"] = (
            target_distribution["count"]
            / len(dataframe)
            * 100
        ).round(2)

        safe_target_name = target.replace("/", "_")

        output_file = (
            TARGET_REPORT_DIR
            / f"{safe_target_name}_distribution.csv"
        )

        target_distribution.to_csv(
            output_file,
            index=False
        )

        print(f"Distribution saved: {output_file}")


# ==========================================================
# 10. NUMERICAL SUMMARY
# ==========================================================

def create_numerical_summary(dataframe):

    print("\nCreating numerical summary...")

    numerical_dataframe = dataframe.select_dtypes(
        include="number"
    )

    if numerical_dataframe.empty:

        print("No numerical columns found.")

        return

    summary = numerical_dataframe.describe().T

    output_file = REPORT_DIR / "numerical_summary.csv"

    summary.to_csv(output_file)

    print(f"Numerical summary saved: {output_file}")

    print("\nNumerical summary:")

    print(summary.to_string())


# ==========================================================
# 11. CATEGORICAL SUMMARY
# ==========================================================

def create_categorical_summary(dataframe):

    print("\nCreating categorical summary...")

    categorical_dataframe = dataframe.select_dtypes(
        include=["object", "category", "bool"]
    )

    records = []

    for column in categorical_dataframe.columns:

        records.append(
            {
                "column_name": column,
                "unique_values": int(
                    dataframe[column].nunique(dropna=True)
                ),
                "most_frequent_value": (
                    dataframe[column].mode(dropna=True).iloc[0]
                    if not dataframe[column].mode(dropna=True).empty
                    else None
                ),
                "most_frequent_count": (
                    int(dataframe[column].value_counts().iloc[0])
                    if not dataframe[column].value_counts().empty
                    else 0
                ),
            }
        )

    summary_dataframe = pd.DataFrame(records)

    output_file = REPORT_DIR / "categorical_summary.csv"

    summary_dataframe.to_csv(
        output_file,
        index=False
    )

    print(f"Categorical summary saved: {output_file}")


# ==========================================================
# 12. SAVE OVERALL DATASET PROFILE
# ==========================================================

def save_dataset_profile(dataframe):

    print("\nSaving overall dataset profile...")

    output_file = REPORT_DIR / "dataset_profile.txt"

    with open(output_file, "w", encoding="utf-8") as file:

        file.write("SMART CUSTOMER SUPPORT DATASET PROFILE\n")
        file.write("=" * 70 + "\n\n")

        file.write(f"Dataset file: {DATA_FILE}\n")
        file.write(f"Total rows: {len(dataframe):,}\n")
        file.write(f"Total columns: {len(dataframe.columns)}\n")

        file.write(
            f"Full-row duplicates: "
            f"{int(dataframe.duplicated().sum()):,}\n"
        )

        file.write("\nCOLUMN INFORMATION\n")
        file.write("-" * 70 + "\n")

        for column in dataframe.columns:

            file.write(f"\nColumn: {column}\n")
            file.write(
                f"Data type: {dataframe[column].dtype}\n"
            )
            file.write(
                f"Missing: {dataframe[column].isna().sum():,}\n"
            )
            file.write(
                f"Unique: {dataframe[column].nunique(dropna=True):,}\n"
            )

    print(f"Profile saved: {output_file}")


# ==========================================================
# 13. MAIN EXECUTION
# ==========================================================

def main():

    dataframe = load_dataset()

    inspect_basic_information(dataframe)

    create_data_dictionary(dataframe)

    analyze_missing_values(dataframe)

    analyze_duplicates(dataframe)

    analyze_target_variables(dataframe)

    create_numerical_summary(dataframe)

    create_categorical_summary(dataframe)

    save_dataset_profile(dataframe)

    print("\n" + "=" * 70)
    print("MODULE 7 DATASET INSPECTION COMPLETED")
    print("=" * 70)

    print(f"\nReports saved under: {REPORT_DIR}")


if __name__ == "__main__":
    main()
