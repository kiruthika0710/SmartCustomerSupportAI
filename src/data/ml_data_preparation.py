from pathlib import Path
import json

import pandas as pd

from sklearn.model_selection import train_test_split


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "support_tickets_cleaned.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_ready"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "ml_readiness"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15


# ============================================================
# 2. TARGET COLUMN CONFIGURATION
# ============================================================

TARGET_ALIASES = {
    "priority": [
        "priority",
        "priority_label",
        "ticket_priority",
        "priority_level",
    ],

    "category": [
        "category",
        "category_label",
        "ticket_category",
        "issue_category",
    ],

    "assigned_team": [
        "assigned_team",
        "team",
        "team_name",
        "support_team",
        "department",
    ],

    "sla_breached": [
        "sla_breached",
        "sla_breached_label",
        "sla_violation",
        "sla_violation_label",
        "breached",
    ],
}


# ============================================================
# 3. COLUMN EXCLUSION RULES
# ============================================================

# IDs are not normally useful predictive features.
ID_EXACT_NAMES = {
    "id",
    "ticket_id",
    "issue_id",
    "request_id",
    "customer_id",
    "user_id",
    "case_id",
}

# These fields can reveal what happened after the ticket was created.
LEAKAGE_KEYWORDS = [
    "resolved_at",
    "resolution_date",
    "resolution_time",
    "resolution_duration",
    "closed_at",
    "closed_date",
    "completion_date",
    "completed_at",
    "actual_resolution",
    "actual_resolve",
    "actual_time",
    "resolution_status",
    "final_status",
    "outcome",
    "sla_breached",
    "sla_violation",
    "breached",
]

# These are prediction labels. We do not use other target labels
# to predict one target, as this may create target leakage.
ALL_TARGET_NAMES = set()

for aliases in TARGET_ALIASES.values():
    ALL_TARGET_NAMES.update(aliases)


# ============================================================
# 4. FIND TARGET COLUMNS
# ============================================================

def find_targets(df):

    detected = {}

    lower_columns = {
        column.lower(): column
        for column in df.columns
    }

    for task_name, aliases in TARGET_ALIASES.items():

        for alias in aliases:

            if alias.lower() in lower_columns:

                detected[task_name] = (
                    lower_columns[alias.lower()]
                )

                break

    return detected


# ============================================================
# 5. LOAD DATA
# ============================================================

def load_dataset():

    print("=" * 70)
    print("MODULE 11 - ML DATA PREPARATION")
    print("=" * 70)

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Cleaned dataset not found:\n{INPUT_FILE}\n\n"
            "Run Module 9 data_cleaner.py first."
        )

    print("\nLoading cleaned dataset...")

    df = pd.read_parquet(INPUT_FILE)

    print("Dataset loaded successfully.")

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    return df


# ============================================================
# 6. IDENTIFY FEATURE COLUMNS
# ============================================================

def identify_features(df, target_column):

    excluded_columns = set()

    for column in df.columns:

        column_lower = column.lower()

        # Exclude IDs
        if column_lower in ID_EXACT_NAMES:
            excluded_columns.add(column)

        # Exclude all prediction labels
        if column_lower in ALL_TARGET_NAMES:
            excluded_columns.add(column)

        # Exclude post-event / outcome leakage fields
        if any(
            keyword in column_lower
            for keyword in LEAKAGE_KEYWORDS
        ):
            excluded_columns.add(column)

    # Ensure current target cannot be used as feature
    excluded_columns.add(target_column)

    feature_columns = [
        column
        for column in df.columns
        if column not in excluded_columns
    ]

    return feature_columns, excluded_columns


# ============================================================
# 7. CLASS DISTRIBUTION REPORT
# ============================================================

def get_class_distribution(df, target_column):

    counts = (
        df[target_column]
        .value_counts(dropna=False)
        .reset_index()
    )

    counts.columns = [
        "class_label",
        "record_count",
    ]

    counts["class_label"] = (
        counts["class_label"].astype(str)
    )

    counts["percentage"] = (
        counts["record_count"]
        / len(df)
        * 100
    )

    return counts


# ============================================================
# 8. SPLITTING UTILITIES
# ============================================================

def can_stratify(series):

    counts = series.value_counts()

    # Need at least 2 examples in each class for stratification.
    return (
        len(counts) >= 2
        and counts.min() >= 2
    )


def split_dataset(df, target_column):

    # First split: 70% training, 30% temporary
    temporary_size = VALIDATION_SIZE + TEST_SIZE

    stratify_first = (
        df[target_column]
        if can_stratify(df[target_column])
        else None
    )

    train_df, temporary_df = train_test_split(
        df,
        test_size=temporary_size,
        random_state=RANDOM_STATE,
        stratify=stratify_first,
    )

    # Split temporary 30% into validation 15% and test 15%.
    # Relative split: 50% of the temporary dataset.
    stratify_second = (
        temporary_df[target_column]
        if can_stratify(temporary_df[target_column])
        else None
    )

    validation_df, test_df = train_test_split(
        temporary_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=stratify_second,
    )

    return train_df, validation_df, test_df


# ============================================================
# 9. PREPARE ONE ML TASK
# ============================================================

def prepare_task(
    original_df,
    task_name,
    target_column,
):

    print("\n" + "=" * 70)
    print(f"PREPARING TASK: {task_name.upper()}")
    print("=" * 70)

    # Remove rows where the prediction label is missing.
    task_df = original_df.copy()

    missing_target_count = int(
        task_df[target_column].isna().sum()
    )

    task_df = task_df.dropna(
        subset=[target_column]
    ).copy()

    # Remove empty string targets.
    if task_df[target_column].dtype == "object":

        task_df[target_column] = (
            task_df[target_column]
            .astype(str)
            .str.strip()
        )

        task_df = task_df[
            task_df[target_column] != ""
        ].copy()

    print(f"Target column: {target_column}")
    print(f"Rows before target filtering: {len(original_df):,}")
    print(f"Missing target rows: {missing_target_count:,}")
    print(f"Rows after target filtering: {len(task_df):,}")

    if len(task_df) < 20:

        print(
            "WARNING: Very small dataset for this task. "
            "ML evaluation may not be reliable."
        )

    feature_columns, excluded_columns = (
        identify_features(
            task_df,
            target_column,
        )
    )

    print(f"Feature columns: {len(feature_columns)}")
    print(f"Excluded columns: {len(excluded_columns)}")

    # Reports
    distribution = get_class_distribution(
        task_df,
        target_column,
    )

    task_report_dir = REPORT_DIR / task_name
    task_report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    distribution.to_csv(
        task_report_dir / "class_distribution.csv",
        index=False,
    )

    # Split the dataset.
    train_df, validation_df, test_df = (
        split_dataset(
            task_df,
            target_column,
        )
    )

    print("\nSplit results:")

    print(
        f"Training: {len(train_df):,} "
        f"({len(train_df) / len(task_df) * 100:.2f}%)"
    )

    print(
        f"Validation: {len(validation_df):,} "
        f"({len(validation_df) / len(task_df) * 100:.2f}%)"
    )

    print(
        f"Test: {len(test_df):,} "
        f"({len(test_df) / len(task_df) * 100:.2f}%)"
    )

    # Save each split.
    task_output_dir = OUTPUT_DIR / task_name
    task_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_df.to_parquet(
        task_output_dir / "train.parquet",
        index=False,
    )

    validation_df.to_parquet(
        task_output_dir / "validation.parquet",
        index=False,
    )

    test_df.to_parquet(
        task_output_dir / "test.parquet",
        index=False,
    )

    # Save feature list.
    feature_info = {
        "task": task_name,
        "target_column": target_column,
        "feature_columns": feature_columns,
        "excluded_columns": sorted(
            excluded_columns
        ),
        "train_rows": len(train_df),
        "validation_rows": len(validation_df),
        "test_rows": len(test_df),
        "total_rows": len(task_df),
        "class_count": int(
            task_df[target_column].nunique()
        ),
        "random_state": RANDOM_STATE,
    }

    with open(
        task_output_dir / "feature_config.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            feature_info,
            file,
            indent=4,
            default=str,
        )

    # Save target distribution for each split.
    for split_name, split_df in [
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df),
    ]:

        split_distribution = (
            get_class_distribution(
                split_df,
                target_column,
            )
        )

        split_distribution.to_csv(
            task_report_dir
            / f"{split_name}_class_distribution.csv",
            index=False,
        )

    # Summary report
    summary = pd.DataFrame([
        {
            "task": task_name,
            "target_column": target_column,
            "total_records": len(task_df),
            "train_records": len(train_df),
            "validation_records": len(validation_df),
            "test_records": len(test_df),
            "feature_count": len(feature_columns),
            "class_count": task_df[target_column].nunique(),
            "missing_target_removed": missing_target_count,
        }
    ])

    summary.to_csv(
        task_report_dir / "task_summary.csv",
        index=False,
    )

    print(f"\nSaved datasets to: {task_output_dir}")

    return summary


# ============================================================
# 10. GLOBAL ML READINESS REPORT
# ============================================================

def generate_global_report(
    df,
    detected_targets,
    task_summaries,
):

    print("\n" + "=" * 70)
    print("GENERATING ML READINESS REPORT")
    print("=" * 70)

    report_file = (
        REPORT_DIR
        / "ml_readiness_summary.txt"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8",
    ) as file:

        file.write("=" * 70 + "\n")
        file.write("ML DATA READINESS SUMMARY\n")
        file.write("=" * 70 + "\n\n")

        file.write(
            f"Input dataset: {INPUT_FILE}\n"
        )

        file.write(
            f"Total records: {len(df):,}\n"
        )

        file.write(
            f"Total columns: {len(df.columns)}\n\n"
        )

        file.write("DETECTED TARGETS\n")
        file.write("-" * 50 + "\n")

        for task, target in detected_targets.items():

            file.write(
                f"{task}: {target}\n"
            )

        file.write("\nTASK SUMMARY\n")
        file.write("-" * 50 + "\n")

        if task_summaries:

            all_summaries = pd.concat(
                task_summaries,
                ignore_index=True,
            )

            file.write(
                all_summaries.to_string(
                    index=False
                )
            )

        else:

            file.write(
                "No ML tasks were prepared.\n"
            )

        file.write("\n\nIMPORTANT\n")
        file.write("-" * 50 + "\n")

        file.write(
            "These datasets are prepared for the next ML "
            "development stage. The current splits use "
            "random stratified splitting where possible. "
            "This does not automatically guarantee "
            "temporal or customer-level independence. "
            "A separate temporal evaluation strategy "
            "may be required before final model "
            "performance claims.\n"
        )

    print(f"Saved: {report_file}")


# ============================================================
# 11. MAIN
# ============================================================

def main():

    df = load_dataset()

    detected_targets = find_targets(df)

    print("\nDetected targets:")

    for task, target in detected_targets.items():

        print(f"{task}: {target}")

    if not detected_targets:

        print(
            "\nERROR: No supported target columns found."
        )

        print(
            "\nAvailable columns:"
        )

        for column in df.columns:
            print(f" - {column}")

        return

    task_summaries = []

    for task_name, target_column in (
        detected_targets.items()
    ):

        summary = prepare_task(
            original_df=df,
            task_name=task_name,
            target_column=target_column,
        )

        task_summaries.append(summary)

    generate_global_report(
        df,
        detected_targets,
        task_summaries,
    )

    print("\n" + "=" * 70)
    print("MODULE 11 COMPLETED")
    print("=" * 70)

    print("\nML-ready datasets created:")

    for task_name in detected_targets:

        task_folder = (
            OUTPUT_DIR / task_name
        )

        print(f"\n{task_name}:")

        if task_folder.exists():

            for file in sorted(
                task_folder.iterdir()
            ):

                print(f" - {file.name}")

    print("\nReadiness reports created:")
    print(REPORT_DIR)


if __name__ == "__main__":
    main()