"""Module 15 - Dataset Splitting for SmartCustomerSupportAI.

Splits the feature-selected dataset into train, validation and test partitions.
Uses chronological splitting when a suitable timestamp column is present; otherwise
uses stratified random splitting on the priority target when possible.
"""
from pathlib import Path
import warnings
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "selected_features" / "selected_features_dataset.parquet"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
REPORT_DIR = PROJECT_ROOT / "reports" / "dataset_splitting"

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_STATE = 42
TARGET_CANDIDATES = ["priority", "priority_label", "severity", "severity_label"]
TIMESTAMP_CANDIDATES = ["created_at", "creation_date", "created_date", "ticket_created_at", "timestamp"]


def find_column(columns, candidates):
    lower_map = {str(col).lower(): col for col in columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def main():
    print("\n" + "=" * 70)
    print("MODULE 15 - DATASET SPLITTING")
    print("=" * 70)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Module 14 output not found: {INPUT_FILE}\nRun Module 14 first.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading selected features dataset: {INPUT_FILE}")
    df = pd.read_parquet(INPUT_FILE)
    print(f"[INFO] Loaded rows: {len(df):,}")
    print(f"[INFO] Loaded columns: {len(df.columns)}")

    target_col = find_column(df.columns, TARGET_CANDIDATES)
    if target_col is None:
        raise ValueError(f"Could not find target column. Looked for: {TARGET_CANDIDATES}\nColumns: {list(df.columns)}")

    timestamp_col = find_column(df.columns, TIMESTAMP_CANDIDATES)
    print(f"[INFO] Target column: {target_col}")
    print(f"[INFO] Timestamp column candidate: {timestamp_col if timestamp_col else 'Not found'}")

    # Remove rows with missing target labels; supervised learning cannot use them.
    missing_target = int(df[target_col].isna().sum())
    if missing_target:
        print(f"[WARNING] Removing {missing_target:,} rows with missing target labels.")
        df = df.dropna(subset=[target_col]).copy()

    chronological = False
    if timestamp_col:
        parsed_dates = pd.to_datetime(df[timestamp_col], errors="coerce", utc=True)
        valid_ratio = float(parsed_dates.notna().mean()) if len(parsed_dates) else 0.0
        print(f"[INFO] Timestamp parse success: {valid_ratio:.1%}")
        if valid_ratio >= 0.80:
            chronological = True
            df = df.assign(_split_timestamp=parsed_dates).dropna(subset=["_split_timestamp"])
            df = df.sort_values("_split_timestamp", kind="mergesort").reset_index(drop=True)
        else:
            print("[WARNING] Timestamp parse quality below 80%; using stratified random splitting.")

    n = len(df)
    if n < 10:
        raise ValueError(f"Not enough labeled rows to split safely: {n}")

    if chronological:
        train_end = int(n * TRAIN_RATIO)
        val_end = int(n * (TRAIN_RATIO + VALIDATION_RATIO))
        train_df = df.iloc[:train_end].copy()
        validation_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()
        split_method = "chronological"
        train_df = train_df.drop(columns=["_split_timestamp"], errors="ignore")
        validation_df = validation_df.drop(columns=["_split_timestamp"], errors="ignore")
        test_df = test_df.drop(columns=["_split_timestamp"], errors="ignore")
    else:
        # Two-stage stratified split to obtain 70/15/15.
        stratify_main = df[target_col] if df[target_col].value_counts().min() >= 2 else None
        train_df, remainder_df = train_test_split(
            df, test_size=(VALIDATION_RATIO + TEST_RATIO), random_state=RANDOM_STATE,
            stratify=stratify_main
        )
        val_fraction_of_remainder = VALIDATION_RATIO / (VALIDATION_RATIO + TEST_RATIO)
        stratify_remainder = remainder_df[target_col] if remainder_df[target_col].value_counts().min() >= 2 else None
        validation_df, test_df = train_test_split(
            remainder_df, test_size=(1 - val_fraction_of_remainder), random_state=RANDOM_STATE,
            stratify=stratify_remainder
        )
        split_method = "stratified_random" if stratify_main is not None and stratify_remainder is not None else "random_fallback"

    # Write splits.
    split_paths = {
        "train": OUTPUT_DIR / "train.parquet",
        "validation": OUTPUT_DIR / "validation.parquet",
        "test": OUTPUT_DIR / "test.parquet",
    }
    train_df.to_parquet(split_paths["train"], index=False)
    validation_df.to_parquet(split_paths["validation"], index=False)
    test_df.to_parquet(split_paths["test"], index=False)

    # Split statistics and target distributions.
    total = len(train_df) + len(validation_df) + len(test_df)
    rows = []
    for split_name, split_df in [("train", train_df), ("validation", validation_df), ("test", test_df)]:
        rows.append({
            "split": split_name,
            "records": len(split_df),
            "percentage_of_total": round(len(split_df) / total * 100, 4) if total else 0,
            "target_column": target_col,
            "split_method": split_method,
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(REPORT_DIR / "split_summary.csv", index=False)

    target_distribution = pd.concat(
        [part[target_col].value_counts(normalize=True).rename(split_name).mul(100)
         for split_name, part in [("train", train_df), ("validation", validation_df), ("test", test_df)]],
        axis=1
    ).fillna(0).reset_index().rename(columns={"index": "target_class"})
    target_distribution.to_csv(REPORT_DIR / "target_distribution_by_split.csv", index=False)

    report_lines = [
        "MODULE 15 - DATASET SPLITTING SUMMARY",
        "=" * 60,
        f"Input file: {INPUT_FILE}",
        f"Rows after removing missing target: {total:,}",
        f"Target column: {target_col}",
        f"Timestamp column: {timestamp_col or 'Not detected'}",
        f"Split method: {split_method}",
        f"Train records: {len(train_df):,} ({len(train_df)/total*100:.2f}%)",
        f"Validation records: {len(validation_df):,} ({len(validation_df)/total*100:.2f}%)",
        f"Test records: {len(test_df):,} ({len(test_df)/total*100:.2f}%)",
        "",
        "Output files:",
        *[str(path) for path in split_paths.values()],
        str(REPORT_DIR / "split_summary.csv"),
        str(REPORT_DIR / "target_distribution_by_split.csv"),
    ]
    (REPORT_DIR / "dataset_splitting_summary.txt").write_text("\n".join(report_lines), encoding="utf-8")

    print("\n" + "=" * 70)
    print("SPLIT RESULTS")
    print("=" * 70)
    print(summary.to_string(index=False))
    print(f"\n[INFO] Split strategy: {split_method}")
    print("\n[INFO] Target distribution (%):")
    print(target_distribution.to_string(index=False))
    print("\n[INFO] Output datasets:")
    for path in split_paths.values():
        print(f"  - {path}")
    print(f"[INFO] Reports saved under: {REPORT_DIR}")
    print("\nMODULE 15 FINISHED SUCCESSFULLY")


if __name__ == "__main__":
    main()
