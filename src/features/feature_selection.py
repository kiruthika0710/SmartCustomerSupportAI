# ==============================================================
# MODULE 14 - FEATURE SELECTION & FEATURE IMPORTANCE
# Smart Customer Support Ticket Prioritization & SLA Risk System
# ==============================================================

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ==============================================================
# 1. PATHS
# ==============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ENGINEERED_DATA_FILE = (
    PROJECT_ROOT / "data" / "processed" / "features"
    / "support_tickets_engineered.parquet"
)
FEATURE_ONLY_FILE = (
    PROJECT_ROOT / "data" / "processed" / "features"
    / "engineered_features_only.parquet"
)
REPORT_DIR = PROJECT_ROOT / "reports" / "feature_selection"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "selected_features"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================
# 2. CONFIGURATION
# ==============================================================

RANDOM_STATE = 42
MAX_MODEL_SAMPLE = 100_000
TOP_FEATURES = 30
VARIANCE_THRESHOLD = 0.0
CORRELATION_THRESHOLD = 0.95
MAX_CORRELATION_FEATURES = 200
ANALYSIS_SAMPLE = 100_000

TARGET_CANDIDATES = [
    "priority", "priority_label", "ticket_priority",
    "severity", "severity_label", "ticket_severity",
    "category", "category_label", "ticket_category",
    "sla_breached", "sla_breached_label", "sla_breach",
    "sla_risk", "team", "assigned_team", "team_name",
    "routing_team",
]

LEAKAGE_HINTS = [
    "priority", "severity", "category", "sla_breach",
    "sla_breached", "breach", "resolution", "resolved",
    "closed", "outcome", "status", "assigned", "assignee",
    "team", "department", "escalation", "escalated",
    "response_time", "resolution_time", "duration",
]

ID_HINTS = [
    "ticket_id", "customer_id", "user_id", "request_id",
    "issue_id", "record_id", "project_id", "organization_id",
    "account_id", "identifier",
]

# Priority prediction: intake-only feature policy.
# Excludes lifecycle/outcome fields and direct SLA-target leakage.
PRIORITY_EXCLUDED_FEATURES = {
    "numeric_issue_complexity_score",
    "numeric_issue_complexity_score_missing",
    "numeric_reopen_count",
    "numeric_reopen_count_missing",
    "numeric_paused_hours",
    "numeric_paused_hours_missing",
    "numeric_sla_target_hours",
    "numeric_sla_target_hours_missing",
    "numeric_customer_satisfaction_score",
    "numeric_customer_satisfaction_score_missing",
}

# ==============================================================
# 3. LOGGING HELPERS
# ==============================================================

def print_section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def log(message):
    print(f"[INFO] {message}", flush=True)


# ==============================================================
# 4. TARGET DETECTION
# ==============================================================

def detect_targets(df):
    return [name for name in TARGET_CANDIDATES if name in df.columns]


def detect_primary_target(df):
    priority_order = [
        "priority", "priority_label", "ticket_priority",
        "severity", "severity_label", "ticket_severity",
        "category", "category_label", "ticket_category",
        "sla_breached", "sla_breached_label", "sla_breach",
        "sla_risk", "team", "assigned_team", "team_name",
        "routing_team",
    ]

    for target in priority_order:
        if target in df.columns:
            return target

    excluded_time_columns = {
        "created_hour", "created_day_of_week",
        "created_day_of_month", "created_month", "created_year",
    }
    for column in df.columns:
        name = str(column).lower()
        if any(word in name for word in ("priority", "severity", "category", "sla", "team")):
            if column not in excluded_time_columns:
                return column
    return None


# ==============================================================
# 5. LEAKAGE AND ID FILTERING
# ==============================================================

def is_leakage_feature(column):
    name = str(column).lower()
    return any(hint in name for hint in LEAKAGE_HINTS)


def is_id_feature(column):
    name = str(column).lower()
    return (
        name == "id"
        or name.endswith("_id")
        or any(hint in name for hint in ID_HINTS)
    )


def filter_safe_features(feature_df):
    safe_columns = [
        col for col in feature_df.columns
        if not is_leakage_feature(col) and not is_id_feature(col)
    ]
    removed = [col for col in feature_df.columns if col not in safe_columns]
    log(f"Excluded {len(removed)} columns as possible leakage/IDs.")
    if removed:
        log(f"Excluded columns: {removed[:30]}")
    return feature_df.loc[:, safe_columns].copy()


def filter_priority_features(feature_df):
    excluded = [
        col for col in feature_df.columns
        if str(col).lower() in PRIORITY_EXCLUDED_FEATURES
    ]
    filtered = feature_df.drop(columns=excluded).copy()
    log(f"Priority-specific intake policy excluded {len(excluded)} features.")
    if excluded:
        log(f"Priority-specific exclusions: {excluded}")
    return filtered


# ==============================================================
# 6. FEATURE QUALITY REPORT
# ==============================================================

def analyze_feature_quality(feature_df):
    print_section("FEATURE QUALITY ANALYSIS")
    rows = []

    for column in feature_df.columns:
        series = feature_df[column]
        missing = int(series.isna().sum())
        try:
            unique_count = int(series.nunique(dropna=True))
        except TypeError:
            unique_count = int(series.astype("string").nunique(dropna=True))

        variance = np.nan
        if pd.api.types.is_numeric_dtype(series):
            variance = float(series.var()) if unique_count > 1 else 0.0

        rows.append({
            "feature": column,
            "dtype": str(series.dtype),
            "missing_count": missing,
            "missing_percentage": (missing / max(len(series), 1)) * 100,
            "unique_values": unique_count,
            "variance": variance,
            "constant": unique_count <= 1,
        })

    report = pd.DataFrame(rows)
    path = REPORT_DIR / "feature_quality_analysis.csv"
    report.to_csv(path, index=False)
    log(f"Feature quality report saved: {path}")
    return report


# ==============================================================
# 7. CONSTANT FEATURE REMOVAL
# ==============================================================

def remove_constant_features(feature_df):
    print_section("CONSTANT FEATURE DETECTION")
    constants = []

    for column in feature_df.columns:
        if feature_df[column].nunique(dropna=True) <= 1:
            constants.append(column)

    kept = [column for column in feature_df.columns if column not in constants]
    pd.DataFrame({"constant_feature": constants}).to_csv(
        REPORT_DIR / "constant_features.csv", index=False
    )
    log(f"Constant features found: {len(constants)}")
    return feature_df.loc[:, kept].copy(), constants


# ==============================================================
# 8. DUPLICATE FEATURE CANDIDATES (SAMPLE-BASED)
# ==============================================================

def detect_duplicate_features(feature_df):
    print_section("DUPLICATE FEATURE DETECTION")

    if feature_df.empty:
        duplicate_df = pd.DataFrame(columns=["feature_1", "feature_2", "verification"])
        duplicate_df.to_csv(REPORT_DIR / "duplicate_features.csv", index=False)
        return duplicate_df

    sample_size = min(ANALYSIS_SAMPLE, len(feature_df))
    sample_df = feature_df.sample(n=sample_size, random_state=RANDOM_STATE)
    signatures = {}
    duplicate_pairs = []

    for column in sample_df.columns:
        hashed = pd.util.hash_pandas_object(sample_df[column], index=False)
        signature = int(hashed.sum())

        if signature in signatures:
            previous = signatures[signature]
            # Confirm equality on the sample to reduce hash-collision risk.
            if sample_df[previous].equals(sample_df[column]):
                duplicate_pairs.append({
                    "feature_1": previous,
                    "feature_2": column,
                    "verification": "equal_on_sample_only",
                })
        else:
            signatures[signature] = column

    duplicate_df = pd.DataFrame(
        duplicate_pairs,
        columns=["feature_1", "feature_2", "verification"],
    )
    duplicate_df.to_csv(REPORT_DIR / "duplicate_features.csv", index=False)
    log(f"Duplicate feature candidates: {len(duplicate_df)}")
    log("These are verified only on the sampled rows, not the full dataset.")
    return duplicate_df


# ==============================================================
# 9. CORRELATION ANALYSIS
# ==============================================================

def analyze_correlations(feature_df):
    print_section("CORRELATION ANALYSIS")

    numeric_df = feature_df.select_dtypes(include=["number", "bool"])

    if numeric_df.shape[1] < 2:
        log("Not enough numeric columns for correlation analysis.")
        empty = pd.DataFrame(columns=["feature_1", "feature_2", "correlation"])
        empty.to_csv(REPORT_DIR / "high_correlation_features.csv", index=False)
        return empty

    if len(numeric_df) > ANALYSIS_SAMPLE:
        log(f"Sampling {ANALYSIS_SAMPLE:,} rows for correlation analysis.")
        numeric_df = numeric_df.sample(
            n=ANALYSIS_SAMPLE, random_state=RANDOM_STATE
        )

    if numeric_df.shape[1] > MAX_CORRELATION_FEATURES:
        log(
            f"Restricting correlation calculation to first "
            f"{MAX_CORRELATION_FEATURES} numeric features."
        )
        numeric_df = numeric_df.iloc[:, :MAX_CORRELATION_FEATURES]

    correlation_matrix = numeric_df.corr()
    correlation_matrix.to_csv(REPORT_DIR / "feature_correlation_matrix.csv")
    log("Correlation matrix saved.")

    columns = correlation_matrix.columns
    pairs = []
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            value = correlation_matrix.iloc[i, j]
            if pd.notna(value) and abs(value) >= CORRELATION_THRESHOLD:
                pairs.append({
                    "feature_1": columns[i],
                    "feature_2": columns[j],
                    "correlation": float(value),
                })

    correlation_df = pd.DataFrame(
        pairs, columns=["feature_1", "feature_2", "correlation"]
    )
    correlation_df.to_csv(REPORT_DIR / "high_correlation_features.csv", index=False)
    log(f"Highly correlated feature pairs (threshold={CORRELATION_THRESHOLD}): {len(pairs)}")
    return correlation_df


# ==============================================================
# 10. TARGET PREPARATION
# ==============================================================

def prepare_target(df, target_column):
    target = df[target_column].astype("string").str.strip()

    valid_mask = (
        target.notna()
        & target.ne("")
        & target.ne("nan")
        & target.ne("None")
    )

    cleaned_target = target.loc[valid_mask].astype(str)
    encoder = LabelEncoder()
    encoded_target = encoder.fit_transform(cleaned_target)

    return valid_mask, encoded_target, encoder


# ==============================================================
# 11. RANDOM FOREST FEATURE IMPORTANCE
# ==============================================================

def calculate_feature_importance(feature_df, target_series, target_name):
    print_section(f"FEATURE IMPORTANCE - {target_name}")

    if feature_df.empty:
        log("No feature columns available.")
        return pd.DataFrame(columns=["feature", "importance", "importance_rank"])

    X = feature_df.copy()
    for column in X.columns:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Drop constant columns, including columns that became constant after coercion.
    selector = VarianceThreshold(threshold=VARIANCE_THRESHOLD)
    try:
        X_array = selector.fit_transform(X)
    except ValueError:
        log("All features are constant; cannot calculate feature importance.")
        return pd.DataFrame(columns=["feature", "importance", "importance_rank"])

    selected_columns = X.columns[selector.get_support()].tolist()
    X = pd.DataFrame(X_array, columns=selected_columns, index=X.index)
    log(f"Features used: {X.shape[1]}")

    # Align target to feature indices.
    y = target_series.loc[X.index]

    # Random sample for model runtime/memory.
    if len(X) > MAX_MODEL_SAMPLE:
        log(f"Sampling {MAX_MODEL_SAMPLE:,} records for Random Forest.")
        sample_indices = X.sample(
            n=MAX_MODEL_SAMPLE, random_state=RANDOM_STATE
        ).index
        X = X.loc[sample_indices]
        y = y.loc[sample_indices]

    counts = y.value_counts()
    eligible_classes = counts[counts >= 2].index
    keep_mask = y.isin(eligible_classes)
    X = X.loc[keep_mask]
    y = y.loc[keep_mask]

    if y.nunique() < 2 or len(y) < 10:
        log("Insufficient examples/classes for feature importance.")
        return pd.DataFrame(columns=["feature", "importance", "importance_rank"])

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=y,
        )
    except ValueError as exc:
        log(f"Train/test split failed: {exc}")
        return pd.DataFrame(columns=["feature", "importance", "importance_rank"])

    log("Training Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    importance_df["importance_rank"] = importance_df.index + 1
    output_path = REPORT_DIR / f"feature_importance_{target_name}.csv"
    importance_df.to_csv(output_path, index=False)
    log(f"Feature importance saved: {output_path}")

    print("\nTOP 20 FEATURES")
    print(importance_df.head(20).to_string(index=False))
    return importance_df


# ==============================================================
# 12. SELECT TOP FEATURES
# ==============================================================

def select_top_features(importance_df, top_n=TOP_FEATURES):
    if importance_df.empty:
        return []
    return importance_df.head(top_n)["feature"].tolist()


# ==============================================================
# 13. SAVE SELECTED DATASET
# ==============================================================

def save_selected_dataset(combined_df, feature_df, selected_features, target_column):
    print_section("SAVING SELECTED FEATURES")

    if not selected_features:
        log("No selected features; selected dataset will not be saved.")
        return None

    output_df = feature_df.loc[:, selected_features].copy()

    # Align using index, not positional values.
    if target_column and target_column in combined_df.columns:
        output_df[target_column] = combined_df[target_column].reindex(output_df.index)

    output_path = OUTPUT_DIR / "selected_features_dataset.parquet"
    output_df.to_parquet(output_path, index=False, compression="snappy")
    log(f"Selected feature dataset saved: {output_path}")
    return output_path


# ==============================================================
# 14. SUMMARY REPORT
# ==============================================================

def create_summary(
    original_features,
    safe_features,
    selected_features,
    constant_features,
    duplicate_features,
    importance_df,
    target_column,
    start_time,
):
    lines = [
        "=" * 70,
        "MODULE 14 - FEATURE SELECTION SUMMARY",
        "=" * 70,
        f"Original feature count: {len(original_features):,}",
        f"Safe feature count: {len(safe_features):,}",
        f"Constant feature count: {len(constant_features):,}",
        f"Sample-based duplicate candidates: {len(duplicate_features):,}",
        f"Selected feature count: {len(selected_features):,}",
        f"Primary target: {target_column}",
        f"Elapsed time: {time.time() - start_time:.2f} seconds",
        "",
        "Selected features:",
    ]
    lines.extend([f" - {name}" for name in selected_features])
    lines.extend(["", "Top feature importance:"])

    if not importance_df.empty:
        for _, row in importance_df.head(20).iterrows():
            lines.append(f" - {row['feature']}: {row['importance']:.6f}")

    lines.append("=" * 70)
    return "\n".join(lines)


# ==============================================================
# 15. MAIN WORKFLOW
# ==============================================================

def main():
    start_time = time.time()
    print_section("MODULE 14 - FEATURE SELECTION & FEATURE IMPORTANCE")

    # Verify Module 13 prerequisites.
    if not ENGINEERED_DATA_FILE.exists():
        print(f"[ERROR] Missing Module 13 file: {ENGINEERED_DATA_FILE}")
        print("Complete Module 13 first.")
        return

    if not FEATURE_ONLY_FILE.exists():
        print(f"[ERROR] Missing Module 13 file: {FEATURE_ONLY_FILE}")
        print("Complete Module 13 first.")
        return

    print_section("LOADING ENGINEERED DATA")
    log("Reading engineered dataset...")
    combined_df = pd.read_parquet(ENGINEERED_DATA_FILE)

    log("Reading engineered features only...")
    feature_df = pd.read_parquet(FEATURE_ONLY_FILE)

    print(f"Combined rows: {len(combined_df):,}")
    print(f"Combined columns: {len(combined_df.columns):,}")
    print(f"Feature columns: {len(feature_df.columns):,}")

    if len(combined_df) != len(feature_df):
        print("[ERROR] Combined and feature-only datasets have different row counts.")
        print("Check Module 13 outputs before proceeding.")
        return

    # Target detection.
    print_section("TARGET DETECTION")
    targets = detect_targets(combined_df)
    print(f"Detected target candidates: {targets}")
    target_column = detect_primary_target(combined_df)
    print(f"Primary target selected: {target_column}")

    # Filter unsafe columns.
    print_section("LEAKAGE PROTECTION")
    safe_feature_df = filter_safe_features(feature_df)
    print(f"Original features: {feature_df.shape[1]:,}")
    print(f"Safe features: {safe_feature_df.shape[1]:,}")

    # Apply intake-only policy when the primary target is priority.
    priority_targets = {"priority", "priority_label", "ticket_priority"}
    if target_column and str(target_column).lower() in priority_targets:
        safe_feature_df = filter_priority_features(safe_feature_df)
        print(f"Priority-safe feature count: {safe_feature_df.shape[1]:,}")

    # Analysis reports.
    analyze_feature_quality(safe_feature_df)
    safe_feature_df, constant_features = remove_constant_features(safe_feature_df)
    duplicate_df = detect_duplicate_features(safe_feature_df)
    analyze_correlations(safe_feature_df)

    # Feature importance.
    importance_df = pd.DataFrame(
        columns=["feature", "importance", "importance_rank"]
    )

    if target_column is not None:
        valid_mask, encoded_target, encoder = prepare_target(
            combined_df, target_column
        )
        feature_rows = safe_feature_df.loc[valid_mask].copy()
        target_series = pd.Series(encoded_target, index=feature_rows.index)
        importance_df = calculate_feature_importance(
            feature_rows, target_series, target_column
        )
    else:
        log("No target found. Importance cannot be calculated.")

    # Select and save.
    selected_features = select_top_features(importance_df, TOP_FEATURES)
    save_selected_dataset(
        combined_df, safe_feature_df, selected_features, target_column
    )

    selected_names_file = REPORT_DIR / "selected_feature_names.csv"
    pd.DataFrame({"selected_feature": selected_features}).to_csv(
        selected_names_file, index=False
    )
    log(f"Selected feature list saved: {selected_names_file}")

    summary = create_summary(
        original_features=feature_df.columns,
        safe_features=safe_feature_df.columns,
        selected_features=selected_features,
        constant_features=constant_features,
        duplicate_features=duplicate_df,
        importance_df=importance_df,
        target_column=target_column,
        start_time=start_time,
    )

    summary_file = REPORT_DIR / "feature_selection_summary.txt"
    summary_file.write_text(summary, encoding="utf-8")

    print_section("MODULE 14 SUMMARY")
    print(summary)

    print_section("GENERATED REPORTS")
    for path in sorted(REPORT_DIR.iterdir()):
        if path.is_file():
            print(path)

    print_section("MODULE 14 FINISHED")


if __name__ == "__main__":
    main()
