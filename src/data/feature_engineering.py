# ==============================================================
# MODULE 13 - FEATURE ENGINEERING
# Smart Customer Support Ticket Prioritization & SLA Risk System
# ==============================================================
#
# Purpose:
#   1. Generate text-based features
#   2. Generate urgency-related features
#   3. Generate technical/access/payment/data keyword features
#   4. Generate time-based features
#   5. Generate safe numeric metadata features
#   6. Export engineered dataset and feature-only dataset
#   7. Generate feature dictionary, quality report, statistics
#
# Dataset:
#   1.5 Million support tickets
#
# Optimized:
#   Vectorized Pandas operations
#   Avoids row-by-row apply()
#   Avoids unnecessary repeated text processing
#
# ==============================================================

from pathlib import Path
import re
import sys
import time
import warnings
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

warnings.filterwarnings("ignore")


# ==============================================================
# 1. PROJECT PATHS
# ==============================================================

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
    / "features"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "feature_engineering"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================
# 2. CONFIGURATION
# ==============================================================

TEXT_COLUMN_HINTS = [
    "description",
    "subject",
    "summary",
    "title",
    "request",
    "problem",
    "issue_text",
    "ticket_text",
    "message",
]

TEXT_EXCLUDE_HINTS = [
    "resolution",
    "resolved",
    "closing",
    "internal_comment",
    "internal_note",
    "worklog",
    "reply",
    "response",
    "feedback",
    "outcome",
]

DATE_COLUMN_HINTS = [
    "created",
    "creation",
    "opened",
    "submitted",
    "timestamp",
    "date",
]

# Potential target/outcome/leakage fields.
LEAKAGE_HINTS = [
    "priority",
    "severity",
    "category",
    "sla_breach",
    "sla_breached",
    "breach",
    "resolution",
    "resolved",
    "closed",
    "outcome",
    "status",
    "assigned",
    "assignee",
    "team",
    "department",
    "escalation",
    "escalated",
    "response_time",
    "resolution_time",
    "duration",
]

# ID columns should not become numeric predictive features.
ID_HINTS = [
    "id",
    "identifier",
    "key",
    "number",
]

URGENCY_KEYWORDS = [
    "urgent",
    "urgently",
    "immediately",
    "emergency",
    "critical",
    "crashing",
    "crash",
    "down",
    "outage",
    "blocked",
    "blocking",
    "cannot",
    "can't",
    "unable",
    "failed",
    "failure",
    "broken",
    "stuck",
    "asap",
    "deadline",
    "incident",
]

TECHNICAL_KEYWORDS = [
    "server",
    "database",
    "api",
    "network",
    "system",
    "software",
    "hardware",
    "application",
    "error",
    "bug",
    "code",
    "configuration",
    "config",
    "deployment",
    "integration",
    "backend",
    "frontend",
    "cloud",
    "security",
    "firewall",
]

ACCESS_KEYWORDS = [
    "login",
    "log in",
    "sign in",
    "password",
    "account",
    "access",
    "permission",
    "authentication",
    "authorization",
    "locked",
    "unlock",
    "credential",
    "user",
    "profile",
    "reset",
]

PAYMENT_KEYWORDS = [
    "payment",
    "pay",
    "billing",
    "invoice",
    "refund",
    "charge",
    "charged",
    "transaction",
    "subscription",
    "credit card",
    "debit card",
    "money",
    "pricing",
    "cost",
]

DATA_KEYWORDS = [
    "data",
    "dataset",
    "file",
    "document",
    "upload",
    "download",
    "backup",
    "storage",
    "record",
    "report",
    "export",
    "import",
    "spreadsheet",
    "csv",
    "information",
]

# Do not copy numeric columns that are obviously labels,
# outcomes, IDs, post-ticket-resolution data or assignments.
NUMERIC_EXCLUDE_HINTS = (
    LEAKAGE_HINTS
    + ID_HINTS
    + [
        "customer_id",
        "user_id",
        "ticket_id",
        "request_id",
        "project_id",
        "organization_id",
        "company_id",
        "account_id",
        "phone",
        "postal",
        "zip",
        "latitude",
        "longitude",
    ]
)


# ==============================================================
# 3. LOGGING
# ==============================================================

def print_section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def log(message):
    print(f"[INFO] {message}", flush=True)


def elapsed(start_time):
    return round(time.time() - start_time, 2)


# ==============================================================
# 4. COLUMN DETECTION
# ==============================================================

def detect_text_columns(df):
    """
    Detect columns likely to contain ticket text.

    Excludes post-resolution and internal text columns.
    """

    detected = []

    for column in df.columns:
        column_lower = str(column).lower()

        if any(
            excluded in column_lower
            for excluded in TEXT_EXCLUDE_HINTS
        ):
            continue

        if any(
            hint in column_lower
            for hint in TEXT_COLUMN_HINTS
        ):
            detected.append(column)

    return detected


def detect_date_column(df):
    """
    Detect likely ticket creation timestamp column.
    """

    for column in df.columns:
        column_lower = str(column).lower()

        if any(
            hint in column_lower
            for hint in DATE_COLUMN_HINTS
        ):
            if not any(
                excluded in column_lower
                for excluded in [
                    "resolved",
                    "resolution",
                    "closed",
                    "updated",
                    "modified",
                    "due",
                ]
            ):
                return column

    return None


def is_leakage_column(column):
    """
    Determine whether a column name appears to contain
    a target, outcome, assignment or post-ticket information.
    """

    column_lower = str(column).lower()

    return any(
        hint in column_lower
        for hint in LEAKAGE_HINTS
    )


def is_id_column(column):
    """
    Identify likely identifier columns.
    """

    column_lower = str(column).lower()

    return (
        column_lower.endswith("_id")
        or column_lower == "id"
        or column_lower.endswith("_key")
        or column_lower.endswith("_number")
    )


# ==============================================================
# 5. REGEX UTILITIES
# ==============================================================

def make_keyword_pattern(keywords):
    """
    Create regex pattern from keyword list.

    Multi-word keywords are preserved.
    """

    if not keywords:
        return None

    escaped_keywords = [
        re.escape(keyword)
        for keyword in keywords
    ]

    return r"(" + "|".join(escaped_keywords) + r")"


def vectorized_keyword_count(text_series, keywords):
    """
    Count keyword matches using Apache Arrow's compiled
    regex engine in manageable chunks.

    This avoids Pandas' slower row-by-row regex counting.
    """

    if not keywords:
        return pd.Series(
            0,
            index=text_series.index,
            dtype="int32",
        )

    # Build regex pattern.
    pattern = make_keyword_pattern(keywords)

    if not hasattr(pc, "count_substring_regex"):
        raise RuntimeError(
            "Your PyArrow installation does not support "
            "count_substring_regex. Please upgrade PyArrow."
        )

    chunk_size = 100_000
    total_rows = len(text_series)

    result_chunks = []

    for start in range(0, total_rows, chunk_size):

        end = min(start + chunk_size, total_rows)

        # Convert only this chunk to an Arrow string array.
        chunk = pa.array(
            text_series.iloc[start:end],
            type=pa.string(),
            from_pandas=True,
        )

        # Execute regex counting in Arrow's compiled engine.
        counts = pc.count_substring_regex(
            chunk,
            pattern,
            ignore_case=True,
        )

        # Convert result to NumPy.
        result_chunks.append(
            counts.to_numpy(
                zero_copy_only=False
            ).astype("int32", copy=False)
        )

        if end % 500_000 == 0 or end == total_rows:
            print(
                f"Keyword counting progress: "
                f"{end:,}/{total_rows:,}",
                flush=True,
            )

    result_array = np.concatenate(result_chunks)

    return pd.Series(
        result_array,
        index=text_series.index,
        dtype="int32",
    )


def vectorized_keyword_indicator(text_series, keywords):
    """
    Convert keyword count to 0/1 indicator.
    """

    count = vectorized_keyword_count(
        text_series,
        keywords,
    )

    return (
        count > 0
    ).astype("int8")


# ==============================================================
# 6. TEXT FEATURE ENGINEERING
# ==============================================================

def create_text_features(df, text_columns):
    """
    Generate vectorized text features.

    Text features include:
        - text character count
        - word count
        - average word length
        - uppercase character count
        - digit count
        - punctuation count
        - question mark count
        - exclamation count
        - urgency keyword count
        - urgency indicator
        - technical keyword count
        - access keyword count
        - payment keyword count
        - data keyword count
        - empty text indicator
        - short text indicator
        - long text indicator
    """

    print_section("TEXT FEATURE ENGINEERING")

    if not text_columns:
        log("No text columns detected.")
        return pd.DataFrame(index=df.index)

    log(f"Text columns detected: {text_columns}")

    # ----------------------------------------------------------
    # Combine detected text columns.
    # ----------------------------------------------------------

    text_parts = []

    for column in text_columns:
        log(f"Preparing text column: {column}")

        text_series = (
            df[column]
            .fillna("")
            .astype("string")
        )

        text_parts.append(text_series)

    if len(text_parts) == 1:
        combined_text = text_parts[0]
    else:
        combined_text = text_parts[0]

        for text_part in text_parts[1:]:
            combined_text = (
                combined_text
                + " "
                + text_part
            )

    # ----------------------------------------------------------
    # Vectorized whitespace cleaning.
    # ----------------------------------------------------------

    log("Cleaning text using vectorized operations...")

    combined_text = (
        combined_text
        .str.replace(
            r"\s+",
            " ",
            regex=True,
        )
        .str.strip()
    )

    log("Text cleaning completed.")

    # ----------------------------------------------------------
    # Basic text features.
    # ----------------------------------------------------------

    features = pd.DataFrame(index=df.index)

    log("Generating character counts...")

    features["text_character_count"] = (
        combined_text
        .str.len()
        .fillna(0)
        .astype("int32")
    )

    log("Generating word counts...")

    features["text_word_count"] = (
        combined_text
        .str.count(r"\b\w+\b")
        .fillna(0)
        .astype("int32")
    )

    log("Generating uppercase character counts...")

    features["text_uppercase_character_count"] = (
        combined_text
        .str.count(r"[A-Z]")
        .fillna(0)
        .astype("int32")
    )

    log("Generating digit counts...")

    features["text_digit_count"] = (
        combined_text
        .str.count(r"\d")
        .fillna(0)
        .astype("int32")
    )

    log("Generating punctuation counts...")

    features["text_punctuation_count"] = (
        combined_text
        .str.count(r"[^\w\s]")
        .fillna(0)
        .astype("int32")
    )

    features["text_question_count"] = (
        combined_text
        .str.count(r"\?")
        .fillna(0)
        .astype("int32")
    )

    features["text_exclamation_count"] = (
        combined_text
        .str.count(r"!")
        .fillna(0)
        .astype("int32")
    )

    # ----------------------------------------------------------
    # Average word length.
    # ----------------------------------------------------------

    log("Generating average word length...")

    total_characters = (
        combined_text
        .str.replace(
            r"\s+",
            "",
            regex=True,
        )
        .str.len()
    )

    word_count = features["text_word_count"]

    features["text_average_word_length"] = (
        total_characters
        .div(word_count.replace(0, np.nan))
        .fillna(0)
        .astype("float32")
    )

    # ----------------------------------------------------------
    # Empty/short/long text flags.
    # ----------------------------------------------------------

    features["text_is_empty"] = (
        features["text_character_count"] == 0
    ).astype("int8")

    features["text_is_short"] = (
        features["text_word_count"] < 5
    ).astype("int8")

    features["text_is_long"] = (
        features["text_word_count"] > 100
    ).astype("int8")

    # ----------------------------------------------------------
    # Urgency features.
    # ----------------------------------------------------------

    print_section("URGENCY FEATURES")

    log("Counting urgency keywords...")

    features["urgent_keyword_count"] = (
        vectorized_keyword_count(
            combined_text,
            URGENCY_KEYWORDS,
        )
    )

    features["urgent_keyword_present"] = (
        features["urgent_keyword_count"] > 0
    ).astype("int8")

    # ----------------------------------------------------------
    # Technical features.
    # ----------------------------------------------------------

    print_section("TECHNICAL KEYWORD FEATURES")

    log("Counting technical keywords...")

    features["technical_keyword_count"] = (
        vectorized_keyword_count(
            combined_text,
            TECHNICAL_KEYWORDS,
        )
    )

    features["technical_keyword_present"] = (
        features["technical_keyword_count"] > 0
    ).astype("int8")

    # ----------------------------------------------------------
    # Access features.
    # ----------------------------------------------------------

    print_section("ACCESS KEYWORD FEATURES")

    log("Counting access keywords...")

    features["access_keyword_count"] = (
        vectorized_keyword_count(
            combined_text,
            ACCESS_KEYWORDS,
        )
    )

    features["access_keyword_present"] = (
        features["access_keyword_count"] > 0
    ).astype("int8")

    # ----------------------------------------------------------
    # Payment features.
    # ----------------------------------------------------------

    print_section("PAYMENT KEYWORD FEATURES")

    log("Counting payment keywords...")

    features["payment_keyword_count"] = (
        vectorized_keyword_count(
            combined_text,
            PAYMENT_KEYWORDS,
        )
    )

    features["payment_keyword_present"] = (
        features["payment_keyword_count"] > 0
    ).astype("int8")

    # ----------------------------------------------------------
    # Data-related features.
    # ----------------------------------------------------------

    print_section("DATA KEYWORD FEATURES")

    log("Counting data keywords...")

    features["data_keyword_count"] = (
        vectorized_keyword_count(
            combined_text,
            DATA_KEYWORDS,
        )
    )

    features["data_keyword_present"] = (
        features["data_keyword_count"] > 0
    ).astype("int8")

    # ----------------------------------------------------------
    # Cleanup temporary combined text.
    # ----------------------------------------------------------

    del combined_text
    del text_parts

    log("Text feature engineering completed.")

    return features


# ==============================================================
# 7. TIME FEATURE ENGINEERING
# ==============================================================

def create_time_features(df, date_column):
    """
    Generate creation-time features.

    Features:
        created_hour
        created_day_of_week
        created_day_of_month
        created_month
        created_year
        created_is_weekend
        created_is_morning
        created_is_afternoon
        created_is_evening
        created_is_night
        created_timestamp_missing
    """

    print_section("TIME FEATURE ENGINEERING")

    features = pd.DataFrame(index=df.index)

    if date_column is None:
        log("No creation date column detected.")
        return features

    log(f"Using creation date column: {date_column}")

    # ----------------------------------------------------------
    # Convert date column.
    # ----------------------------------------------------------

    log("Converting timestamps...")

    timestamps = pd.to_datetime(
        df[date_column],
        errors="coerce",
        utc=True,
    )

    # ----------------------------------------------------------
    # Missing timestamp feature.
    # ----------------------------------------------------------

    features["created_timestamp_missing"] = (
        timestamps.isna()
    ).astype("int8")

    # ----------------------------------------------------------
    # Time features.
    # ----------------------------------------------------------

    features["created_hour"] = (
        timestamps.dt.hour
        .fillna(-1)
        .astype("int8")
    )

    features["created_day_of_week"] = (
        timestamps.dt.dayofweek
        .fillna(-1)
        .astype("int8")
    )

    features["created_day_of_month"] = (
        timestamps.dt.day
        .fillna(-1)
        .astype("int8")
    )

    features["created_month"] = (
        timestamps.dt.month
        .fillna(-1)
        .astype("int8")
    )

    features["created_year"] = (
        timestamps.dt.year
        .fillna(-1)
        .astype("int16")
    )

    # ----------------------------------------------------------
    # Weekend feature.
    # Monday = 0
    # Sunday = 6
    # ----------------------------------------------------------

    features["created_is_weekend"] = (
        timestamps.dt.dayofweek
        .isin([5, 6])
        .astype("int8")
    )

    # ----------------------------------------------------------
    # Time-of-day groups.
    # ----------------------------------------------------------

    hour = timestamps.dt.hour

    features["created_is_morning"] = (
        hour.between(6, 11)
        .fillna(False)
        .astype("int8")
    )

    features["created_is_afternoon"] = (
        hour.between(12, 17)
        .fillna(False)
        .astype("int8")
    )

    features["created_is_evening"] = (
        hour.between(18, 21)
        .fillna(False)
        .astype("int8")
    )

    features["created_is_night"] = (
        (
            hour.between(22, 23)
            | hour.between(0, 5)
        )
        .fillna(False)
        .astype("int8")
    )

    del timestamps

    log("Time feature engineering completed.")

    return features


# ==============================================================
# 8. NUMERIC METADATA FEATURES
# ==============================================================

def create_numeric_features(df):
    """
    Select safe numeric metadata columns.

    Excludes:
        IDs
        target labels
        priority/severity/category
        SLA outcomes
        assignment/team
        resolution/closure data
        post-ticket outcome information

    For selected numeric columns:
        - creates numeric_<column>
        - creates numeric_<column>_missing
    """

    print_section("NUMERIC METADATA FEATURES")

    numeric_columns = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    selected_columns = []

    for column in numeric_columns:

        column_lower = str(column).lower()

        # ------------------------------------------------------
        # Exclude leakage.
        # ------------------------------------------------------

        if is_leakage_column(column):
            continue

        # ------------------------------------------------------
        # Exclude IDs.
        # ------------------------------------------------------

        if is_id_column(column):
            continue

        if any(
            hint in column_lower
            for hint in NUMERIC_EXCLUDE_HINTS
        ):
            continue

        selected_columns.append(column)

    log(
        f"Numeric columns detected: "
        f"{len(numeric_columns)}"
    )

    log(
        f"Safe numeric columns selected: "
        f"{len(selected_columns)}"
    )

    features = pd.DataFrame(index=df.index)

    for column in selected_columns:

        log(f"Processing numeric feature: {column}")

        numeric_series = (
            pd.to_numeric(
                df[column],
                errors="coerce",
            )
        )

        features[f"numeric_{column}"] = (
            numeric_series
            .fillna(0)
            .astype("float32")
        )

        features[
            f"numeric_{column}_missing"
        ] = (
            numeric_series.isna()
            .astype("int8")
        )

    log("Numeric feature engineering completed.")

    return features


# ==============================================================
# 9. FEATURE DICTIONARY
# ==============================================================

def create_feature_dictionary(feature_df):
    """
    Create feature descriptions automatically.
    """

    descriptions = {}

    for column in feature_df.columns:

        if column == "text_character_count":
            description = (
                "Number of characters in ticket text."
            )

        elif column == "text_word_count":
            description = (
                "Number of words in ticket text."
            )

        elif column == "text_average_word_length":
            description = (
                "Average number of characters per word."
            )

        elif "uppercase" in column:
            description = (
                "Number of uppercase characters."
            )

        elif "digit_count" in column:
            description = (
                "Number of numerical digits."
            )

        elif "punctuation" in column:
            description = (
                "Number of punctuation characters."
            )

        elif "question_count" in column:
            description = (
                "Number of question marks."
            )

        elif "exclamation_count" in column:
            description = (
                "Number of exclamation marks."
            )

        elif "urgent_keyword_count" in column:
            description = (
                "Count of urgency-related keywords."
            )

        elif "urgent_keyword_present" in column:
            description = (
                "Whether urgency-related keywords exist."
            )

        elif "technical_keyword" in column:
            description = (
                "Count or indicator of technical keywords."
            )

        elif "access_keyword" in column:
            description = (
                "Count or indicator of access-related keywords."
            )

        elif "payment_keyword" in column:
            description = (
                "Count or indicator of payment-related keywords."
            )

        elif "data_keyword" in column:
            description = (
                "Count or indicator of data-related keywords."
            )

        elif column.startswith("created_"):
            description = (
                "Feature derived from ticket creation time."
            )

        elif column.startswith("numeric_"):
            description = (
                "Safe numeric metadata feature "
                "derived from original dataset."
            )

        elif column == "text_is_empty":
            description = (
                "Indicates whether ticket text is empty."
            )

        elif column == "text_is_short":
            description = (
                "Indicates ticket contains fewer than five words."
            )

        elif column == "text_is_long":
            description = (
                "Indicates ticket contains more than 100 words."
            )

        else:
            description = (
                "Engineered feature."
            )

        descriptions[column] = description

    dictionary = pd.DataFrame(
        {
            "feature_name": list(descriptions.keys()),
            "description": list(descriptions.values()),
            "data_type": [
                str(feature_df[column].dtype)
                for column in feature_df.columns
            ],
        }
    )

    return dictionary


# ==============================================================
# 10. FEATURE QUALITY REPORT
# ==============================================================

def create_feature_quality_report(feature_df):
    """
    Generate feature-level quality information.
    """

    print_section("FEATURE QUALITY REPORT")

    total_rows = len(feature_df)

    report_rows = []

    for column in feature_df.columns:

        series = feature_df[column]

        missing_count = int(
            series.isna().sum()
        )

        unique_count = int(
            series.nunique(dropna=True)
        )

        report_rows.append(
            {
                "feature_name": column,
                "dtype": str(series.dtype),
                "missing_count": missing_count,
                "missing_percentage": (
                    missing_count / total_rows * 100
                    if total_rows
                    else 0
                ),
                "unique_values": unique_count,
                "constant_feature": unique_count <= 1,
                "infinite_values": (
                    int(
                        np.isinf(
                            series.to_numpy(
                                dtype="float64",
                                na_value=np.nan,
                            )
                        ).sum()
                    )
                    if pd.api.types.is_numeric_dtype(series)
                    else 0
                ),
            }
        )

    quality_report = pd.DataFrame(
        report_rows
    )

    return quality_report


# ==============================================================
# 11. FEATURE STATISTICS
# ==============================================================

def create_feature_statistics(feature_df):
    """
    Generate statistics for numeric features.
    """

    print_section("FEATURE STATISTICS")

    numeric_features = feature_df.select_dtypes(
        include=["number"]
    )

    if numeric_features.empty:
        return pd.DataFrame()

    statistics = numeric_features.describe(
        percentiles=[
            0.25,
            0.50,
            0.75,
        ]
    ).T

    statistics = statistics.reset_index()

    statistics = statistics.rename(
        columns={
            "index": "feature_name"
        }
    )

    return statistics


# ==============================================================
# 12. SUMMARY REPORT
# ==============================================================

def create_summary(
    original_df,
    engineered_df,
    feature_df,
    text_columns,
    date_column,
    numeric_feature_columns,
    start_time,
):
    """
    Create Module 13 execution summary.
    """

    total_original_columns = len(
        original_df.columns
    )

    total_feature_columns = len(
        feature_df.columns
    )

    total_engineered_columns = len(
        engineered_df.columns
    )

    lines = []

    lines.append("=" * 70)
    lines.append("MODULE 13 - FEATURE ENGINEERING SUMMARY")
    lines.append("=" * 70)

    lines.append(
        f"Input rows: {len(original_df):,}"
    )

    lines.append(
        f"Input columns: {total_original_columns:,}"
    )

    lines.append(
        f"Engineered feature count: "
        f"{total_feature_columns:,}"
    )

    lines.append(
        f"Combined dataset columns: "
        f"{total_engineered_columns:,}"
    )

    lines.append(
        f"Text columns: {text_columns}"
    )

    lines.append(
        f"Creation date column: {date_column}"
    )

    lines.append(
        f"Safe numeric feature columns: "
        f"{numeric_feature_columns}"
    )

    lines.append(
        f"Elapsed seconds: {elapsed(start_time):,.2f}"
    )

    lines.append("")

    lines.append(
        "Feature names:"
    )

    for column in feature_df.columns:
        lines.append(
            f" - {column}"
        )

    lines.append("")
    lines.append("=" * 70)

    summary = "\n".join(lines)

    return summary


# ==============================================================
# 13. MAIN PIPELINE
# ==============================================================

def main():

    start_time = time.time()

    print_section(
        "MODULE 13 - FEATURE ENGINEERING"
    )

    # ----------------------------------------------------------
    # Validate input.
    # ----------------------------------------------------------

    if not INPUT_FILE.exists():

        print(
            "[ERROR] Cleaned dataset not found:"
        )

        print(INPUT_FILE)

        print(
            "\nPlease complete Module 9 first."
        )

        sys.exit(1)

    # ----------------------------------------------------------
    # Load dataset.
    # ----------------------------------------------------------

    print_section("LOADING CLEANED DATASET")

    log("Loading cleaned dataset...")

    df = pd.read_parquet(
        INPUT_FILE
    )

    log("Dataset loaded.")

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Columns: {len(df.columns):,}"
    )

    print(
        f"Memory usage: "
        f"{df.memory_usage(deep=True).sum() / (1024**3):.2f} GB"
    )

    # ----------------------------------------------------------
    # Detect source columns.
    # ----------------------------------------------------------

    text_columns = detect_text_columns(
        df
    )

    date_column = detect_date_column(
        df
    )

    print_section("SOURCE COLUMN DETECTION")

    print(
        "Text columns:",
        text_columns,
    )

    print(
        "Date column:",
        date_column,
    )

    # ----------------------------------------------------------
    # Text features.
    # ----------------------------------------------------------

    text_features = create_text_features(
        df,
        text_columns,
    )

    # ----------------------------------------------------------
    # Time features.
    # ----------------------------------------------------------

    time_features = create_time_features(
        df,
        date_column,
    )

    # ----------------------------------------------------------
    # Numeric metadata features.
    # ----------------------------------------------------------

    numeric_features = create_numeric_features(
        df
    )

    numeric_feature_columns = (
        numeric_features.columns.tolist()
    )

    # ----------------------------------------------------------
    # Combine engineered feature groups.
    # ----------------------------------------------------------

    print_section(
        "COMBINING ENGINEERED FEATURES"
    )

    feature_df = pd.concat(
        [
            text_features,
            time_features,
            numeric_features,
        ],
        axis=1,
    )

    # ----------------------------------------------------------
    # Protect against duplicated feature names.
    # ----------------------------------------------------------

    duplicate_feature_names = (
        feature_df.columns[
            feature_df.columns.duplicated()
        ].tolist()
    )

    if duplicate_feature_names:

        print(
            "[WARNING] Duplicate feature names detected:"
        )

        print(
            duplicate_feature_names
        )

        feature_df = feature_df.loc[
            :,
            ~feature_df.columns.duplicated()
        ]

    log(
        f"Total engineered features: "
        f"{len(feature_df.columns):,}"
    )

    # ----------------------------------------------------------
    # Build feature-only dataset.
    # ----------------------------------------------------------

    print_section(
        "CREATING FEATURE-ONLY DATASET"
    )

    engineered_features_only = (
        feature_df.copy()
    )

    # ----------------------------------------------------------
    # Combine with original dataset.
    # ----------------------------------------------------------

    print_section(
        "CREATING COMBINED DATASET"
    )

    # Avoid duplicate columns if a previous execution or dataset
    # already contains some generated features.
    existing_generated_columns = [
        column
        for column in feature_df.columns
        if column in df.columns
    ]

    if existing_generated_columns:

        log(
            "Existing feature names in input detected. "
            "They will be replaced."
        )

        df = df.drop(
            columns=existing_generated_columns
        )

    engineered_df = pd.concat(
        [
            df,
            feature_df,
        ],
        axis=1,
    )

    # ----------------------------------------------------------
    # Save engineered datasets.
    # ----------------------------------------------------------

    print_section(
        "SAVING ENGINEERED DATASETS"
    )

    combined_output = (
        OUTPUT_DIR
        / "support_tickets_engineered.parquet"
    )

    features_output = (
        OUTPUT_DIR
        / "engineered_features_only.parquet"
    )

    log(
        f"Saving combined dataset: "
        f"{combined_output}"
    )

    engineered_df.to_parquet(
        combined_output,
        index=False,
        compression="snappy",
    )

    log(
        "Combined dataset saved."
    )

    log(
        f"Saving feature-only dataset: "
        f"{features_output}"
    )

    engineered_features_only.to_parquet(
        features_output,
        index=False,
        compression="snappy",
    )

    log(
        "Feature-only dataset saved."
    )

    # ----------------------------------------------------------
    # Feature dictionary.
    # ----------------------------------------------------------

    print_section(
        "GENERATING FEATURE DICTIONARY"
    )

    feature_dictionary = (
        create_feature_dictionary(
            feature_df
        )
    )

    dictionary_output = (
        REPORT_DIR
        / "feature_dictionary.csv"
    )

    feature_dictionary.to_csv(
        dictionary_output,
        index=False,
    )

    log(
        f"Feature dictionary saved: "
        f"{dictionary_output}"
    )

    # ----------------------------------------------------------
    # Feature quality report.
    # ----------------------------------------------------------

    print_section(
        "GENERATING FEATURE QUALITY REPORT"
    )

    quality_report = (
        create_feature_quality_report(
            feature_df
        )
    )

    quality_output = (
        REPORT_DIR
        / "feature_quality_report.csv"
    )

    quality_report.to_csv(
        quality_output,
        index=False,
    )

    log(
        f"Feature quality report saved: "
        f"{quality_output}"
    )

    # ----------------------------------------------------------
    # Feature statistics.
    # ----------------------------------------------------------

    print_section(
        "GENERATING FEATURE STATISTICS"
    )

    feature_statistics = (
        create_feature_statistics(
            feature_df
        )
    )

    statistics_output = (
        REPORT_DIR
        / "feature_statistics.csv"
    )

    feature_statistics.to_csv(
        statistics_output,
        index=False,
    )

    log(
        f"Feature statistics saved: "
        f"{statistics_output}"
    )

    # ----------------------------------------------------------
    # Summary report.
    # ----------------------------------------------------------

    print_section(
        "GENERATING SUMMARY REPORT"
    )

    summary = create_summary(
        original_df=df,
        engineered_df=engineered_df,
        feature_df=feature_df,
        text_columns=text_columns,
        date_column=date_column,
        numeric_feature_columns=numeric_feature_columns,
        start_time=start_time,
    )

    summary_output = (
        REPORT_DIR
        / "feature_engineering_summary.txt"
    )

    with open(
        summary_output,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(summary)

    # ----------------------------------------------------------
    # Display summary.
    # ----------------------------------------------------------

    print_section(
        "MODULE 13 COMPLETE"
    )

    print(summary)

    print_section(
        "OUTPUT FILES"
    )

    print(
        "1. Combined dataset:"
    )

    print(
        combined_output
    )

    print()

    print(
        "2. Feature-only dataset:"
    )

    print(
        features_output
    )

    print()

    print(
        "3. Feature dictionary:"
    )

    print(
        dictionary_output
    )

    print()

    print(
        "4. Feature quality report:"
    )

    print(
        quality_output
    )

    print()

    print(
        "5. Feature statistics:"
    )

    print(
        statistics_output
    )

    print()

    print(
        "6. Summary report:"
    )

    print(
        summary_output
    )

    print_section(
        "MODULE 13 EXECUTION FINISHED"
    )

    print(
        f"Total execution time: "
        f"{elapsed(start_time):,.2f} seconds"
    )


# ==============================================================
# 14. EXECUTION ENTRY POINT
# ==============================================================

if __name__ == "__main__":
    main()