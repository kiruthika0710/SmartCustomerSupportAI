from pathlib import Path
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


warnings.filterwarnings("ignore")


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

REPORT_DIR = PROJECT_ROOT / "reports" / "eda"
PLOT_DIR = REPORT_DIR / "plots"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Maximum categories displayed in a chart
TOP_N = 20


# ============================================================
# 2. COLUMN DETECTION
# ============================================================

TARGET_KEYWORDS = {
    "priority": [
        "priority",
        "priority_label",
        "ticket_priority",
    ],
    "category": [
        "category",
        "category_label",
        "ticket_category",
    ],
    "assigned_team": [
        "assigned_team",
        "team",
        "team_name",
        "support_team",
    ],
    "sla_breached": [
        "sla_breached",
        "sla_violation",
        "breached",
    ],
}

DATE_KEYWORDS = [
    "created_at",
    "creation_date",
    "created_date",
    "ticket_created",
    "submitted_at",
    "opened_at",
    "timestamp",
]

TEXT_KEYWORDS = [
    "description",
    "subject",
    "message",
    "comment",
    "utterance",
    "body",
    "text",
    "summary",
]


def find_column_by_alias(df, aliases):
    """Find a column using case-insensitive aliases."""

    lower_columns = {
        str(column).lower(): column
        for column in df.columns
    }

    for alias in aliases:

        if alias.lower() in lower_columns:
            return lower_columns[alias.lower()]

    return None


def find_target_columns(df):
    """Detect target columns using aliases."""

    targets = {}

    for task, aliases in TARGET_KEYWORDS.items():

        column = find_column_by_alias(
            df,
            aliases,
        )

        if column is not None:
            targets[task] = column

    return targets


def find_datetime_column(df):
    """Detect likely ticket creation timestamp."""

    # Prefer specific creation-time fields
    for column in df.columns:

        column_lower = str(column).lower()

        if any(
            keyword in column_lower
            for keyword in DATE_KEYWORDS
        ):

            return column

    # Fallback: columns containing date/time
    for column in df.columns:

        column_lower = str(column).lower()

        if (
            "date" in column_lower
            or "time" in column_lower
        ):

            return column

    return None


def find_text_columns(df):
    """Identify likely text fields."""

    text_columns = []

    for column in df.columns:

        column_lower = str(column).lower()

        if any(
            keyword in column_lower
            for keyword in TEXT_KEYWORDS
        ):

            if df[column].dtype == "object":

                text_columns.append(column)

    return text_columns


# ============================================================
# 3. LOAD DATASET
# ============================================================

def load_dataset():

    print("=" * 70)
    print("MODULE 12 - EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Cleaned dataset not found:\n{INPUT_FILE}\n\n"
            "Run Module 9 data_cleaner.py first."
        )

    print("\nLoading cleaned dataset...")

    df = pd.read_parquet(INPUT_FILE)

    print("\nDataset loaded successfully.")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    return df


# ============================================================
# 4. GENERAL DATASET INFORMATION
# ============================================================

def generate_basic_information(df):

    print("\n" + "=" * 70)
    print("BASIC DATASET INFORMATION")
    print("=" * 70)

    basic_info = pd.DataFrame({
        "column": df.columns,
        "data_type": [
            str(df[column].dtype)
            for column in df.columns
        ],
        "missing_values": [
            int(df[column].isna().sum())
            for column in df.columns
        ],
        "missing_percentage": [
            round(
                df[column].isna().mean() * 100,
                2,
            )
            for column in df.columns
        ],
        "unique_values": [
            int(df[column].nunique(dropna=True))
            for column in df.columns
        ],
    })

    basic_info.to_csv(
        REPORT_DIR / "basic_dataset_information.csv",
        index=False,
    )

    print("\nColumn information:")

    print(basic_info.to_string(index=False))

    # Numerical summary
    numerical_summary = df.describe(
        include=[np.number]
    ).transpose()

    numerical_summary.to_csv(
        REPORT_DIR / "numerical_summary.csv"
    )

    # Categorical summary
    categorical_columns = df.select_dtypes(
        include=["object", "category", "string"]
    ).columns

    if len(categorical_columns) > 0:

        categorical_summary = (
            df[categorical_columns]
            .describe()
            .transpose()
        )

        categorical_summary.to_csv(
            REPORT_DIR / "categorical_summary.csv"
        )

    # Missing value report
    missing_report = (
        df.isna()
        .sum()
        .to_frame("missing_count")
    )

    missing_report["missing_percentage"] = (
        df.isna().mean() * 100
    )

    missing_report = missing_report.sort_values(
        "missing_percentage",
        ascending=False,
    )

    missing_report.to_csv(
        REPORT_DIR / "missing_values_report.csv"
    )

    # Dataset information text
    with open(
        REPORT_DIR / "dataset_overview.txt",
        "w",
        encoding="utf-8",
    ) as file:

        file.write("DATASET OVERVIEW\n")
        file.write("=" * 60 + "\n\n")

        file.write(
            f"Total rows: {len(df):,}\n"
        )

        file.write(
            f"Total columns: {len(df.columns)}\n"
        )

        file.write(
            f"Total missing cells: "
            f"{df.isna().sum().sum():,}\n"
        )

        file.write(
            f"Exact duplicate rows: "
            f"{df.duplicated().sum():,}\n"
        )

        file.write(
            f"Numerical columns: "
            f"{len(df.select_dtypes(include=np.number).columns)}\n"
        )

        file.write(
            f"Categorical columns: "
            f"{len(categorical_columns)}\n"
        )

    print("\nBasic information reports generated.")


# ============================================================
# 5. PLOT UTILITIES
# ============================================================

def save_plot(filename):

    output_path = PLOT_DIR / filename

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved chart: {filename}")


# ============================================================
# 6. TARGET DISTRIBUTION ANALYSIS
# ============================================================

def analyze_target_distribution(df, targets):

    print("\n" + "=" * 70)
    print("TARGET DISTRIBUTION ANALYSIS")
    print("=" * 70)

    for task, column in targets.items():

        print(f"\nAnalyzing: {task} ({column})")

        counts = (
            df[column]
            .value_counts(dropna=False)
            .reset_index()
        )

        counts.columns = [
            "label",
            "record_count",
        ]

        counts["percentage"] = (
            counts["record_count"]
            / len(df)
            * 100
        )

        counts.to_csv(
            REPORT_DIR
            / f"{task}_distribution.csv",
            index=False,
        )

        print(counts.head(TOP_N).to_string(index=False))

        # Plot
        plot_data = (
            df[column]
            .fillna("MISSING")
            .astype(str)
            .value_counts()
            .head(TOP_N)
        )

        plt.figure(figsize=(12, 6))

        plot_data.sort_values().plot(
            kind="barh"
        )

        plt.title(
            f"Ticket Distribution by {task.replace('_', ' ').title()}"
        )

        plt.xlabel("Number of Tickets")
        plt.ylabel(task.replace("_", " ").title())

        save_plot(
            f"{task}_distribution.png"
        )


# ============================================================
# 7. CLASS IMBALANCE ANALYSIS
# ============================================================

def analyze_class_imbalance(df, targets):

    print("\n" + "=" * 70)
    print("CLASS IMBALANCE ANALYSIS")
    print("=" * 70)

    records = []

    for task, column in targets.items():

        counts = df[column].value_counts(
            dropna=True
        )

        if len(counts) == 0:
            continue

        largest_class = int(counts.max())
        smallest_class = int(counts.min())

        imbalance_ratio = (
            largest_class / smallest_class
            if smallest_class > 0
            else np.inf
        )

        records.append({
            "task": task,
            "target_column": column,
            "number_of_classes": len(counts),
            "largest_class_count": largest_class,
            "smallest_class_count": smallest_class,
            "imbalance_ratio": imbalance_ratio,
        })

        print(f"\nTask: {task}")
        print(f"Classes: {len(counts)}")
        print(f"Largest class: {largest_class:,}")
        print(f"Smallest class: {smallest_class:,}")
        print(f"Imbalance ratio: {imbalance_ratio:.2f}")

    imbalance_df = pd.DataFrame(records)

    imbalance_df.to_csv(
        REPORT_DIR / "class_imbalance_report.csv",
        index=False,
    )

    print("\nClass imbalance report saved.")


# ============================================================
# 8. DATE / TIME ANALYSIS
# ============================================================

def analyze_time_trends(df):

    print("\n" + "=" * 70)
    print("TIME TREND ANALYSIS")
    print("=" * 70)

    date_column = find_datetime_column(df)

    if date_column is None:

        print(
            "No likely date/time column was detected."
        )

        return

    print(f"Date column detected: {date_column}")

    dates = pd.to_datetime(
        df[date_column],
        errors="coerce",
        utc=True,
    )

    valid_dates = dates.dropna()

    print(
        f"Valid timestamps: {len(valid_dates):,}"
    )

    print(
        f"Invalid or missing timestamps: "
        f"{dates.isna().sum():,}"
    )

    if len(valid_dates) == 0:

        print("No valid timestamps available.")

        return

    time_df = pd.DataFrame({
        "timestamp": dates,
    })

    time_df = time_df.dropna()

    time_df["year"] = (
        time_df["timestamp"].dt.year
    )

    time_df["month"] = (
        time_df["timestamp"].dt.month
    )

    time_df["weekday"] = (
        time_df["timestamp"].dt.day_name()
    )

    time_df["hour"] = (
        time_df["timestamp"].dt.hour
    )

    time_df["date"] = (
        time_df["timestamp"].dt.date
    )

    # Yearly tickets
    yearly = (
        time_df["year"]
        .value_counts()
        .sort_index()
        .rename_axis("year")
        .reset_index(name="ticket_count")
    )

    yearly.to_csv(
        REPORT_DIR / "tickets_by_year.csv",
        index=False,
    )

    # Monthly tickets
    monthly = (
        time_df.groupby(
            ["year", "month"]
        )
        .size()
        .reset_index(name="ticket_count")
    )

    monthly.to_csv(
        REPORT_DIR / "tickets_by_month.csv",
        index=False,
    )

    # Weekday tickets
    weekday_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]

    weekday_counts = (
        time_df["weekday"]
        .value_counts()
        .reindex(weekday_order)
        .fillna(0)
    )

    weekday_counts.to_csv(
        REPORT_DIR / "tickets_by_weekday.csv"
    )

    # Hourly tickets
    hourly = (
        time_df["hour"]
        .value_counts()
        .sort_index()
    )

    hourly.to_csv(
        REPORT_DIR / "tickets_by_hour.csv"
    )

    # Daily ticket counts
    daily = (
        time_df.groupby("date")
        .size()
        .reset_index(name="ticket_count")
    )

    daily.to_csv(
        REPORT_DIR / "tickets_by_day.csv",
        index=False,
    )

    # Year plot
    plt.figure(figsize=(10, 5))

    plt.bar(
        yearly["year"].astype(str),
        yearly["ticket_count"],
    )

    plt.title("Ticket Volume by Year")
    plt.xlabel("Year")
    plt.ylabel("Number of Tickets")

    save_plot("tickets_by_year.png")

    # Monthly plot
    plt.figure(figsize=(12, 5))

    plt.plot(
        monthly["year"].astype(str)
        + "-"
        + monthly["month"].astype(str).str.zfill(2),
        monthly["ticket_count"],
        marker="o",
    )

    plt.title("Monthly Ticket Volume")
    plt.xlabel("Year-Month")
    plt.ylabel("Number of Tickets")
    plt.xticks(rotation=90)

    save_plot("tickets_by_month.png")

    # Weekday plot
    plt.figure(figsize=(10, 5))

    weekday_counts.plot(kind="bar")

    plt.title("Ticket Volume by Weekday")
    plt.xlabel("Weekday")
    plt.ylabel("Number of Tickets")

    save_plot("tickets_by_weekday.png")

    # Hourly plot
    plt.figure(figsize=(10, 5))

    hourly.plot(kind="bar")

    plt.title("Ticket Volume by Hour")
    plt.xlabel("Hour of Day")
    plt.ylabel("Number of Tickets")

    save_plot("tickets_by_hour.png")

    # Daily trend plot
    plt.figure(figsize=(12, 5))

    plt.plot(
        daily["date"].astype(str),
        daily["ticket_count"],
    )

    plt.title("Daily Ticket Volume")
    plt.xlabel("Date")
    plt.ylabel("Tickets")

    # Reduce x-axis label density
    plt.xticks(rotation=90)

    save_plot("tickets_by_day.png")

    print("\nTime trend reports and plots generated.")


# ============================================================
# 9. TEXT ANALYSIS
# ============================================================

def analyze_text_features(df):

    print("\n" + "=" * 70)
    print("TEXT ANALYSIS")
    print("=" * 70)

    text_columns = find_text_columns(df)

    if not text_columns:

        print(
            "No text-description columns detected. "
            "Text analysis skipped."
        )

        return

    print(
        f"Text columns detected: {text_columns}"
    )

    for column in text_columns:

        print(f"\nAnalyzing text column: {column}")

        text_series = (
            df[column]
            .fillna("")
            .astype(str)
        )

        text_length = text_series.str.len()

        word_count = (
            text_series.str.split()
            .str.len()
        )

        text_report = pd.DataFrame({
            "text_length": text_length,
            "word_count": word_count,
        })

        summary = text_report.describe()

        safe_column = (
            str(column)
            .lower()
            .replace(" ", "_")
            .replace("/", "_")
        )

        summary.to_csv(
            REPORT_DIR
            / f"{safe_column}_text_summary.csv"
        )

        # Per-record text feature data
        text_report.to_csv(
            REPORT_DIR
            / f"{safe_column}_text_features.csv",
            index=False,
        )

        print("\nText length statistics:")
        print(text_length.describe())

        print("\nWord count statistics:")
        print(word_count.describe())

        # Text length distribution
        plt.figure(figsize=(10, 5))

        text_length.clip(
            upper=text_length.quantile(0.99)
        ).hist(bins=50)

        plt.title(
            f"Text Length Distribution: {column}"
        )

        plt.xlabel("Characters")
        plt.ylabel("Frequency")

        save_plot(
            f"{safe_column}_text_length_distribution.png"
        )

        # Word count distribution
        plt.figure(figsize=(10, 5))

        word_count.clip(
            upper=word_count.quantile(0.99)
        ).hist(bins=50)

        plt.title(
            f"Word Count Distribution: {column}"
        )

        plt.xlabel("Words")
        plt.ylabel("Frequency")

        save_plot(
            f"{safe_column}_word_count_distribution.png"
        )


# ============================================================
# 10. NUMERICAL FEATURE ANALYSIS
# ============================================================

def analyze_numeric_features(df):

    print("\n" + "=" * 70)
    print("NUMERICAL FEATURE ANALYSIS")
    print("=" * 70)

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if not numerical_columns:

        print("No numerical columns detected.")

        return

    print(
        f"Numerical columns: {numerical_columns}"
    )

    numeric_summary = (
        df[numerical_columns]
        .describe()
        .transpose()
    )

    numeric_summary.to_csv(
        REPORT_DIR / "numeric_feature_summary.csv"
    )

    for column in numerical_columns:

        # Skip identifiers
        if "id" in str(column).lower():
            continue

        series = df[column].dropna()

        if len(series) == 0:
            continue

        # Histogram
        plt.figure(figsize=(10, 5))

        series.clip(
            lower=series.quantile(0.01),
            upper=series.quantile(0.99),
        ).hist(bins=40)

        plt.title(
            f"Distribution of {column}"
        )

        plt.xlabel(column)
        plt.ylabel("Frequency")

        filename = (
            str(column)
            .lower()
            .replace(" ", "_")
            .replace("/", "_")
        )

        save_plot(
            f"numeric_{filename}_distribution.png"
        )


# ============================================================
# 11. SLA ANALYSIS
# ============================================================

def analyze_sla(df, targets):

    print("\n" + "=" * 70)
    print("SLA ANALYSIS")
    print("=" * 70)

    sla_target = targets.get(
        "sla_breached"
    )

    if sla_target is None:

        print(
            "SLA breach target not detected. "
            "SLA analysis skipped."
        )

        return

    counts = (
        df[sla_target]
        .value_counts(dropna=False)
    )

    print("\nSLA target distribution:")
    print(counts)

    counts.to_csv(
        REPORT_DIR / "sla_distribution.csv"
    )

    plt.figure(figsize=(8, 5))

    counts.plot(kind="bar")

    plt.title("SLA Breach Distribution")
    plt.xlabel("SLA Status")
    plt.ylabel("Ticket Count")

    save_plot("sla_distribution.png")


# ============================================================
# 12. CORRELATION ANALYSIS
# ============================================================

def analyze_correlations(df):

    print("\n" + "=" * 70)
    print("CORRELATION ANALYSIS")
    print("=" * 70)

    numerical_df = df.select_dtypes(
        include=np.number
    )

    if numerical_df.shape[1] < 2:

        print(
            "Not enough numerical columns "
            "for correlation analysis."
        )

        return

    # Exclude likely identifier columns
    useful_columns = [
        column
        for column in numerical_df.columns
        if "id" not in str(column).lower()
    ]

    numerical_df = numerical_df[
        useful_columns
    ]

    if numerical_df.shape[1] < 2:

        print(
            "Not enough numerical features "
            "after excluding identifiers."
        )

        return

    correlation = numerical_df.corr()

    correlation.to_csv(
        REPORT_DIR / "correlation_matrix.csv"
    )

    plt.figure(figsize=(12, 10))

    plt.imshow(
        correlation,
        aspect="auto",
    )

    plt.colorbar(
        label="Correlation",
    )

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=90,
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns,
    )

    plt.title("Numerical Feature Correlation Matrix")

    save_plot("correlation_matrix.png")

    print("Correlation matrix generated.")


# ============================================================
# 13. EDA SUMMARY
# ============================================================

def generate_eda_summary(
    df,
    targets,
    date_column,
    text_columns,
):

    output_file = (
        REPORT_DIR / "eda_summary.txt"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8",
    ) as file:

        file.write("=" * 70 + "\n")
        file.write("EXPLORATORY DATA ANALYSIS SUMMARY\n")
        file.write("=" * 70 + "\n\n")

        file.write(
            f"Dataset rows: {len(df):,}\n"
        )

        file.write(
            f"Dataset columns: {len(df.columns)}\n"
        )

        file.write(
            f"Exact duplicate rows: "
            f"{df.duplicated().sum():,}\n"
        )

        file.write(
            f"Total missing values: "
            f"{df.isna().sum().sum():,}\n\n"
        )

        file.write("DETECTED TARGETS\n")
        file.write("-" * 50 + "\n")

        for task, column in targets.items():

            file.write(
                f"{task}: {column}\n"
            )

        file.write("\n")
        file.write("DATE COLUMN\n")
        file.write("-" * 50 + "\n")

        file.write(
            f"{date_column if date_column else 'Not detected'}\n"
        )

        file.write("\n")
        file.write("TEXT COLUMNS\n")
        file.write("-" * 50 + "\n")

        for column in text_columns:

            file.write(f"{column}\n")

        file.write("\n")
        file.write("NUMERICAL COLUMNS\n")
        file.write("-" * 50 + "\n")

        for column in df.select_dtypes(
            include=np.number
        ).columns:

            file.write(f"{column}\n")

        file.write("\n")
        file.write("EDA OUTPUTS\n")
        file.write("-" * 50 + "\n")

        file.write(
            "Generated statistics, target distributions, "
            "time trends, text analysis, numerical analysis, "
            "SLA analysis and correlation reports.\n"
        )

        file.write("\n")
        file.write("IMPORTANT LIMITATIONS\n")
        file.write("-" * 50 + "\n")

        file.write(
            "EDA identifies patterns and associations. "
            "It does not establish causation. Dataset "
            "patterns may reflect synthetic-data design, "
            "collection bias, missing information, or "
            "historical practices. Findings must be "
            "validated before production use.\n"
        )

    print(f"\nEDA summary saved: {output_file}")


# ============================================================
# 14. MAIN EXECUTION
# ============================================================

def main():

    df = load_dataset()

    # Discover columns
    targets = find_target_columns(df)
    date_column = find_datetime_column(df)
    text_columns = find_text_columns(df)

    print("\nDetected prediction targets:")

    if targets:

        for task, column in targets.items():
            print(f" - {task}: {column}")

    else:

        print("No supported targets detected.")

    print(f"\nDetected date column: {date_column}")
    print(f"Detected text columns: {text_columns}")

    # Run EDA components
    generate_basic_information(df)

    analyze_target_distribution(
        df,
        targets,
    )

    analyze_class_imbalance(
        df,
        targets,
    )

    analyze_time_trends(df)

    analyze_text_features(df)

    analyze_numeric_features(df)

    analyze_sla(
        df,
        targets,
    )

    analyze_correlations(df)

    generate_eda_summary(
        df,
        targets,
        date_column,
        text_columns,
    )

    print("\n" + "=" * 70)
    print("MODULE 12 COMPLETED")
    print("=" * 70)

    print(f"\nReports folder: {REPORT_DIR}")
    print(f"Charts folder: {PLOT_DIR}")


if __name__ == "__main__":
    main()