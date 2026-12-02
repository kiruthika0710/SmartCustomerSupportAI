from pathlib import Path
from datetime import datetime, timezone

from datasets import load_dataset


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

OUTPUT_FILE = RAW_DATA_DIR / "support_tickets_humans_only.parquet"


# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------

DATASET_ID = "s2pidape/support-ticket-dataset"
DATASET_CONFIG = "humans_only"
DATASET_SPLIT = "train"


# --------------------------------------------------
# DOWNLOAD DATASET
# --------------------------------------------------

def download_dataset():

    print("=" * 70)
    print("SMART CUSTOMER SUPPORT - DATASET ACQUISITION")
    print("=" * 70)

    print(f"Dataset ID      : {DATASET_ID}")
    print(f"Configuration   : {DATASET_CONFIG}")
    print(f"Split          : {DATASET_SPLIT}")
    print(f"Output location : {OUTPUT_FILE}")

    print("\nDownloading dataset...")
    print("This may take some time depending on your internet connection.")

    dataset = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split=DATASET_SPLIT
    )

    print("\nDownload completed.")

    print("-" * 70)
    print("DATASET INFORMATION")
    print("-" * 70)

    print(f"Number of rows    : {len(dataset):,}")
    print(f"Number of columns : {len(dataset.column_names)}")

    print("\nColumn names:")

    for column in dataset.column_names:
        print(f"- {column}")

    # Convert to pandas DataFrame
    dataframe = dataset.to_pandas()

    print("\nSaving dataset as Parquet...")

    dataframe.to_parquet(
        OUTPUT_FILE,
        index=False
    )

    print("\nDataset successfully saved.")

    print("-" * 70)
    print("FILE VERIFICATION")
    print("-" * 70)

    print(f"File exists : {OUTPUT_FILE.exists()}")

    if OUTPUT_FILE.exists():

        file_size_mb = OUTPUT_FILE.stat().st_size / (1024 * 1024)

        print(f"File size   : {file_size_mb:.2f} MB")

    print(f"Rows saved  : {len(dataframe):,}")
    print(f"Columns     : {len(dataframe.columns)}")

    print("\nFirst 5 records:")

    print(
        dataframe[
            [
                "ticket_id",
                "created_at",
                "issue_description",
                "category",
                "priority",
                "assigned_team",
                "sla_target_hours",
                "sla_breached"
            ]
        ].head()
    )

    print("\n" + "=" * 70)
    print("DATASET ACQUISITION COMPLETED SUCCESSFULLY")
    print("=" * 70)


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    download_dataset()