
"""
MODULE 22 - MODEL VERSIONING, REGISTRY & ARTIFACT MANAGEMENT

Purpose:
    - Register the finalized ML model
    - Create automatic model versions
    - Store model artifacts
    - Record metadata and evaluation metrics
    - Generate SHA-256 model integrity hashes
    - Maintain a model registry
    - Track the latest registered model

Input:
    models/final/final_priority_model.joblib
    models/final/final_priority_model_metadata.joblib
    reports/final_evaluation/final_test_evaluation_results.csv
    data/processed/model_ready/feature_names.csv

Output:
    models/registry/priority_model/v001/
    models/registry/priority_model/registry.csv
    models/registry/priority_model/latest.json
    reports/model_registry/

Author: Smart Customer Support AI Project
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import time
import warnings

import joblib
import pandas as pd


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FINAL_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "final"
    / "final_priority_model.joblib"
)

FINAL_METADATA_PATH = (
    PROJECT_ROOT
    / "models"
    / "final"
    / "final_priority_model_metadata.joblib"
)

FINAL_EVALUATION_PATH = (
    PROJECT_ROOT
    / "reports"
    / "final_evaluation"
    / "final_test_evaluation_results.csv"
)

FEATURE_NAMES_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_ready"
    / "feature_names.csv"
)

REGISTRY_ROOT = (
    PROJECT_ROOT
    / "models"
    / "registry"
    / "priority_model"
)

REPORTS_ROOT = (
    PROJECT_ROOT
    / "reports"
    / "model_registry"
)

REGISTRY_CSV_PATH = (
    REGISTRY_ROOT
    / "registry.csv"
)

LATEST_MODEL_PATH = (
    REGISTRY_ROOT
    / "latest.json"
)

MODEL_NAME = "smart_customer_support_priority_model"

PROJECT_NAME = (
    "Smart Customer Support Ticket Prioritization "
    "and SLA Risk Prediction System"
)

MODEL_STATUS = "REGISTERED"


# ============================================================
# UTILITIES
# ============================================================

def section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def create_directories():

    REGISTRY_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )


def calculate_sha256(file_path):

    sha256_hash = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            sha256_hash.update(chunk)

    return sha256_hash.hexdigest()


def get_file_size_mb(file_path):

    size_bytes = Path(file_path).stat().st_size

    return round(
        size_bytes / (1024 * 1024),
        4
    )


def get_utc_timestamp():

    return datetime.now(
        timezone.utc
    ).isoformat()


def get_model_version():

    existing_versions = []

    if REGISTRY_ROOT.exists():

        for folder in REGISTRY_ROOT.iterdir():

            if not folder.is_dir():
                continue

            folder_name = folder.name

            if (
                folder_name.startswith("v")
                and folder_name[1:].isdigit()
            ):

                existing_versions.append(
                    int(folder_name[1:])
                )

    if not existing_versions:

        next_version = 1

    else:

        next_version = max(
            existing_versions
        ) + 1

    return f"v{next_version:03d}"


# ============================================================
# LOAD FINAL MODEL
# ============================================================

def load_final_model():

    section("LOADING FINAL MODEL")

    if not FINAL_MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Final model not found:\n"
            f"{FINAL_MODEL_PATH}\n\n"
            "Run Module 20 first."
        )

    model = joblib.load(
        FINAL_MODEL_PATH
    )

    print("[SUCCESS] Final model loaded.")

    print(
        f"[INFO] Model class: "
        f"{type(model).__name__}"
    )

    return model


# ============================================================
# LOAD MODEL METADATA
# ============================================================

def load_model_metadata():

    section("LOADING MODEL METADATA")

    metadata = {}

    if FINAL_METADATA_PATH.exists():

        try:

            loaded_metadata = joblib.load(
                FINAL_METADATA_PATH
            )

            if isinstance(
                loaded_metadata,
                dict
            ):

                metadata = loaded_metadata

                print(
                    "[SUCCESS] Final model metadata loaded."
                )

            else:

                print(
                    "[WARNING] Metadata file does not "
                    "contain a dictionary."
                )

        except Exception as error:

            print(
                f"[WARNING] Metadata loading failed: "
                f"{error}"
            )

    else:

        print(
            "[WARNING] Model metadata file not found."
        )

    print(
        f"[INFO] Metadata fields: "
        f"{len(metadata)}"
    )

    return metadata


# ============================================================
# LOAD FEATURE INFORMATION
# ============================================================

def load_feature_information():

    section("LOADING FEATURE INFORMATION")

    feature_names = []

    if FEATURE_NAMES_PATH.exists():

        try:

            feature_df = pd.read_csv(
                FEATURE_NAMES_PATH
            )

            if len(feature_df.columns) == 1:

                feature_names = (
                    feature_df.iloc[:, 0]
                    .astype(str)
                    .tolist()
                )

            else:

                possible_columns = [
                    "feature",
                    "feature_name",
                    "name",
                    "features"
                ]

                selected_column = None

                for column in possible_columns:

                    if column in feature_df.columns:

                        selected_column = column

                        break

                if selected_column is not None:

                    feature_names = (
                        feature_df[
                            selected_column
                        ]
                        .astype(str)
                        .tolist()
                    )

                else:

                    feature_names = (
                        feature_df.iloc[:, 0]
                        .astype(str)
                        .tolist()
                    )

            print(
                f"[SUCCESS] Features loaded: "
                f"{len(feature_names)}"
            )

        except Exception as error:

            print(
                f"[WARNING] Feature information "
                f"could not be loaded: {error}"
            )

    else:

        print(
            "[WARNING] Feature names file not found."
        )

    return feature_names


# ============================================================
# LOAD EVALUATION METRICS
# ============================================================

def load_evaluation_metrics():

    section("LOADING FINAL EVALUATION METRICS")

    metrics = {}

    if not FINAL_EVALUATION_PATH.exists():

        print(
            "[WARNING] Final evaluation CSV "
            "not found."
        )

        return metrics

    try:

        evaluation_df = pd.read_csv(
            FINAL_EVALUATION_PATH
        )

        if evaluation_df.empty:

            print(
                "[WARNING] Evaluation CSV is empty."
            )

            return metrics

        # The evaluation CSV may have different
        # formats depending on Module 20.
        #
        # We preserve the first row's numeric
        # metric columns as available registry metrics.

        first_row = evaluation_df.iloc[0]

        for column in evaluation_df.columns:

            value = first_row[column]

            if pd.isna(value):

                continue

            if isinstance(
                value,
                (int, float)
            ):

                metrics[str(column)] = float(
                    value
                )

            else:

                try:

                    numeric_value = float(value)

                    metrics[str(column)] = (
                        numeric_value
                    )

                except (
                    ValueError,
                    TypeError
                ):

                    continue

        print(
            f"[SUCCESS] Evaluation metrics "
            f"loaded: {len(metrics)}"
        )

        if metrics:

            for name, value in metrics.items():

                print(
                    f"[INFO] {name}: {value}"
                )

    except Exception as error:

        print(
            f"[WARNING] Metric loading failed: "
            f"{error}"
        )

    return metrics


# ============================================================
# CREATE MODEL VERSION FOLDER
# ============================================================

def create_version_folder(version):

    section("CREATING MODEL VERSION")

    version_folder = (
        REGISTRY_ROOT
        / version
    )

    if version_folder.exists():

        raise FileExistsError(
            f"Version already exists: "
            f"{version_folder}"
        )

    version_folder.mkdir(
        parents=True,
        exist_ok=False
    )

    print(
        f"[SUCCESS] Version folder created."
    )

    print(
        f"[INFO] Version: {version}"
    )

    print(
        f"[INFO] Folder: {version_folder}"
    )

    return version_folder


# ============================================================
# COPY MODEL ARTIFACT
# ============================================================

def copy_model_artifact(
    version_folder
):

    section("COPYING MODEL ARTIFACT")

    registered_model_path = (
        version_folder
        / "model.joblib"
    )

    shutil.copy2(
        FINAL_MODEL_PATH,
        registered_model_path
    )

    print(
        "[SUCCESS] Model artifact copied."
    )

    print(
        f"[INFO] Source: {FINAL_MODEL_PATH}"
    )

    print(
        f"[INFO] Destination: "
        f"{registered_model_path}"
    )

    return registered_model_path


# ============================================================
# COPY MODEL METADATA ARTIFACT
# ============================================================

def copy_model_metadata_artifact(
    version_folder
):

    section("COPYING MODEL METADATA ARTIFACT")

    if not FINAL_METADATA_PATH.exists():

        print(
            "[WARNING] Final metadata artifact "
            "does not exist."
        )

        return None

    registered_metadata_path = (
        version_folder
        / "model_metadata.joblib"
    )

    shutil.copy2(
        FINAL_METADATA_PATH,
        registered_metadata_path
    )

    print(
        "[SUCCESS] Metadata artifact copied."
    )

    return registered_metadata_path


# ============================================================
# BUILD REGISTRY METADATA
# ============================================================

def build_registry_metadata(
    version,
    model,
    metadata,
    feature_names,
    metrics,
    registered_model_path
):

    section("BUILDING REGISTRY METADATA")

    metadata_dict = {

        "model_name": MODEL_NAME,

        "project_name": PROJECT_NAME,

        "model_version": version,

        "model_status": MODEL_STATUS,

        "model_algorithm": (
            metadata.get(
                "selected_model",
                metadata.get(
                    "model_name",
                    type(model).__name__
                )
            )
        ),

        "model_type": (
            type(model).__name__
        ),

        "registration_timestamp_utc": (
            get_utc_timestamp()
        ),

        "artifact_path": str(
            registered_model_path
        ),

        "artifact_filename": (
            registered_model_path.name
        ),

        "artifact_size_mb": (
            get_file_size_mb(
                registered_model_path
            )
        ),

        "artifact_sha256": (
            calculate_sha256(
                registered_model_path
            )
        ),

        "feature_count": (
            len(feature_names)
        ),

        "feature_names": (
            feature_names
        ),

        "evaluation_metrics": (
            metrics
        ),

        "source_model_path": (
            str(FINAL_MODEL_PATH)
        ),

        "source_metadata_path": (
            str(FINAL_METADATA_PATH)
        ),

        "source_evaluation_path": (
            str(FINAL_EVALUATION_PATH)
        ),

        "registry_location": (
            str(REGISTRY_ROOT)
        ),

        "python_model_library": (
            "scikit-learn"
        ),

        "project_dataset": (
            "Hugging Face support-ticket dataset"
        ),

        "dataset_note": (
            "The dataset used in this project "
            "contains synthetic support-ticket data."
        )
    }

    print(
        "[SUCCESS] Registry metadata created."
    )

    print(
        f"[INFO] Version: {version}"
    )

    print(
        f"[INFO] Algorithm: "
        f"{metadata_dict['model_algorithm']}"
    )

    print(
        f"[INFO] Model type: "
        f"{metadata_dict['model_type']}"
    )

    print(
        f"[INFO] Feature count: "
        f"{metadata_dict['feature_count']}"
    )

    print(
        f"[INFO] Artifact size: "
        f"{metadata_dict['artifact_size_mb']} MB"
    )

    return metadata_dict


# ============================================================
# SAVE JSON METADATA
# ============================================================

def save_model_metadata(
    version_folder,
    metadata_dict
):

    section("SAVING MODEL METADATA")

    metadata_path = (
        version_folder
        / "model_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata_dict,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    print(
        "[SUCCESS] JSON metadata saved."
    )

    print(
        f"[INFO] File: {metadata_path}"
    )

    return metadata_path


# ============================================================
# CREATE MODEL MANIFEST
# ============================================================

def create_manifest(
    version_folder,
    metadata_dict
):

    section("CREATING MODEL MANIFEST")

    manifest = {

        "manifest_version": "1.0",

        "model_name": MODEL_NAME,

        "model_version": (
            metadata_dict["model_version"]
        ),

        "created_at": (
            metadata_dict[
                "registration_timestamp_utc"
            ]
        ),

        "artifact": {

            "filename": "model.joblib",

            "size_mb": (
                metadata_dict[
                    "artifact_size_mb"
                ]
            ),

            "sha256": (
                metadata_dict[
                    "artifact_sha256"
                ]
            )
        },

        "metadata_file": (
            "model_metadata.json"
        ),

        "model_type": (
            metadata_dict[
                "model_type"
            ]
        ),

        "feature_count": (
            metadata_dict[
                "feature_count"
            ]
        ),

        "status": (
            metadata_dict[
                "model_status"
            ]
        )
    }

    manifest_path = (
        version_folder
        / "manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    print(
        "[SUCCESS] Manifest created."
    )

    print(
        f"[INFO] File: {manifest_path}"
    )

    return manifest_path


# ============================================================
# UPDATE REGISTRY CSV
# ============================================================

def update_registry_csv(
    metadata_dict
):

    section("UPDATING MODEL REGISTRY")

    registry_record = {

        "model_name": (
            metadata_dict["model_name"]
        ),

        "model_version": (
            metadata_dict["model_version"]
        ),

        "model_algorithm": (
            metadata_dict["model_algorithm"]
        ),

        "model_type": (
            metadata_dict["model_type"]
        ),

        "registration_timestamp_utc": (
            metadata_dict[
                "registration_timestamp_utc"
            ]
        ),

        "model_status": (
            metadata_dict["model_status"]
        ),

        "artifact_path": (
            metadata_dict["artifact_path"]
        ),

        "artifact_size_mb": (
            metadata_dict["artifact_size_mb"]
        ),

        "artifact_sha256": (
            metadata_dict["artifact_sha256"]
        ),

        "feature_count": (
            metadata_dict["feature_count"]
        )
    }

    # Add available numeric evaluation metrics
    for metric_name, metric_value in (
        metadata_dict[
            "evaluation_metrics"
        ].items()
    ):

        registry_record[
            f"metric_{metric_name}"
        ] = metric_value

    new_record_df = pd.DataFrame(
        [registry_record]
    )

    if REGISTRY_CSV_PATH.exists():

        existing_df = pd.read_csv(
            REGISTRY_CSV_PATH
        )

        updated_df = pd.concat(
            [
                existing_df,
                new_record_df
            ],
            ignore_index=True
        )

    else:

        updated_df = new_record_df

    updated_df.to_csv(
        REGISTRY_CSV_PATH,
        index=False
    )

    print(
        "[SUCCESS] Registry CSV updated."
    )

    print(
        f"[INFO] Total registered versions: "
        f"{len(updated_df)}"
    )

    print(
        f"[INFO] Registry: "
        f"{REGISTRY_CSV_PATH}"
    )

    return updated_df


# ============================================================
# UPDATE LATEST MODEL POINTER
# ============================================================

def update_latest_model(
    metadata_dict
):

    section("UPDATING LATEST MODEL POINTER")

    latest_information = {

        "model_name": (
            metadata_dict["model_name"]
        ),

        "latest_version": (
            metadata_dict["model_version"]
        ),

        "model_status": (
            metadata_dict["model_status"]
        ),

        "artifact_path": (
            metadata_dict["artifact_path"]
        ),

        "artifact_sha256": (
            metadata_dict["artifact_sha256"]
        ),

        "updated_at_utc": (
            get_utc_timestamp()
        )
    }

    with open(
        LATEST_MODEL_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            latest_information,
            file,
            indent=4
        )

    print(
        "[SUCCESS] Latest model pointer updated."
    )

    print(
        f"[INFO] Latest version: "
        f"{metadata_dict['model_version']}"
    )

    print(
        f"[INFO] File: {LATEST_MODEL_PATH}"
    )


# ============================================================
# GENERATE REGISTRY REPORT
# ============================================================

def generate_registry_report(
    registry_df
):

    section("GENERATING REGISTRY REPORT")

    report_path = (
        REPORTS_ROOT
        / "model_registry_report.csv"
    )

    registry_df.to_csv(
        report_path,
        index=False
    )

    summary_path = (
        REPORTS_ROOT
        / "registry_summary.txt"
    )

    lines = [

        "=" * 75,

        "MODULE 22 - MODEL REGISTRY SUMMARY",

        "=" * 75,

        "",

        f"Project: {PROJECT_NAME}",

        f"Model Name: {MODEL_NAME}",

        f"Registered Models: {len(registry_df)}",

        f"Latest Version: {registry_df.iloc[-1]['model_version']}",

        f"Registry Location: {REGISTRY_ROOT}",

        "",

        "REGISTERED MODEL VERSIONS",

        "-" * 75
    ]

    for _, row in registry_df.iterrows():

        lines.append(
            f"Version: {row['model_version']}"
        )

        lines.append(
            f"Algorithm: {row['model_algorithm']}"
        )

        lines.append(
            f"Model Type: {row['model_type']}"
        )

        lines.append(
            f"Status: {row['model_status']}"
        )

        lines.append(
            f"Artifact Size: "
            f"{row['artifact_size_mb']} MB"
        )

        lines.append(
            f"SHA-256: {row['artifact_sha256']}"
        )

        lines.append(
            ""
        )

    lines.extend([

        "=" * 75,

        "REGISTRY SUMMARY COMPLETED",

        "=" * 75
    ])

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(lines)
        )

    print(
        "[SUCCESS] Registry report generated."
    )

    print(
        f"[INFO] CSV report: {report_path}"
    )

    print(
        f"[INFO] Summary: {summary_path}"
    )


# ============================================================
# VERIFY REGISTERED MODEL
# ============================================================

def verify_registered_model(
    registered_model_path,
    expected_hash
):

    section("VERIFYING REGISTERED MODEL")

    if not registered_model_path.exists():

        raise FileNotFoundError(
            "Registered model artifact "
            "was not found."
        )

    actual_hash = calculate_sha256(
        registered_model_path
    )

    if actual_hash == expected_hash:

        print(
            "[SUCCESS] SHA-256 integrity check passed."
        )

        print(
            "[INFO] Model artifact is unchanged."
        )

        return True

    else:

        print(
            "[ERROR] SHA-256 integrity check failed."
        )

        print(
            f"[INFO] Expected hash: {expected_hash}"
        )

        print(
            f"[INFO] Actual hash: {actual_hash}"
        )

        return False


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.time()

    section(
        "MODULE 22 - MODEL VERSIONING & REGISTRY"
    )

    print(
        f"[INFO] Project root: {PROJECT_ROOT}"
    )

    print(
        f"[INFO] Registry root: {REGISTRY_ROOT}"
    )

    create_directories()

    # Step 1: Load finalized model
    model = load_final_model()

    # Step 2: Load metadata
    metadata = load_model_metadata()

    # Step 3: Load feature information
    feature_names = (
        load_feature_information()
    )

    # Step 4: Load evaluation metrics
    metrics = (
        load_evaluation_metrics()
    )

    # Step 5: Determine new model version
    version = get_model_version()

    print(
        f"\n[INFO] New model version: {version}"
    )

    # Step 6: Create version folder
    version_folder = (
        create_version_folder(
            version
        )
    )

    # Step 7: Copy finalized model
    registered_model_path = (
        copy_model_artifact(
            version_folder
        )
    )

    # Step 8: Copy model metadata
    copy_model_metadata_artifact(
        version_folder
    )

    # Step 9: Build registry metadata
    metadata_dict = (
        build_registry_metadata(
            version,
            model,
            metadata,
            feature_names,
            metrics,
            registered_model_path
        )
    )

    # Step 10: Save metadata JSON
    save_model_metadata(
        version_folder,
        metadata_dict
    )

    # Step 11: Create manifest
    create_manifest(
        version_folder,
        metadata_dict
    )

    # Step 12: Verify artifact hash
    verification_result = (
        verify_registered_model(
            registered_model_path,
            metadata_dict[
                "artifact_sha256"
            ]
        )
    )

    if not verification_result:

        raise RuntimeError(
            "Model artifact integrity "
            "verification failed."
        )

    # Step 13: Update registry CSV
    registry_df = (
        update_registry_csv(
            metadata_dict
        )
    )

    # Step 14: Update latest pointer
    update_latest_model(
        metadata_dict
    )

    # Step 15: Generate registry reports
    generate_registry_report(
        registry_df
    )

    execution_time = (
        time.time() - start_time
    )

    section(
        "MODULE 22 COMPLETED SUCCESSFULLY"
    )

    print(
        "[SUCCESS] Model registered."
    )

    print(
        f"[SUCCESS] Model version: {version}"
    )

    print(
        "[SUCCESS] Model artifact copied."
    )

    print(
        "[SUCCESS] Metadata generated."
    )

    print(
        "[SUCCESS] SHA-256 integrity verified."
    )

    print(
        "[SUCCESS] Registry CSV updated."
    )

    print(
        "[SUCCESS] Latest model pointer updated."
    )

    print(
        "[SUCCESS] Registry reports generated."
    )

    print(
        f"[SUCCESS] Execution time: "
        f"{execution_time:.2f} seconds"
    )

    print(
        f"[SUCCESS] Registry location: "
        f"{REGISTRY_ROOT}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        section(
            "MODULE 22 FAILED"
        )

        print(
            f"[ERROR] {error}"
        )

        raise
