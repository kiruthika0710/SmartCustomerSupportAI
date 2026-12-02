"""
MODULE 16 - MODEL-READY DATA PREPARATION & TARGET ENCODING

Input:
    data/processed/splits/train.parquet
    data/processed/splits/validation.parquet
    data/processed/splits/test.parquet

Outputs:
    data/processed/model_ready/
        train_X.npz
        validation_X.npz
        test_X.npz
        train_y.parquet
        validation_y.parquet
        test_y.parquet
        feature_names.csv

    reports/model_preparation/
        missing_value_report.csv
        class_mapping.csv
        preparation_summary.txt

    models/preprocessing/
        preprocessor.joblib
        priority_label_encoder.joblib

IMPORTANT:
    Preprocessing is fitted ONLY on training data.
    Validation and test data are transformed using the fitted pipeline.
"""

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd

from scipy import sparse

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    LabelEncoder
)
from sklearn.pipeline import Pipeline

import joblib

warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_ready"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "model_preparation"
)

ARTIFACT_DIR = (
    PROJECT_ROOT
    / "models"
    / "preprocessing"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

TARGET_COLUMN = "priority"

INPUT_FILES = {
    "train": SPLIT_DIR / "train.parquet",
    "validation": SPLIT_DIR / "validation.parquet",
    "test": SPLIT_DIR / "test.parquet",
}


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def section(title):
    """Print a formatted section heading."""

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def ensure_directories():
    """Create required output directories."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    print("[INFO] Output directories created/verified.")


# ============================================================
# 4. LOAD TRAIN, VALIDATION AND TEST DATA
# ============================================================

def load_splits():

    section("LOADING MODULE 15 SPLITS")

    datasets = {}

    for split_name, file_path in INPUT_FILES.items():

        if not file_path.exists():

            raise FileNotFoundError(
                f"Missing {split_name} dataset:\n"
                f"{file_path}\n\n"
                "Please complete Module 15 first."
            )

        print(f"[INFO] Loading {split_name} dataset:")
        print(file_path)

        datasets[split_name] = pd.read_parquet(file_path)

        print(
            f"[INFO] {split_name} rows: "
            f"{len(datasets[split_name]):,}"
        )

        print(
            f"[INFO] {split_name} columns: "
            f"{len(datasets[split_name].columns):,}"
        )

    # --------------------------------------------------------
    # TARGET VALIDATION
    # --------------------------------------------------------

    for split_name, df in datasets.items():

        if TARGET_COLUMN not in df.columns:

            raise ValueError(
                f"Target column '{TARGET_COLUMN}' "
                f"not found in {split_name} dataset."
            )

        if df[TARGET_COLUMN].isna().any():

            raise ValueError(
                f"Missing target values found in "
                f"{split_name} dataset."
            )

    # --------------------------------------------------------
    # SCHEMA VALIDATION
    # --------------------------------------------------------

    train_columns = list(datasets["train"].columns)

    for split_name, df in datasets.items():

        if list(df.columns) != train_columns:

            raise ValueError(
                f"Schema mismatch detected in {split_name} dataset."
            )

    print("[INFO] All split schemas are consistent.")

    return datasets


# ============================================================
# 5. SEPARATE FEATURES AND TARGET
# ============================================================

def split_features_targets(datasets):

    section("SEPARATING FEATURES AND TARGET")

    X = {}
    y = {}

    for split_name, df in datasets.items():

        # Remove target from input features
        X[split_name] = df.drop(
            columns=[TARGET_COLUMN]
        )

        # Extract target separately
        y[split_name] = df[TARGET_COLUMN].astype(str)

    feature_columns = list(X["train"].columns)

    if not feature_columns:

        raise ValueError(
            "No input features found."
        )

    print(
        f"[INFO] Input feature count: "
        f"{len(feature_columns)}"
    )

    print(
        f"[INFO] Target column: "
        f"{TARGET_COLUMN}"
    )

    return X, y, feature_columns


# ============================================================
# 6. DETECT NUMERIC AND CATEGORICAL FEATURES
# ============================================================

def detect_feature_types(X_train):

    section("FEATURE TYPE DETECTION")

    numeric_columns = (
        X_train
        .select_dtypes(
            include=["number", "bool"]
        )
        .columns
        .tolist()
    )

    categorical_columns = [
        column
        for column in X_train.columns
        if column not in numeric_columns
    ]

    print(
        f"[INFO] Numeric/bool features: "
        f"{len(numeric_columns)}"
    )

    print(
        f"[INFO] Categorical features: "
        f"{len(categorical_columns)}"
    )

    print("\nNumeric features:")

    for column in numeric_columns:
        print(f" - {column}")

    print("\nCategorical features:")

    for column in categorical_columns:
        print(f" - {column}")

    return numeric_columns, categorical_columns


# ============================================================
# 7. BUILD PREPROCESSING PIPELINE
# ============================================================

def build_preprocessor(
    numeric_columns,
    categorical_columns
):

    transformers = []

    # --------------------------------------------------------
    # NUMERIC PIPELINE
    # --------------------------------------------------------

    if numeric_columns:

        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median"
                    )
                ),

                (
                    "scaler",
                    StandardScaler(
                        with_mean=False
                    )
                ),
            ]
        )

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_columns
            )
        )

    # --------------------------------------------------------
    # CATEGORICAL PIPELINE
    # --------------------------------------------------------

    if categorical_columns:

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent"
                    )
                ),

                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=True
                    )
                ),
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        )

    # --------------------------------------------------------
    # COMBINE PIPELINES
    # --------------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=False
    )

    return preprocessor


# ============================================================
# 8. MISSING VALUE ANALYSIS
# ============================================================

def check_missing_values(X):

    section("MISSING VALUE ANALYSIS")

    report = []

    for split_name, frame in X.items():

        missing_total = int(
            frame.isna().sum().sum()
        )

        total_cells = (
            len(frame)
            * len(frame.columns)
        )

        missing_percentage = (
            missing_total / total_cells * 100
            if total_cells > 0
            else 0
        )

        report.append(
            {
                "split": split_name,
                "rows": len(frame),
                "features": len(frame.columns),
                "missing_values_total": missing_total,
                "missing_cells_percent": (
                    missing_percentage
                ),
            }
        )

    missing_report = pd.DataFrame(report)

    print(
        missing_report.to_string(
            index=False
        )
    )

    missing_report.to_csv(
        REPORT_DIR / "missing_value_report.csv",
        index=False
    )

    print(
        "[INFO] Missing value report saved."
    )

    return missing_report


# ============================================================
# 9. FIT PREPROCESSOR ON TRAINING DATA ONLY
# ============================================================

def fit_preprocessor(
    preprocessor,
    X_train
):

    section(
        "FITTING PREPROCESSOR ON TRAIN DATA ONLY"
    )

    print(
        "[INFO] Fitting preprocessing pipeline..."
    )

    X_train_prepared = (
        preprocessor.fit_transform(
            X_train
        )
    )

    print(
        "[INFO] Training transformation completed."
    )

    print(
        f"[INFO] Training transformed shape: "
        f"{X_train_prepared.shape}"
    )

    return X_train_prepared


# ============================================================
# 10. TRANSFORM VALIDATION AND TEST DATA
# ============================================================

def transform_other_splits(
    preprocessor,
    X
):

    section(
        "TRANSFORMING VALIDATION AND TEST"
    )

    X_prepared = {}

    # Train has already been fitted/transformed
    # by fit_preprocessor().
    # This function transforms validation/test.

    for split_name in [
        "validation",
        "test"
    ]:

        print(
            f"[INFO] Transforming {split_name}..."
        )

        X_prepared[split_name] = (
            preprocessor.transform(
                X[split_name]
            )
        )

        print(
            f"[INFO] {split_name} transformed shape: "
            f"{X_prepared[split_name].shape}"
        )

    return X_prepared


# ============================================================
# 11. SAVE FEATURE MATRICES
# ============================================================

def save_feature_matrices(
    X_prepared
):

    section(
        "SAVING PREPARED FEATURE MATRICES"
    )

    for split_name, matrix in X_prepared.items():

        # Ensure sparse format to reduce memory use
        if not sparse.issparse(matrix):

            matrix = sparse.csr_matrix(
                matrix
            )

        matrix = matrix.tocsr()

        output_path = (
            OUTPUT_DIR
            / f"{split_name}_X.npz"
        )

        sparse.save_npz(
            output_path,
            matrix,
            compressed=True
        )

        print(
            f"[INFO] Saved {split_name} matrix:"
        )

        print(output_path)


# ============================================================
# 12. TARGET LABEL ENCODING
# ============================================================

def encode_targets(y):

    section(
        "TARGET LABEL ENCODING"
    )

    label_encoder = LabelEncoder()

    # Fit target encoder ONLY on training labels
    label_encoder.fit(
        y["train"]
    )

    print(
        "[INFO] Priority class mapping:"
    )

    mapping = pd.DataFrame(
        {
            "priority_label":
                label_encoder.classes_,

            "encoded_value":
                label_encoder.transform(
                    label_encoder.classes_
                ),
        }
    )

    print(
        mapping.to_string(
            index=False
        )
    )

    mapping.to_csv(
        REPORT_DIR / "class_mapping.csv",
        index=False
    )

    # --------------------------------------------------------
    # ENCODE EACH SPLIT
    # --------------------------------------------------------

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        encoded_target = (
            label_encoder.transform(
                y[split_name]
            )
        )

        target_output = pd.DataFrame(
            {
                TARGET_COLUMN:
                    y[split_name].values,

                "encoded_target":
                    encoded_target,
            }
        )

        output_path = (
            OUTPUT_DIR
            / f"{split_name}_y.parquet"
        )

        target_output.to_parquet(
            output_path,
            index=False
        )

        print(
            f"[INFO] Saved {split_name} target:"
        )

        print(output_path)

    return label_encoder, mapping


# ============================================================
# 13. SAVE FEATURE NAMES AND ARTIFACTS
# ============================================================

def save_artifacts(
    preprocessor,
    label_encoder
):

    section(
        "SAVING PREPROCESSING ARTIFACTS"
    )

    # --------------------------------------------------------
    # FEATURE NAMES
    # --------------------------------------------------------

    feature_names = (
        preprocessor
        .get_feature_names_out()
    )

    feature_names_df = pd.DataFrame(
        {
            "feature_name":
                feature_names
        }
    )

    feature_names_df.to_csv(
        OUTPUT_DIR / "feature_names.csv",
        index=False
    )

    print(
        f"[INFO] Prepared feature count: "
        f"{len(feature_names):,}"
    )

    # --------------------------------------------------------
    # SAVE PREPROCESSOR
    # --------------------------------------------------------

    preprocessor_path = (
        ARTIFACT_DIR
        / "preprocessor.joblib"
    )

    joblib.dump(
        preprocessor,
        preprocessor_path
    )

    print(
        f"[INFO] Preprocessor saved:"
    )

    print(preprocessor_path)

    # --------------------------------------------------------
    # SAVE TARGET ENCODER
    # --------------------------------------------------------

    encoder_path = (
        ARTIFACT_DIR
        / "priority_label_encoder.joblib"
    )

    joblib.dump(
        label_encoder,
        encoder_path
    )

    print(
        "[INFO] Label encoder saved:"
    )

    print(encoder_path)

    return feature_names


# ============================================================
# 14. GENERATE SUMMARY REPORT
# ============================================================

def generate_summary(
    feature_columns,
    numeric_columns,
    categorical_columns,
    feature_names,
    datasets,
    mapping,
    missing_report,
    elapsed_time
):

    section(
        "MODULE 16 PREPARATION SUMMARY"
    )

    summary_path = (
        REPORT_DIR
        / "preparation_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "MODULE 16 - MODEL-READY DATA PREPARATION\n"
        )

        file.write(
            "=" * 60 + "\n"
        )

        file.write(
            f"Target: {TARGET_COLUMN}\n"
        )

        file.write(
            f"Input features: {len(feature_columns)}\n"
        )

        file.write(
            f"Numeric/bool features: "
            f"{len(numeric_columns)}\n"
        )

        file.write(
            f"Categorical features: "
            f"{len(categorical_columns)}\n"
        )

        file.write(
            f"Prepared feature count: "
            f"{len(feature_names)}\n"
        )

        file.write(
            f"Training rows: "
            f"{len(datasets['train']):,}\n"
        )

        file.write(
            f"Validation rows: "
            f"{len(datasets['validation']):,}\n"
        )

        file.write(
            f"Test rows: "
            f"{len(datasets['test']):,}\n"
        )

        file.write(
            "Preprocessor fitted on training only: YES\n"
        )

        file.write(
            "Validation/test transformed using "
            "training-fitted preprocessor: YES\n"
        )

        file.write(
            f"Elapsed time: "
            f"{elapsed_time:.2f} seconds\n"
        )

        file.write(
            "\nPriority class mapping:\n"
        )

        file.write(
            mapping.to_string(
                index=False
            )
        )

        file.write(
            "\n\nMissing-value report:\n"
        )

        file.write(
            missing_report.to_string(
                index=False
            )
        )

    print(
        f"[INFO] Summary report saved:"
    )

    print(summary_path)


# ============================================================
# 15. MAIN WORKFLOW
# ============================================================

def main():

    start_time = time.time()

    section(
        "MODULE 16 - MODEL-READY DATA PREPARATION"
    )

    # Create output directories
    ensure_directories()

    # Step 1: Load split datasets
    datasets = load_splits()

    # Step 2: Separate features and target
    X, y, feature_columns = (
        split_features_targets(
            datasets
        )
    )

    # Step 3: Missing-value analysis
    missing_report = (
        check_missing_values(
            X
        )
    )

    # Step 4: Detect feature types
    numeric_columns, categorical_columns = (
        detect_feature_types(
            X["train"]
        )
    )

    # Step 5: Build preprocessing pipeline
    preprocessor = (
        build_preprocessor(
            numeric_columns,
            categorical_columns
        )
    )

    # Step 6: Fit on training ONLY
    X_train_prepared = (
        fit_preprocessor(
            preprocessor,
            X["train"]
        )
    )

    # Step 7: Transform validation and test
    X_prepared = (
        transform_other_splits(
            preprocessor,
            X
        )
    )

    # Add transformed training matrix
    X_prepared["train"] = (
        X_train_prepared
    )

    # Step 8: Save matrices
    save_feature_matrices(
        X_prepared
    )

    # Step 9: Encode target labels
    label_encoder, mapping = (
        encode_targets(
            y
        )
    )

    # Step 10: Save fitted artifacts
    feature_names = (
        save_artifacts(
            preprocessor,
            label_encoder
        )
    )

    # Step 11: Generate summary
    elapsed_time = (
        time.time() - start_time
    )

    generate_summary(
        feature_columns,
        numeric_columns,
        categorical_columns,
        feature_names,
        datasets,
        mapping,
        missing_report,
        elapsed_time
    )

    # --------------------------------------------------------
    # FINAL STATUS
    # --------------------------------------------------------

    section(
        "MODULE 16 FINISHED SUCCESSFULLY"
    )

    print(
        "[SUCCESS] Model-ready data preparation completed."
    )

    print(
        f"[SUCCESS] Training records: "
        f"{len(datasets['train']):,}"
    )

    print(
        f"[SUCCESS] Validation records: "
        f"{len(datasets['validation']):,}"
    )

    print(
        f"[SUCCESS] Testing records: "
        f"{len(datasets['test']):,}"
    )

    print(
        f"[SUCCESS] Final transformed features: "
        f"{len(feature_names):,}"
    )

    print(
        f"[SUCCESS] Total execution time: "
        f"{elapsed_time:.2f} seconds"
    )


# ============================================================
# 16. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print(
            "\n[ERROR] Module 16 failed:"
        )

        print(error)

        raise