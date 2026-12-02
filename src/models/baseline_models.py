"""
MODULE 17 - BASELINE MACHINE LEARNING MODELS

Project:
Smart Customer Support Ticket Prioritization,
SLA Risk Prediction and Intelligent Routing System

Input:
    data/processed/model_ready/train_X.npz
    data/processed/model_ready/validation_X.npz
    data/processed/model_ready/train_y.parquet
    data/processed/model_ready/validation_y.parquet

Models:
    1. Dummy Classifier
    2. Logistic Regression
    3. Decision Tree
    4. Random Forest
    5. Extra Trees

Outputs:
    models/baseline/
        dummy_classifier.joblib
        logistic_regression.joblib
        decision_tree.joblib
        random_forest.joblib
        extra_trees.joblib

    reports/baseline_models/
        baseline_model_comparison.csv
        classification_report_<model>.csv
        confusion_matrix_<model>.csv
        baseline_summary.txt

IMPORTANT:
    - Test data is NOT used in this module.
    - Model comparison uses validation data.
    - A configurable training sample is used for computationally
      expensive models.
"""

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd

from scipy import sparse

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from sklearn.model_selection import train_test_split

import joblib

warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_ready"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "baseline"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "baseline_models"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

RANDOM_STATE = 42

# Limit training sample size for manageable runtime.
MAX_TRAINING_SAMPLES = 150_000

TARGET_COLUMN = "priority"

TRAIN_X_PATH = DATA_DIR / "train_X.npz"
VALIDATION_X_PATH = DATA_DIR / "validation_X.npz"

TRAIN_Y_PATH = DATA_DIR / "train_y.parquet"
VALIDATION_Y_PATH = DATA_DIR / "validation_y.parquet"


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def section(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def create_directories():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("[INFO] Output directories verified.")


# ============================================================
# 4. LOAD MODEL-READY DATA
# ============================================================

def load_data():

    section("LOADING MODEL-READY DATA")

    required_files = [
        TRAIN_X_PATH,
        VALIDATION_X_PATH,
        TRAIN_Y_PATH,
        VALIDATION_Y_PATH
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Required Module 16 output missing:\n{path}\n"
                "Complete Module 16 first."
            )

    print("[INFO] Loading training feature matrix...")

    X_train = sparse.load_npz(
        TRAIN_X_PATH
    ).tocsr()

    print("[INFO] Loading validation feature matrix...")

    X_validation = sparse.load_npz(
        VALIDATION_X_PATH
    ).tocsr()

    print("[INFO] Loading training targets...")

    train_target_df = pd.read_parquet(
        TRAIN_Y_PATH
    )

    print("[INFO] Loading validation targets...")

    validation_target_df = pd.read_parquet(
        VALIDATION_Y_PATH
    )

    y_train = train_target_df[
        "encoded_target"
    ].to_numpy()

    y_validation = validation_target_df[
        "encoded_target"
    ].to_numpy()

    # --------------------------------------------------------
    # VALIDATE SHAPES
    # --------------------------------------------------------

    if X_train.shape[0] != len(y_train):

        raise ValueError(
            "Training feature/target row mismatch."
        )

    if X_validation.shape[0] != len(y_validation):

        raise ValueError(
            "Validation feature/target row mismatch."
        )

    if X_train.shape[1] != X_validation.shape[1]:

        raise ValueError(
            "Training and validation feature dimensions differ."
        )

    print("\n[INFO] DATA LOADED")

    print(
        f"Training X shape: "
        f"{X_train.shape}"
    )

    print(
        f"Training y shape: "
        f"{y_train.shape}"
    )

    print(
        f"Validation X shape: "
        f"{X_validation.shape}"
    )

    print(
        f"Validation y shape: "
        f"{y_validation.shape}"
    )

    print(
        f"Number of classes: "
        f"{len(np.unique(y_train))}"
    )

    return (
        X_train,
        y_train,
        X_validation,
        y_validation
    )


# ============================================================
# 5. PREPARE TRAINING SAMPLE
# ============================================================

def prepare_training_sample(
    X_train,
    y_train
):

    section("TRAINING SAMPLE PREPARATION")

    total_records = len(y_train)

    if total_records <= MAX_TRAINING_SAMPLES:

        selected_indices = np.arange(
            total_records
        )

        print(
            "[INFO] Entire training dataset will be used."
        )

    else:

        print(
            f"[INFO] Full training records: "
            f"{total_records:,}"
        )

        print(
            f"[INFO] Sampling limit: "
            f"{MAX_TRAINING_SAMPLES:,}"
        )

        selected_indices, _ = train_test_split(
            np.arange(total_records),
            train_size=MAX_TRAINING_SAMPLES,
            random_state=RANDOM_STATE,
            stratify=y_train
        )

        selected_indices = np.sort(
            selected_indices
        )

        print(
            "[INFO] Stratified training sample created."
        )

    X_sample = X_train[
        selected_indices
    ]

    y_sample = y_train[
        selected_indices
    ]

    print(
        f"[INFO] Sample X shape: "
        f"{X_sample.shape}"
    )

    print(
        f"[INFO] Sample y shape: "
        f"{y_sample.shape}"
    )

    return X_sample, y_sample


# ============================================================
# 6. DEFINE BASELINE MODELS
# ============================================================

def create_models():

    section("INITIALIZING BASELINE MODELS")

    models = {

        "dummy_classifier": DummyClassifier(
            strategy="most_frequent"
        ),

        "logistic_regression": LogisticRegression(
            max_iter=200,
            class_weight="balanced",
            solver="lbfgs",
            random_state=RANDOM_STATE
        ),

        "decision_tree": DecisionTreeClassifier(
            max_depth=20,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=50,
            max_depth=20,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),

        "extra_trees": ExtraTreesClassifier(
            n_estimators=50,
            max_depth=20,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE
        )
    }

    for model_name in models:

        print(
            f"[INFO] Initialized: {model_name}"
        )

    return models


# ============================================================
# 7. TRAIN AND EVALUATE ONE MODEL
# ============================================================

def train_evaluate_model(
    model_name,
    model,
    X_train,
    y_train,
    X_validation,
    y_validation
):

    section(
        f"TRAINING MODEL: {model_name.upper()}"
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    training_start = time.time()

    print(
        "[INFO] Model training started..."
    )

    model.fit(
        X_train,
        y_train
    )

    training_time = (
        time.time() - training_start
    )

    print(
        f"[INFO] Training completed in "
        f"{training_time:.2f} seconds."
    )

    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    prediction_start = time.time()

    print(
        "[INFO] Predicting validation dataset..."
    )

    y_pred = model.predict(
        X_validation
    )

    prediction_time = (
        time.time() - prediction_start
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_validation,
        y_pred
    )

    precision_macro = precision_score(
        y_validation,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall_macro = recall_score(
        y_validation,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1_macro = f1_score(
        y_validation,
        y_pred,
        average="macro",
        zero_division=0
    )

    precision_weighted = precision_score(
        y_validation,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall_weighted = recall_score(
        y_validation,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_validation,
        y_pred,
        average="weighted",
        zero_division=0
    )

    print("\n[RESULTS]")

    print(
        f"Accuracy:          {accuracy:.4f}"
    )

    print(
        f"Precision Macro:   {precision_macro:.4f}"
    )

    print(
        f"Recall Macro:      {recall_macro:.4f}"
    )

    print(
        f"F1 Macro:          {f1_macro:.4f}"
    )

    print(
        f"Precision Weighted:{precision_weighted:.4f}"
    )

    print(
        f"Recall Weighted:   {recall_weighted:.4f}"
    )

    print(
        f"F1 Weighted:       {f1_weighted:.4f}"
    )

    print(
        f"Training time:     {training_time:.2f}s"
    )

    print(
        f"Prediction time:   {prediction_time:.2f}s"
    )

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    report_dict = classification_report(
        y_validation,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(
        report_dict
    ).transpose()

    report_path = (
        REPORT_DIR
        / f"classification_report_{model_name}.csv"
    )

    report_df.to_csv(
        report_path
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    all_classes = np.unique(
        np.concatenate(
            [
                y_validation,
                y_pred
            ]
        )
    )

    cm = confusion_matrix(
        y_validation,
        y_pred,
        labels=all_classes
    )

    cm_df = pd.DataFrame(
        cm,
        index=[
            f"actual_{c}"
            for c in all_classes
        ],
        columns=[
            f"predicted_{c}"
            for c in all_classes
        ]
    )

    confusion_path = (
        REPORT_DIR
        / f"confusion_matrix_{model_name}.csv"
    )

    cm_df.to_csv(
        confusion_path
    )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR
        / f"{model_name}.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    print(
        f"[INFO] Model saved: {model_path}"
    )

    print(
        f"[INFO] Classification report saved."
    )

    print(
        f"[INFO] Confusion matrix saved."
    )

    # --------------------------------------------------------
    # RETURN RESULTS
    # --------------------------------------------------------

    results = {

        "model_name": model_name,

        "accuracy": accuracy,

        "precision_macro": precision_macro,

        "recall_macro": recall_macro,

        "f1_macro": f1_macro,

        "precision_weighted": precision_weighted,

        "recall_weighted": recall_weighted,

        "f1_weighted": f1_weighted,

        "training_time_seconds": training_time,

        "prediction_time_seconds": prediction_time,

        "training_records": len(y_train),

        "validation_records": len(y_validation)
    }

    return results


# ============================================================
# 8. TRAIN ALL BASELINE MODELS
# ============================================================

def train_all_models(
    models,
    X_train,
    y_train,
    X_validation,
    y_validation
):

    section(
        "BASELINE MODEL TRAINING AND COMPARISON"
    )

    results = []

    for model_name, model in models.items():

        result = train_evaluate_model(
            model_name=model_name,
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_validation=X_validation,
            y_validation=y_validation
        )

        results.append(
            result
        )

    results_df = pd.DataFrame(
        results
    )

    return results_df


# ============================================================
# 9. SAVE MODEL COMPARISON REPORT
# ============================================================

def save_comparison_report(
    results_df
):

    section(
        "SAVING BASELINE MODEL COMPARISON"
    )

    # Sort using Macro F1
    results_df = results_df.sort_values(
        by="f1_macro",
        ascending=False
    )

    comparison_path = (
        REPORT_DIR
        / "baseline_model_comparison.csv"
    )

    results_df.to_csv(
        comparison_path,
        index=False
    )

    print(
        "[INFO] Model comparison report saved:"
    )

    print(
        comparison_path
    )

    print("\nMODEL RANKING - MACRO F1")

    print(
        results_df[
            [
                "model_name",
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "f1_weighted",
                "training_time_seconds"
            ]
        ].to_string(
            index=False
        )
    )

    return results_df


# ============================================================
# 10. GENERATE SUMMARY
# ============================================================

def generate_summary(
    results_df,
    elapsed_time
):

    section(
        "BASELINE MODEL SUMMARY"
    )

    summary_path = (
        REPORT_DIR
        / "baseline_summary.txt"
    )

    best_model = (
        results_df
        .iloc[0]
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "MODULE 17 - BASELINE MODEL SUMMARY\n"
        )

        file.write(
            "=" * 60 + "\n"
        )

        file.write(
            f"Target: {TARGET_COLUMN}\n"
        )

        file.write(
            f"Models trained: "
            f"{len(results_df)}\n"
        )

        file.write(
            f"Best model by Macro F1: "
            f"{best_model['model_name']}\n"
        )

        file.write(
            f"Best Macro F1: "
            f"{best_model['f1_macro']:.4f}\n"
        )

        file.write(
            f"Best accuracy: "
            f"{best_model['accuracy']:.4f}\n"
        )

        file.write(
            f"Best weighted F1: "
            f"{best_model['f1_weighted']:.4f}\n"
        )

        file.write(
            f"Total execution time: "
            f"{elapsed_time:.2f} seconds\n"
        )

        file.write(
            "\nMODEL COMPARISON:\n"
        )

        file.write(
            results_df.to_string(
                index=False
            )
        )

    print(
        f"[INFO] Summary report saved:"
    )

    print(
        summary_path
    )

    print(
        "\nBEST BASELINE MODEL:"
    )

    print(
        best_model[
            "model_name"
        ]
    )

    print(
        f"Macro F1: "
        f"{best_model['f1_macro']:.4f}"
    )


# ============================================================
# 11. MAIN WORKFLOW
# ============================================================

def main():

    start_time = time.time()

    section(
        "MODULE 17 - BASELINE MACHINE LEARNING"
    )

    # Step 1: Create directories
    create_directories()

    # Step 2: Load Module 16 data
    (
        X_train,
        y_train,
        X_validation,
        y_validation
    ) = load_data()

    # Step 3: Prepare stratified training sample
    (
        X_train_sample,
        y_train_sample
    ) = prepare_training_sample(
        X_train,
        y_train
    )

    # Step 4: Initialize baseline models
    models = create_models()

    # Step 5: Train and evaluate all models
    results_df = train_all_models(
        models=models,
        X_train=X_train_sample,
        y_train=y_train_sample,
        X_validation=X_validation,
        y_validation=y_validation
    )

    # Step 6: Save comparison
    results_df = save_comparison_report(
        results_df
    )

    # Step 7: Generate summary
    elapsed_time = (
        time.time() - start_time
    )

    generate_summary(
        results_df,
        elapsed_time
    )

    # --------------------------------------------------------
    # FINAL STATUS
    # --------------------------------------------------------

    section(
        "MODULE 17 FINISHED SUCCESSFULLY"
    )

    print(
        "[SUCCESS] Baseline model comparison completed."
    )

    print(
        f"[SUCCESS] Models trained: "
        f"{len(results_df)}"
    )

    print(
        f"[SUCCESS] Total execution time: "
        f"{elapsed_time:.2f} seconds"
    )


# ============================================================
# 12. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print(
            "\n[ERROR] Module 17 failed:"
        )

        print(error)

        raise