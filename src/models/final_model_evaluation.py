# ============================================================
# MODULE 20 - FINAL MODEL SELECTION & TEST-SET EVALUATION
# Project: Smart Customer Support Ticket Prioritization
# ============================================================

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import joblib

from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "model_ready"

PREPROCESSING_DIR = PROJECT_ROOT / "models" / "preprocessing"

BASELINE_MODEL_DIR = PROJECT_ROOT / "models" / "baseline"
TUNED_MODEL_DIR = PROJECT_ROOT / "models" / "tuned"

FINAL_MODEL_DIR = PROJECT_ROOT / "models" / "final"

TUNING_REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "hyperparameter_tuning"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "final_evaluation"
)

TARGET_COLUMN = "priority"

RANDOM_STATE = 42


# ============================================================
# MODEL CANDIDATES (BASELINE + TUNED)

MODEL_CANDIDATES = {

    "Baseline Random Forest": {
        "stage": "baseline",
        "directory": BASELINE_MODEL_DIR,
        "filename": "random_forest.joblib",
        "report_model_name": "random_forest"
    },

    "Logistic Regression": {
        "stage": "tuned",
        "directory": TUNED_MODEL_DIR,
        "filename": "tuned_logistic_regression.joblib",
        "report_model_name": "Logistic Regression"
    },

    "Decision Tree": {
        "stage": "tuned",
        "directory": TUNED_MODEL_DIR,
        "filename": "tuned_decision_tree.joblib",
        "report_model_name": "Decision Tree"
    },

    "Random Forest": {
        "stage": "tuned",
        "directory": TUNED_MODEL_DIR,
        "filename": "tuned_random_forest.joblib",
        "report_model_name": "Random Forest"
    },

    "Extra Trees": {
        "stage": "tuned",
        "directory": TUNED_MODEL_DIR,
        "filename": "tuned_extra_trees.joblib",
        "report_model_name": "Extra Trees"
    }
}


# SECTION 1 - DIRECTORY SETUP
# ============================================================

def section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def create_directories():

    FINAL_MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    (REPORT_DIR / "confusion_matrices").mkdir(
        parents=True,
        exist_ok=True
    )

    (REPORT_DIR / "classification_reports").mkdir(
        parents=True,
        exist_ok=True
    )

    (REPORT_DIR / "error_analysis").mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# SECTION 2 - LOAD TEST DATA
# ============================================================

def load_test_data():

    section("LOADING FINAL TEST DATA")

    X_test_path = DATA_DIR / "test_X.npz"

    y_test_path = DATA_DIR / "test_y.parquet"

    if not X_test_path.exists():

        raise FileNotFoundError(
            f"Test features not found: {X_test_path}"
        )

    if not y_test_path.exists():

        raise FileNotFoundError(
            f"Test targets not found: {y_test_path}"
        )

    X_test = load_npz(
        X_test_path
    )

    y_test_df = pd.read_parquet(
        y_test_path
    )

    if "encoded_target" not in y_test_df.columns:

        raise ValueError(
            "encoded_target column is missing from test_y.parquet"
        )

    y_test = y_test_df[
        "encoded_target"
    ].to_numpy()

    print(
        f"[INFO] Test feature shape: {X_test.shape}"
    )

    print(
        f"[INFO] Test records: {len(y_test):,}"
    )

    print(
        f"[INFO] Test feature count: {X_test.shape[1]:,}"
    )

    if X_test.shape[0] != len(y_test):

        raise ValueError(
            "Test feature and target record counts do not match."
        )

    return X_test, y_test, y_test_df


# ============================================================
# SECTION 3 - LOAD LABEL ENCODER
# ============================================================

def load_label_encoder():

    section("LOADING PRIORITY LABEL ENCODER")

    encoder_path = (
        PREPROCESSING_DIR
        / "priority_label_encoder.joblib"
    )

    if not encoder_path.exists():

        raise FileNotFoundError(
            f"Label encoder not found: {encoder_path}"
        )

    encoder = joblib.load(
        encoder_path
    )

    class_names = encoder.classes_

    class_ids = np.arange(
        len(class_names)
    )

    print("[INFO] Priority classes:")

    for class_id, class_name in zip(
        class_ids,
        class_names
    ):

        print(
            f"    {class_id} -> {class_name}"
        )

    return encoder, class_names, class_ids


# ============================================================
# SECTION 4 - SELECT MODEL USING VALIDATION PERFORMANCE
# ============================================================

def select_model_using_validation():

    section("SELECTING FINAL MODEL USING VALIDATION PERFORMANCE")

    baseline_report_path = (
        PROJECT_ROOT
        / "reports"
        / "baseline_models"
        / "baseline_model_comparison.csv"
    )

    tuned_report_path = (
        TUNING_REPORT_DIR
        / "tuned_model_comparison.csv"
    )

    if not baseline_report_path.exists():
        raise FileNotFoundError(
            f"Baseline comparison report not found: {baseline_report_path}"
        )

    if not tuned_report_path.exists():
        raise FileNotFoundError(
            f"Tuned comparison report not found: {tuned_report_path}"
        )

    baseline_df = pd.read_csv(baseline_report_path)
    tuned_df = pd.read_csv(tuned_report_path)

    if "model_name" not in baseline_df.columns:
        raise ValueError(
            "Baseline report must contain 'model_name'."
        )

    if "f1_macro" not in baseline_df.columns:
        raise ValueError(
            "Baseline report must contain 'f1_macro'."
        )

    if "accuracy" not in baseline_df.columns:
        raise ValueError(
            "Baseline report must contain 'accuracy'."
        )

    for column in [
        "model",
        "validation_macro_f1",
        "validation_accuracy"
    ]:
        if column not in tuned_df.columns:
            raise ValueError(
                f"Tuned report is missing required column: {column}"
            )

    # Include the baseline Random Forest candidate.
    baseline_rf = baseline_df[
        baseline_df["model_name"].astype(str).str.strip().str.lower()
        == "random_forest"
    ]

    if baseline_rf.empty:
        raise ValueError(
            "Baseline Random Forest not found in baseline comparison report."
        )

    baseline_rf = baseline_rf.iloc[0]

    candidates = [{
        "model": "Baseline Random Forest",
        "stage": "baseline",
        "validation_macro_f1": float(baseline_rf["f1_macro"]),
        "validation_accuracy": float(baseline_rf["accuracy"]),
        "model_filename": "random_forest.joblib",
        "model_path": str(
            BASELINE_MODEL_DIR / "random_forest.joblib"
        )
    }]

    # Add all tuned candidates.
    for _, row in tuned_df.iterrows():

        model_name = str(row["model"]).strip()

        if model_name not in MODEL_CANDIDATES:
            continue

        candidate_config = MODEL_CANDIDATES[model_name]

        if candidate_config["stage"] != "tuned":
            continue

        candidates.append({
            "model": model_name,
            "stage": "tuned",
            "validation_macro_f1": float(
                row["validation_macro_f1"]
            ),
            "validation_accuracy": float(
                row["validation_accuracy"]
            ),
            "model_filename": candidate_config["filename"],
            "model_path": str(
                candidate_config["directory"]
                / candidate_config["filename"]
            )
        })

    comparison_df = pd.DataFrame(candidates)

    # Verify candidate artifact availability before selecting.
    missing_files = comparison_df[
        ~comparison_df["model_path"].apply(
            lambda p: Path(p).exists()
        )
    ]

    if not missing_files.empty:
        raise FileNotFoundError(
            "Candidate model artifact(s) missing:\n"
            + missing_files["model_path"].to_string(index=False)
        )

    comparison_df = comparison_df.sort_values(
        by="validation_macro_f1",
        ascending=False
    ).reset_index(drop=True)

    comparison_df["rank"] = (
        np.arange(len(comparison_df)) + 1
    )

    print("\n[INFO] Validation-based candidate ranking:")
    print(
        comparison_df[
            [
                "rank",
                "model",
                "stage",
                "validation_macro_f1",
                "validation_accuracy"
            ]
        ].to_string(index=False)
    )

    selected_row = comparison_df.iloc[0]

    selected_model_name = str(selected_row["model"])
    selected_validation_macro_f1 = float(
        selected_row["validation_macro_f1"]
    )

    print("\n[SELECTED MODEL]")
    print(f"Model: {selected_model_name}")
    print(f"Stage: {selected_row['stage']}")
    print(
        f"Validation Macro F1: "
        f"{selected_validation_macro_f1:.6f}"
    )

    return (
        selected_model_name,
        selected_validation_macro_f1,
        comparison_df
    )


# ============================================================
# SECTION 5 - LOAD SELECTED MODEL
# ============================================================

def load_selected_model(selected_model_name):

    section("LOADING SELECTED MODEL")

    if selected_model_name not in MODEL_CANDIDATES:
        raise ValueError(
            f"Unsupported model candidate: {selected_model_name}"
        )

    config = MODEL_CANDIDATES[selected_model_name]

    model_path = (
        config["directory"]
        / config["filename"]
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Selected model artifact not found: {model_path}"
        )

    model = joblib.load(model_path)

    print(
        f"[SUCCESS] Selected model loaded: "
        f"{selected_model_name}"
    )
    print(f"[INFO] Model stage: {config['stage']}")
    print(f"[INFO] Model path: {model_path}")

    return model, config["filename"]


# SECTION 6 - FINAL TEST EVALUATION
# ============================================================

def evaluate_final_model(
    model,
    X_test,
    y_test,
    class_names,
    class_ids
):

    section(
        "FINAL TEST-SET EVALUATION"
    )

    print(
        "[INFO] Evaluating the validation-selected model "
        "on the untouched test set."
    )

    start_time = time.time()

    predictions = model.predict(
        X_test
    )

    prediction_time = (
        time.time() - start_time
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    weighted_recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    test_metrics = {

        "test_accuracy": accuracy,

        "test_macro_precision": macro_precision,

        "test_macro_recall": macro_recall,

        "test_macro_f1": macro_f1,

        "test_weighted_precision": weighted_precision,

        "test_weighted_recall": weighted_recall,

        "test_weighted_f1": weighted_f1,

        "test_prediction_time_seconds": prediction_time,

        "test_records": len(y_test)
    }

    print("\n[FINAL TEST METRICS]")

    for metric_name, metric_value in test_metrics.items():

        if isinstance(metric_value, (float, np.floating)):

            print(
                f"{metric_name}: {metric_value:.4f}"
            )

        else:

            print(
                f"{metric_name}: {metric_value:,}"
            )

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    print(
        "\n[CLASSIFICATION REPORT]"
    )

    report_text = classification_report(
        y_test,
        predictions,
        labels=class_ids,
        target_names=class_names,
        zero_division=0
    )

    print(
        report_text
    )

    report_dict = classification_report(
        y_test,
        predictions,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(
        report_dict
    ).transpose()

    report_path = (
        REPORT_DIR
        / "classification_reports"
        / "final_model_classification_report.csv"
    )

    report_df.to_csv(
        report_path
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=class_ids
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names
    )

    matrix_df.index.name = "Actual"

    matrix_df.columns.name = "Predicted"

    matrix_path = (
        REPORT_DIR
        / "confusion_matrices"
        / "final_model_confusion_matrix.csv"
    )

    matrix_df.to_csv(
        matrix_path
    )

    print(
        "\n[CONFUSION MATRIX]"
    )

    print(
        matrix_df.to_string()
    )

    return (
        test_metrics,
        predictions,
        report_df,
        matrix_df
    )


# ============================================================
# SECTION 7 - CLASS-WISE TEST PERFORMANCE
# ============================================================

def generate_class_wise_test_report(
    report_df,
    class_names
):

    section(
        "CLASS-WISE FINAL TEST PERFORMANCE"
    )

    rows = []

    for class_name in class_names:

        if class_name not in report_df.index:

            continue

        class_row = report_df.loc[
            class_name
        ]

        rows.append({

            "priority_class": class_name,

            "precision": class_row["precision"],

            "recall": class_row["recall"],

            "f1_score": class_row["f1-score"],

            "support": class_row["support"]
        })

    class_wise_df = pd.DataFrame(
        rows
    )

    output_path = (
        REPORT_DIR
        / "final_class_wise_performance.csv"
    )

    class_wise_df.to_csv(
        output_path,
        index=False
    )

    print(
        class_wise_df.to_string(index=False)
    )

    return class_wise_df


# ============================================================
# SECTION 8 - TEST ERROR ANALYSIS
# ============================================================

def generate_test_error_analysis(
    y_test,
    predictions,
    class_names
):

    section(
        "FINAL TEST ERROR ANALYSIS"
    )

    errors = (
        predictions != y_test
    )

    error_count = int(
        errors.sum()
    )

    correct_count = int(
        (~errors).sum()
    )

    error_rate = (
        error_count / len(y_test)
        if len(y_test) > 0
        else 0
    )

    print(
        f"[INFO] Total test records: {len(y_test):,}"
    )

    print(
        f"[INFO] Correct predictions: {correct_count:,}"
    )

    print(
        f"[INFO] Incorrect predictions: {error_count:,}"
    )

    print(
        f"[INFO] Test error rate: {error_rate:.4%}"
    )

    if error_count == 0:

        print(
            "[INFO] No misclassifications found."
        )

        return pd.DataFrame()

    # --------------------------------------------------------
    # ERROR RECORDS
    # --------------------------------------------------------

    actual_labels = class_names[
        y_test[errors]
    ]

    predicted_labels = class_names[
        predictions[errors]
    ]

    error_records = pd.DataFrame({

        "test_row_index": np.where(errors)[0],

        "actual_priority": actual_labels,

        "predicted_priority": predicted_labels
    })

    error_records_path = (
        REPORT_DIR
        / "error_analysis"
        / "final_model_test_error_records.csv"
    )

    error_records.to_csv(
        error_records_path,
        index=False
    )

    # --------------------------------------------------------
    # ERROR PAIR COUNTS
    # --------------------------------------------------------

    error_pairs = (
        error_records
        .groupby(
            [
                "actual_priority",
                "predicted_priority"
            ]
        )
        .size()
        .reset_index(
            name="error_count"
        )
        .sort_values(
            "error_count",
            ascending=False
        )
    )

    error_pairs_path = (
        REPORT_DIR
        / "error_analysis"
        / "final_model_test_error_pairs.csv"
    )

    error_pairs.to_csv(
        error_pairs_path,
        index=False
    )

    print(
        "\n[TOP TEST MISCLASSIFICATION PAIRS]"
    )

    print(
        error_pairs.head(15).to_string(
            index=False
        )
    )

    return error_pairs


# ============================================================
# SECTION 9 - SAVE FINAL MODEL
# ============================================================

def save_final_model(
    model,
    model_name,
    original_model_filename,
    validation_macro_f1,
    test_metrics
):

    section(
        "SAVING FINAL PRODUCTION MODEL"
    )

    final_model_path = (
        FINAL_MODEL_DIR
        / "final_priority_model.joblib"
    )

    final_metadata_path = (
        FINAL_MODEL_DIR
        / "final_priority_model_metadata.joblib"
    )

    # Save the validation-selected model (baseline or tuned).

    joblib.dump(
        model,
        final_model_path
    )

    # Metadata is saved separately.

    metadata = {

        "project_name":
            "Smart Customer Support Ticket Prioritization",

        "target":
            TARGET_COLUMN,

        "selected_model":
            model_name,

        "source_model_filename":
            original_model_filename,

        "selection_metric":
            "validation_macro_f1",

        "validation_macro_f1":
            validation_macro_f1,

        "final_test_metrics":
            test_metrics,

        "random_state":
            RANDOM_STATE,

        "model_stage":
            MODEL_CANDIDATES[model_name]["stage"],

        "evaluation_stage":
            "final_test_evaluated",

        "source_model_path":
            str(MODEL_CANDIDATES[model_name]["directory"] / original_model_filename)
    }

    joblib.dump(
        metadata,
        final_metadata_path
    )

    print(
        f"[SUCCESS] Final model saved: {final_model_path}"
    )

    print(
        f"[SUCCESS] Metadata saved: {final_metadata_path}"
    )

    return final_model_path, final_metadata_path


# ============================================================
# SECTION 10 - SAVE FINAL RESULTS
# ============================================================

def save_final_results(
    model_name,
    validation_macro_f1,
    test_metrics
):

    section(
        "SAVING FINAL EVALUATION RESULTS"
    )

    results = {

        "selected_model":
            model_name,

        "model_stage":
            MODEL_CANDIDATES[model_name]["stage"],

        "validation_macro_f1":
            validation_macro_f1,

        **test_metrics
    }

    results_df = pd.DataFrame(
        [results]
    )

    results_path = (
        REPORT_DIR
        / "final_test_evaluation_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    summary_path = (
        REPORT_DIR
        / "final_test_evaluation_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "FINAL MODEL TEST EVALUATION SUMMARY\n"
        )

        file.write(
            "=" * 70 + "\n\n"
        )

        file.write(
            f"Selected model: {model_name}\n"
        )

        file.write(
            f"Model stage: {MODEL_CANDIDATES[model_name]['stage']}\n"
        )

        file.write(
            f"Selection metric: Validation Macro F1\n"
        )

        file.write(
            f"Validation Macro F1: "
            f"{validation_macro_f1:.4f}\n\n"
        )

        file.write(
            "FINAL TEST RESULTS\n"
        )

        file.write(
            "-" * 70 + "\n"
        )

        for metric_name, metric_value in test_metrics.items():

            if isinstance(
                metric_value,
                (float, np.floating)
            ):

                file.write(
                    f"{metric_name}: {metric_value:.6f}\n"
                )

            else:

                file.write(
                    f"{metric_name}: {metric_value}\n"
                )

        file.write(
            "\nIMPORTANT:\n"
        )

        file.write(
            "The final model was selected using validation Macro F1.\n"
        )

        file.write(
            "The test dataset was used only for final evaluation.\n"
        )

        file.write(
            "No further model tuning should be performed based on "
            "these test results.\n"
        )

    print(
        f"[SUCCESS] Results CSV saved: {results_path}"
    )

    print(
        f"[SUCCESS] Summary saved: {summary_path}"
    )

    return results_df


# ============================================================
# SECTION 11 - MAIN EXECUTION
# ============================================================

def main():

    start_time = time.time()

    section(
        "MODULE 20 - FINAL MODEL SELECTION & TEST EVALUATION"
    )

    try:

        # ----------------------------------------------------
        # 1. Create directories
        # ----------------------------------------------------

        create_directories()

        # ----------------------------------------------------
        # 2. Load encoder
        # ----------------------------------------------------

        (
            encoder,
            class_names,
            class_ids
        ) = load_label_encoder()

        # ----------------------------------------------------
        # 4. Select model based on validation performance
        # ----------------------------------------------------

        (
            selected_model_name,
            validation_macro_f1,
            validation_ranking
        ) = select_model_using_validation()

        # ----------------------------------------------------
        # 5. Load selected model artifact
        # ----------------------------------------------------

        (
            selected_model,
            model_filename
        ) = load_selected_model(
            selected_model_name
        )

        # Save validation candidate ranking before test evaluation.
        validation_ranking_path = (
            REPORT_DIR / "validation_candidate_ranking.csv"
        )
        validation_ranking.to_csv(
            validation_ranking_path,
            index=False
        )
        print(
            f"[SUCCESS] Validation ranking saved: "
            f"{validation_ranking_path}"
        )

        # ----------------------------------------------------
        # 6. Load test dataset AFTER model selection
        # ----------------------------------------------------
        (
            X_test,
            y_test,
            y_test_df
        ) = load_test_data()

        # ----------------------------------------------------
        # 7. Final test evaluation
        # ----------------------------------------------------

        (
            test_metrics,
            predictions,
            report_df,
            matrix_df
        ) = evaluate_final_model(

            selected_model,

            X_test,

            y_test,

            class_names,

            class_ids
        )

        # ----------------------------------------------------
        # 7. Class-wise test analysis
        # ----------------------------------------------------

        class_wise_df = (
            generate_class_wise_test_report(
                report_df,
                class_names
            )
        )

        # ----------------------------------------------------
        # 8. Test error analysis
        # ----------------------------------------------------

        error_pairs_df = (
            generate_test_error_analysis(
                y_test,
                predictions,
                class_names
            )
        )

        # ----------------------------------------------------
        # 9. Save final model
        # ----------------------------------------------------

        (
            final_model_path,
            final_metadata_path
        ) = save_final_model(

            selected_model,

            selected_model_name,

            model_filename,

            validation_macro_f1,

            test_metrics
        )

        # ----------------------------------------------------
        # 10. Save final results
        # ----------------------------------------------------

        final_results_df = (
            save_final_results(
                selected_model_name,
                validation_macro_f1,
                test_metrics
            )
        )

        # ----------------------------------------------------
        # 11. Execution time
        # ----------------------------------------------------

        total_time = (
            time.time() - start_time
        )

        # ----------------------------------------------------
        # FINAL STATUS
        # ----------------------------------------------------

        section(
            "MODULE 20 COMPLETED SUCCESSFULLY"
        )

        print(
            "[SUCCESS] Final model evaluation completed."
        )

        print(
            f"[SUCCESS] Selected model: {selected_model_name}"
        )

        print(
            f"[SUCCESS] Validation Macro F1: "
            f"{validation_macro_f1:.4f}"
        )

        print(
            f"[SUCCESS] Final Test Accuracy: "
            f"{test_metrics['test_accuracy']:.4f}"
        )

        print(
            f"[SUCCESS] Final Test Macro F1: "
            f"{test_metrics['test_macro_f1']:.4f}"
        )

        print(
            f"[SUCCESS] Final Test Weighted F1: "
            f"{test_metrics['test_weighted_f1']:.4f}"
        )

        print(
            f"[SUCCESS] Total execution time: "
            f"{total_time:.2f} seconds"
        )

        print(
            f"[SUCCESS] Final model directory: "
            f"{FINAL_MODEL_DIR}"
        )

        print(
            f"[SUCCESS] Reports directory: "
            f"{REPORT_DIR}"
        )

    except Exception as error:

        section(
            "MODULE 20 FAILED"
        )

        print(
            f"[ERROR] {error}"
        )

        raise


# ============================================================
# RUN MODULE
# ============================================================

if __name__ == "__main__":

    main()