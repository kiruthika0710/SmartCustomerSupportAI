# ============================================================
# MODULE 18 - DETAILED MODEL EVALUATION & ERROR ANALYSIS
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

MODEL_DIR = PROJECT_ROOT / "models" / "baseline"
PREPROCESSING_DIR = PROJECT_ROOT / "models" / "preprocessing"

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "model_ready"

REPORT_DIR = PROJECT_ROOT / "reports" / "model_evaluation"

TARGET_COLUMN = "priority"

RANDOM_STATE = 42

MODEL_FILES = {
    "Dummy Classifier": "dummy_classifier.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "Extra Trees": "extra_trees.joblib",
}


# ============================================================
# SECTION 1 - DIRECTORY SETUP
# ============================================================

def section(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def create_directories():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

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
# SECTION 2 - LOAD VALIDATION DATA
# ============================================================

def load_validation_data():

    section("LOADING VALIDATION DATA")

    X_validation_path = DATA_DIR / "validation_X.npz"
    y_validation_path = DATA_DIR / "validation_y.parquet"

    if not X_validation_path.exists():

        raise FileNotFoundError(
            f"Validation features not found: {X_validation_path}"
        )

    if not y_validation_path.exists():

        raise FileNotFoundError(
            f"Validation targets not found: {y_validation_path}"
        )

    X_validation = load_npz(X_validation_path)

    y_validation_df = pd.read_parquet(
        y_validation_path
    )

    if "encoded_target" not in y_validation_df.columns:

        raise ValueError(
            "encoded_target column is missing from validation_y.parquet"
        )

    y_validation = y_validation_df[
        "encoded_target"
    ].to_numpy()

    print(f"[INFO] Validation feature shape: {X_validation.shape}")
    print(f"[INFO] Validation records: {len(y_validation)}")

    if X_validation.shape[0] != len(y_validation):

        raise ValueError(
            "Feature and target record counts do not match."
        )

    return X_validation, y_validation


# ============================================================
# SECTION 3 - LOAD TARGET LABEL ENCODER
# ============================================================

def load_label_encoder():

    section("LOADING TARGET LABEL ENCODER")

    encoder_path = (
        PREPROCESSING_DIR
        / "priority_label_encoder.joblib"
    )

    if not encoder_path.exists():

        raise FileNotFoundError(
            f"Label encoder not found: {encoder_path}"
        )

    encoder = joblib.load(encoder_path)

    class_names = encoder.classes_

    class_ids = np.arange(
        len(class_names)
    )

    print("\n[INFO] Class mapping:")

    for class_id, class_name in zip(
        class_ids,
        class_names
    ):

        print(
            f"    {class_id} -> {class_name}"
        )

    return encoder, class_names, class_ids


# ============================================================
# SECTION 4 - LOAD BASELINE MODELS
# ============================================================

def load_baseline_models():

    section("LOADING BASELINE MODELS")

    loaded_models = {}

    for model_name, model_file in MODEL_FILES.items():

        model_path = MODEL_DIR / model_file

        if not model_path.exists():

            print(
                f"[WARNING] Model not found: {model_path}"
            )

            continue

        try:

            model = joblib.load(model_path)

            loaded_models[model_name] = model

            print(
                f"[SUCCESS] Loaded: {model_name}"
            )

        except Exception as error:

            print(
                f"[ERROR] Could not load {model_name}: {error}"
            )

    if not loaded_models:

        raise RuntimeError(
            "No baseline models were loaded."
        )

    print(
        f"\n[INFO] Total loaded models: {len(loaded_models)}"
    )

    return loaded_models


# ============================================================
# SECTION 5 - EVALUATE MODEL PERFORMANCE
# ============================================================

def evaluate_models(
    models,
    X_validation,
    y_validation,
    class_names,
    class_ids
):

    section("DETAILED MODEL EVALUATION")

    results = []

    prediction_store = {}

    for model_name, model in models.items():

        print("\n" + "-" * 65)
        print(f"MODEL: {model_name}")
        print("-" * 65)

        start_time = time.time()

        predictions = model.predict(
            X_validation
        )

        prediction_time = time.time() - start_time

        prediction_store[model_name] = predictions

        accuracy = accuracy_score(
            y_validation,
            predictions
        )

        macro_precision = precision_score(
            y_validation,
            predictions,
            average="macro",
            zero_division=0
        )

        macro_recall = recall_score(
            y_validation,
            predictions,
            average="macro",
            zero_division=0
        )

        macro_f1 = f1_score(
            y_validation,
            predictions,
            average="macro",
            zero_division=0
        )

        weighted_precision = precision_score(
            y_validation,
            predictions,
            average="weighted",
            zero_division=0
        )

        weighted_recall = recall_score(
            y_validation,
            predictions,
            average="weighted",
            zero_division=0
        )

        weighted_f1 = f1_score(
            y_validation,
            predictions,
            average="weighted",
            zero_division=0
        )

        result = {
            "model": model_name,
            "accuracy": accuracy,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "weighted_precision": weighted_precision,
            "weighted_recall": weighted_recall,
            "weighted_f1": weighted_f1,
            "prediction_time_seconds": prediction_time
        }

        results.append(result)

        print(f"Accuracy          : {accuracy:.4f}")
        print(f"Macro Precision  : {macro_precision:.4f}")
        print(f"Macro Recall     : {macro_recall:.4f}")
        print(f"Macro F1         : {macro_f1:.4f}")
        print(f"Weighted F1      : {weighted_f1:.4f}")
        print(f"Prediction Time  : {prediction_time:.2f} seconds")

        # ----------------------------------------------------
        # CLASSIFICATION REPORT
        # ----------------------------------------------------

        report_dict = classification_report(
            y_validation,
            predictions,
            labels=class_ids,
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(
            report_dict
        ).transpose()

        safe_name = (
            model_name.lower()
            .replace(" ", "_")
        )

        report_path = (
            REPORT_DIR
            / "classification_reports"
            / f"{safe_name}_classification_report.csv"
        )

        report_df.to_csv(
            report_path,
            index=True
        )

        print("\nPer-class performance:")

        print(
            classification_report(
                y_validation,
                predictions,
                labels=class_ids,
                target_names=class_names,
                zero_division=0
            )
        )

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df.sort_values(
        by="macro_f1",
        ascending=False
    ).reset_index(drop=True)

    results_df["rank"] = (
        np.arange(len(results_df)) + 1
    )

    results_path = (
        REPORT_DIR
        / "detailed_model_evaluation.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\n[INFO] Model evaluation ranking:")

    print(
        results_df[
            [
                "rank",
                "model",
                "accuracy",
                "macro_f1",
                "weighted_f1"
            ]
        ].to_string(index=False)
    )

    return results_df, prediction_store


# ============================================================
# SECTION 6 - CONFUSION MATRIX ANALYSIS
# ============================================================

def generate_confusion_matrices(
    prediction_store,
    y_validation,
    class_names,
    class_ids
):

    section("CONFUSION MATRIX ANALYSIS")

    confusion_results = {}

    for model_name, predictions in prediction_store.items():

        print(
            f"\n[INFO] Confusion matrix: {model_name}"
        )

        matrix = confusion_matrix(
            y_validation,
            predictions,
            labels=class_ids
        )

        confusion_results[model_name] = matrix

        safe_name = (
            model_name.lower()
            .replace(" ", "_")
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
            / f"{safe_name}_confusion_matrix.csv"
        )

        matrix_df.to_csv(
            matrix_path
        )

        print(
            matrix_df.to_string()
        )

    return confusion_results


# ============================================================
# SECTION 7 - CLASS-WISE PERFORMANCE
# ============================================================

def generate_class_wise_analysis(
    prediction_store,
    y_validation,
    class_names,
    class_ids
):

    section("CLASS-WISE PERFORMANCE ANALYSIS")

    all_class_results = []

    for model_name, predictions in prediction_store.items():

        report = classification_report(
            y_validation,
            predictions,
            labels=class_ids,
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )

        for class_name in class_names:

            class_result = report[class_name]

            row = {
                "model": model_name,
                "priority_class": class_name,
                "precision": class_result["precision"],
                "recall": class_result["recall"],
                "f1_score": class_result["f1-score"],
                "support": class_result["support"]
            }

            all_class_results.append(
                row
            )

    class_results_df = pd.DataFrame(
        all_class_results
    )

    output_path = (
        REPORT_DIR
        / "class_wise_performance.csv"
    )

    class_results_df.to_csv(
        output_path,
        index=False
    )

    print(
        class_results_df.to_string(index=False)
    )

    return class_results_df


# ============================================================
# SECTION 8 - MISCLASSIFICATION ANALYSIS
# ============================================================

def generate_error_analysis(
    prediction_store,
    y_validation,
    class_names,
    class_ids
):

    section("MISCLASSIFICATION / ERROR ANALYSIS")

    all_errors = []

    for model_name, predictions in prediction_store.items():

        print(
            f"\n[INFO] Analyzing errors: {model_name}"
        )

        errors = (
            predictions != y_validation
        )

        error_count = int(
            errors.sum()
        )

        total_records = len(
            y_validation
        )

        error_rate = (
            error_count / total_records
            if total_records > 0
            else 0
        )

        print(
            f"Total errors: {error_count:,}"
        )

        print(
            f"Error rate: {error_rate:.4%}"
        )

        # ----------------------------------------------------
        # ERROR DETAILS
        # ----------------------------------------------------

        error_actual = y_validation[
            errors
        ]

        error_predicted = predictions[
            errors
        ]

        if error_count > 0:

            actual_labels = class_names[
                error_actual
            ]

            predicted_labels = class_names[
                error_predicted
            ]

            error_df = pd.DataFrame({

                "actual_priority": actual_labels,

                "predicted_priority": predicted_labels

            })

            error_df["model"] = model_name

            # Count individual confusion pairs

            error_pairs = (
                error_df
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

            error_pairs["model"] = model_name

            all_errors.append(
                error_pairs
            )

            safe_name = (
                model_name.lower()
                .replace(" ", "_")
            )

            error_path = (
                REPORT_DIR
                / "error_analysis"
                / f"{safe_name}_error_pairs.csv"
            )

            error_pairs.to_csv(
                error_path,
                index=False
            )

            print("\nTop misclassification pairs:")

            print(
                error_pairs.head(10).to_string(
                    index=False
                )
            )

        else:

            print(
                "[INFO] No prediction errors detected."
            )

    if all_errors:

        combined_errors = pd.concat(
            all_errors,
            ignore_index=True
        )

        combined_path = (
            REPORT_DIR
            / "error_analysis"
            / "all_models_error_pairs.csv"
        )

        combined_errors.to_csv(
            combined_path,
            index=False
        )

        return combined_errors

    return pd.DataFrame()


# ============================================================
# SECTION 9 - SELECT BEST BASELINE MODEL
# ============================================================

def select_best_model(results_df):

    section("BEST BASELINE MODEL SELECTION")

    if results_df.empty:

        raise RuntimeError(
            "Evaluation results are empty."
        )

    best_model = results_df.iloc[0]

    print(
        f"[BEST MODEL] {best_model['model']}"
    )

    print(
        f"[BEST MACRO F1] {best_model['macro_f1']:.4f}"
    )

    print(
        f"[BEST ACCURACY] {best_model['accuracy']:.4f}"
    )

    print(
        f"[BEST WEIGHTED F1] {best_model['weighted_f1']:.4f}"
    )

    best_model_name = best_model[
        "model"
    ]

    best_model_filename = MODEL_FILES[
        best_model_name
    ]

    best_model_path = (
        MODEL_DIR
        / best_model_filename
    )

    selection_path = (
        REPORT_DIR
        / "best_baseline_model.txt"
    )

    with open(
        selection_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "BEST BASELINE MODEL SELECTION\n"
        )

        file.write(
            "=" * 50 + "\n\n"
        )

        file.write(
            f"Model: {best_model_name}\n"
        )

        file.write(
            f"Model file: {best_model_filename}\n"
        )

        file.write(
            f"Accuracy: {best_model['accuracy']:.6f}\n"
        )

        file.write(
            f"Macro Precision: {best_model['macro_precision']:.6f}\n"
        )

        file.write(
            f"Macro Recall: {best_model['macro_recall']:.6f}\n"
        )

        file.write(
            f"Macro F1: {best_model['macro_f1']:.6f}\n"
        )

        file.write(
            f"Weighted F1: {best_model['weighted_f1']:.6f}\n"
        )

        file.write(
            f"Prediction time: "
            f"{best_model['prediction_time_seconds']:.6f} seconds\n"
        )

    print(
        f"\n[SUCCESS] Best model information saved: {selection_path}"
    )

    return best_model


# ============================================================
# SECTION 10 - GENERATE EVALUATION SUMMARY
# ============================================================

def generate_summary(
    results_df,
    best_model,
    class_names,
    total_validation_records
):

    section("GENERATING EVALUATION SUMMARY")

    summary_path = (
        REPORT_DIR
        / "model_evaluation_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "SMART CUSTOMER SUPPORT MODEL EVALUATION\n"
        )

        file.write(
            "=" * 70 + "\n\n"
        )

        file.write(
            f"Validation records: {total_validation_records:,}\n"
        )

        file.write(
            f"Number of models evaluated: {len(results_df)}\n"
        )

        file.write(
            f"Priority classes: {', '.join(map(str, class_names))}\n\n"
        )

        file.write(
            "MODEL RANKING BY MACRO F1\n"
        )

        file.write(
            "-" * 70 + "\n"
        )

        for _, row in results_df.iterrows():

            file.write(
                f"{int(row['rank'])}. {row['model']}\n"
            )

            file.write(
                f"   Accuracy: {row['accuracy']:.4f}\n"
            )

            file.write(
                f"   Macro F1: {row['macro_f1']:.4f}\n"
            )

            file.write(
                f"   Weighted F1: {row['weighted_f1']:.4f}\n\n"
            )

        file.write(
            "BEST BASELINE MODEL\n"
        )

        file.write(
            "-" * 70 + "\n"
        )

        file.write(
            f"Model: {best_model['model']}\n"
        )

        file.write(
            f"Accuracy: {best_model['accuracy']:.4f}\n"
        )

        file.write(
            f"Macro F1: {best_model['macro_f1']:.4f}\n"
        )

        file.write(
            f"Weighted F1: {best_model['weighted_f1']:.4f}\n\n"
        )

        file.write(
            "NOTE:\n"
        )

        file.write(
            "This evaluation uses the validation dataset.\n"
        )

        file.write(
            "The final test dataset should remain untouched "
            "until final model selection and tuning are complete.\n"
        )

    print(
        f"[SUCCESS] Summary saved: {summary_path}"
    )


# ============================================================
# SECTION 11 - MAIN EXECUTION
# ============================================================

def main():

    start_time = time.time()

    print("\n")
    print("=" * 70)

    print(
        "MODULE 18 - DETAILED MODEL EVALUATION"
    )

    print("=" * 70)

    try:

        # 1. Prepare directories

        create_directories()

        # 2. Load validation dataset

        X_validation, y_validation = (
            load_validation_data()
        )

        # 3. Load label encoder

        (
            encoder,
            class_names,
            class_ids
        ) = load_label_encoder()

        # 4. Load models

        models = load_baseline_models()

        # 5. Evaluate all models

        (
            results_df,
            prediction_store
        ) = evaluate_models(
            models,
            X_validation,
            y_validation,
            class_names,
            class_ids
        )

        # 6. Generate confusion matrices

        confusion_results = (
            generate_confusion_matrices(
                prediction_store,
                y_validation,
                class_names,
                class_ids
            )
        )

        # 7. Class-wise analysis

        class_results = (
            generate_class_wise_analysis(
                prediction_store,
                y_validation,
                class_names,
                class_ids
            )
        )

        # 8. Error analysis

        error_results = (
            generate_error_analysis(
                prediction_store,
                y_validation,
                class_names,
                class_ids
            )
        )

        # 9. Select best baseline model

        best_model = select_best_model(
            results_df
        )

        # 10. Generate summary

        generate_summary(
            results_df,
            best_model,
            class_names,
            len(y_validation)
        )

        # ----------------------------------------------------
        # FINAL STATUS
        # ----------------------------------------------------

        total_time = (
            time.time() - start_time
        )

        section("MODULE 18 COMPLETED SUCCESSFULLY")

        print(
            "[SUCCESS] Detailed model evaluation completed."
        )

        print(
            f"[SUCCESS] Models evaluated: {len(models)}"
        )

        print(
            f"[SUCCESS] Best baseline model: {best_model['model']}"
        )

        print(
            f"[SUCCESS] Best Macro F1: {best_model['macro_f1']:.4f}"
        )

        print(
            f"[SUCCESS] Total execution time: {total_time:.2f} seconds"
        )

        print(
            f"[SUCCESS] Reports directory: {REPORT_DIR}"
        )

    except Exception as error:

        section("MODULE 18 FAILED")

        print(
            f"[ERROR] {error}"
        )

        raise


# ============================================================
# RUN MODULE
# ============================================================

if __name__ == "__main__":

    main()