# ============================================================
# MODULE 19 - HYPERPARAMETER TUNING & MODEL OPTIMIZATION
# Project: Smart Customer Support Ticket Prioritization
# ============================================================

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import joblib

from scipy.sparse import load_npz

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "model_ready"

BASELINE_DIR = PROJECT_ROOT / "models" / "baseline"

TUNED_MODEL_DIR = PROJECT_ROOT / "models" / "tuned"

PREPROCESSING_DIR = PROJECT_ROOT / "models" / "preprocessing"

REPORT_DIR = PROJECT_ROOT / "reports" / "hyperparameter_tuning"

TARGET_COLUMN = "priority"

RANDOM_STATE = 42

# Limit tuning dataset to control runtime and memory.
MAX_TUNING_SAMPLES = 30_000

# Number of parameter configurations per model.
N_ITER_SEARCH = 4

CV_FOLDS = 3

N_JOBS = -1


# ============================================================
# SECTION 1 - DIRECTORY SETUP
# ============================================================

def section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def create_directories():

    TUNED_MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    (REPORT_DIR / "parameter_results").mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# SECTION 2 - LOAD DATA
# ============================================================

def load_data():

    section("LOADING MODEL-READY DATA")

    train_X_path = DATA_DIR / "train_X.npz"
    validation_X_path = DATA_DIR / "validation_X.npz"

    train_y_path = DATA_DIR / "train_y.parquet"
    validation_y_path = DATA_DIR / "validation_y.parquet"

    required_files = [
        train_X_path,
        validation_X_path,
        train_y_path,
        validation_y_path
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Required file missing: {path}"
            )

    X_train = load_npz(
        train_X_path
    )

    X_validation = load_npz(
        validation_X_path
    )

    train_y_df = pd.read_parquet(
        train_y_path
    )

    validation_y_df = pd.read_parquet(
        validation_y_path
    )

    y_train = train_y_df[
        "encoded_target"
    ].to_numpy()

    y_validation = validation_y_df[
        "encoded_target"
    ].to_numpy()

    print(f"[INFO] Train X shape: {X_train.shape}")
    print(f"[INFO] Train y shape: {y_train.shape}")

    print(
        f"[INFO] Validation X shape: {X_validation.shape}"
    )

    print(
        f"[INFO] Validation y shape: {y_validation.shape}"
    )

    if X_train.shape[0] != len(y_train):

        raise ValueError(
            "Training feature/target row mismatch."
        )

    if X_validation.shape[0] != len(y_validation):

        raise ValueError(
            "Validation feature/target row mismatch."
        )

    return (
        X_train,
        y_train,
        X_validation,
        y_validation
    )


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
            f"Label encoder missing: {encoder_path}"
        )

    encoder = joblib.load(
        encoder_path
    )

    class_names = encoder.classes_

    print("[INFO] Priority classes:")

    for index, class_name in enumerate(class_names):

        print(
            f"    {index} -> {class_name}"
        )

    return encoder, class_names


# ============================================================
# SECTION 4 - CREATE TUNING SAMPLE
# ============================================================

def create_tuning_sample(
    X_train,
    y_train
):

    section("PREPARING TUNING SAMPLE")

    total_records = X_train.shape[0]

    if total_records > MAX_TUNING_SAMPLES:

        print(
            f"[INFO] Sampling {MAX_TUNING_SAMPLES:,} "
            f"records from {total_records:,} training records."
        )

        sample_indices = np.arange(
            total_records
        )

        selected_indices, _ = train_test_split(
            sample_indices,
            train_size=MAX_TUNING_SAMPLES,
            random_state=RANDOM_STATE,
            stratify=y_train
        )

        X_tuning = X_train[
            selected_indices
        ]

        y_tuning = y_train[
            selected_indices
        ]

    else:

        X_tuning = X_train
        y_tuning = y_train

    print(
        f"[INFO] Tuning sample size: {X_tuning.shape[0]:,}"
    )

    print(
        f"[INFO] Tuning feature count: {X_tuning.shape[1]:,}"
    )

    print(
        "[INFO] Class distribution:"
    )

    class_distribution = pd.Series(
        y_tuning
    ).value_counts().sort_index()

    print(
        class_distribution.to_string()
    )

    return X_tuning, y_tuning


# ============================================================
# SECTION 5 - DEFINE MODELS AND PARAMETER SEARCH SPACES
# ============================================================

def create_search_configurations():

    section("CONFIGURING HYPERPARAMETER SEARCH")

    configurations = {

        "Logistic Regression": {

            "model": LogisticRegression(
                class_weight="balanced",
                max_iter=500,
                solver="lbfgs",
                random_state=RANDOM_STATE
            ),

            "parameters": {

                "C": [
                    0.01,
                    0.1,
                    1.0,
                    5.0,
                    10.0
                ],

                "max_iter": [
                    300,
                    500,
                    800
                ]
            },

            "filename": "tuned_logistic_regression.joblib"
        },


        "Decision Tree": {

            "model": DecisionTreeClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE
            ),

            "parameters": {

                "max_depth": [
                    10,
                    15,
                    20,
                    25,
                    None
                ],

                "min_samples_split": [
                    2,
                    5,
                    10,
                    20
                ],

                "min_samples_leaf": [
                    2,
                    5,
                    10
                ],

                "criterion": [
                    "gini",
                    "entropy",
                    "log_loss"
                ]
            },

            "filename": "tuned_decision_tree.joblib"
        },


        "Random Forest": {

            "model": RandomForestClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=1
            ),

            "parameters": {

                "n_estimators": [
                    50,
                    80,
                    100
                ],

                "max_depth": [
                    10,
                    15,
                    20,
                    None
                ],

                "min_samples_split": [
                    2,
                    5,
                    10
                ],

                "min_samples_leaf": [
                    2,
                    5,
                    10
                ],

                "max_features": [
                    "sqrt",
                    "log2"
                ]
            },

            "filename": "tuned_random_forest.joblib"
        },


        "Extra Trees": {

            "model": ExtraTreesClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=1
            ),

            "parameters": {

                "n_estimators": [
                    50,
                    80,
                    100
                ],

                "max_depth": [
                    10,
                    15,
                    20,
                    None
                ],

                "min_samples_split": [
                    2,
                    5,
                    10
                ],

                "min_samples_leaf": [
                    2,
                    5,
                    10
                ],

                "max_features": [
                    "sqrt",
                    "log2"
                ]
            },

            "filename": "tuned_extra_trees.joblib"
        }
    }

    print(
        f"[INFO] Models to tune: {len(configurations)}"
    )

    for name, config in configurations.items():

        print(
            f"[INFO] {name}"
        )

        print(
            f"       Search parameters: "
            f"{len(config['parameters'])}"
        )

    return configurations


# ============================================================
# SECTION 6 - TUNE INDIVIDUAL MODEL
# ============================================================

def tune_model(
    model_name,
    model,
    parameters,
    X_tuning,
    y_tuning
):

    section(
        f"HYPERPARAMETER TUNING: {model_name}"
    )

    cross_validation = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    search = RandomizedSearchCV(

        estimator=model,

        param_distributions=parameters,

        n_iter=N_ITER_SEARCH,

        scoring="f1_macro",

        cv=cross_validation,

        random_state=RANDOM_STATE,

        n_jobs=N_JOBS,

        verbose=1,

        return_train_score=True,

        error_score="raise"
    )

    start_time = time.time()

    search.fit(
        X_tuning,
        y_tuning
    )

    tuning_time = (
        time.time() - start_time
    )

    print("\n[RESULT] Best parameters:")

    print(
        search.best_params_
    )

    print(
        f"\n[RESULT] Best CV Macro F1: "
        f"{search.best_score_:.4f}"
    )

    print(
        f"[RESULT] Tuning time: "
        f"{tuning_time:.2f} seconds"
    )

    cv_results_df = pd.DataFrame(
        search.cv_results_
    )

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
    )

    cv_results_path = (
        REPORT_DIR
        / "parameter_results"
        / f"{safe_name}_cv_results.csv"
    )

    cv_results_df.to_csv(
        cv_results_path,
        index=False
    )

    return (
        search.best_estimator_,
        search.best_params_,
        search.best_score_,
        tuning_time,
        cv_results_df
    )


# ============================================================
# SECTION 7 - VALIDATION EVALUATION
# ============================================================

def evaluate_tuned_model(
    model,
    X_validation,
    y_validation,
    class_names
):

    start_time = time.time()

    predictions = model.predict(
        X_validation
    )

    prediction_time = (
        time.time() - start_time
    )

    metrics = {

        "accuracy": accuracy_score(
            y_validation,
            predictions
        ),

        "macro_precision": precision_score(
            y_validation,
            predictions,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_validation,
            predictions,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_validation,
            predictions,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            y_validation,
            predictions,
            average="weighted",
            zero_division=0
        ),

        "prediction_time_seconds": prediction_time
    }

    print("\n[VALIDATION RESULTS]")

    for metric_name, metric_value in metrics.items():

        print(
            f"{metric_name}: {metric_value:.4f}"
        )

    print("\n[CLASSIFICATION REPORT]")

    report = classification_report(
        y_validation,
        predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    )

    print(
        report
    )

    return metrics, predictions, report


# ============================================================
# SECTION 8 - SAVE TUNED MODELS
# ============================================================

def save_tuned_model(
    model,
    filename,
    model_name,
    best_parameters,
    cv_score
):

    model_path = (
        TUNED_MODEL_DIR
        / filename
    )

    joblib.dump(
        model,
        model_path
    )

    metadata = {

        "model_name": model_name,

        "best_parameters": best_parameters,

        "best_cv_macro_f1": cv_score,

        "random_state": RANDOM_STATE,

        "tuning_samples_limit": MAX_TUNING_SAMPLES,

        "cv_folds": CV_FOLDS,

        "scoring": "f1_macro"
    }

    metadata_path = (
        TUNED_MODEL_DIR
        / f"{filename.replace('.joblib', '_metadata.joblib')}"
    )

    joblib.dump(
        metadata,
        metadata_path
    )

    print(
        f"[SUCCESS] Model saved: {model_path}"
    )

    print(
        f"[SUCCESS] Metadata saved: {metadata_path}"
    )

    return model_path


# ============================================================
# SECTION 9 - TUNE ALL MODELS
# ============================================================

def tune_all_models(
    configurations,
    X_tuning,
    y_tuning,
    X_validation,
    y_validation,
    class_names
):

    section("STARTING ALL HYPERPARAMETER TUNING")

    tuning_results = []

    tuned_models = {}

    for model_name, config in configurations.items():

        (
            best_model,
            best_parameters,
            best_cv_score,
            tuning_time,
            cv_results
        ) = tune_model(

            model_name,

            config["model"],

            config["parameters"],

            X_tuning,

            y_tuning
        )

        # Evaluate on validation data

        (
            validation_metrics,
            predictions,
            classification_report_text
        ) = evaluate_tuned_model(

            best_model,

            X_validation,

            y_validation,

            class_names
        )

        # Save model

        save_tuned_model(

            best_model,

            config["filename"],

            model_name,

            best_parameters,

            best_cv_score
        )

        # Save classification report

        safe_name = (
            model_name.lower()
            .replace(" ", "_")
        )

        report_path = (
            REPORT_DIR
            / f"{safe_name}_classification_report.txt"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                classification_report_text
            )

        # Save result

        result = {

            "model": model_name,

            "best_cv_macro_f1": best_cv_score,

            "validation_accuracy": validation_metrics["accuracy"],

            "validation_macro_precision": validation_metrics["macro_precision"],

            "validation_macro_recall": validation_metrics["macro_recall"],

            "validation_macro_f1": validation_metrics["macro_f1"],

            "validation_weighted_f1": validation_metrics["weighted_f1"],

            "prediction_time_seconds": validation_metrics["prediction_time_seconds"],

            "tuning_time_seconds": tuning_time,

            "best_parameters": str(best_parameters)
        }

        tuning_results.append(
            result
        )

        tuned_models[model_name] = best_model

    results_df = pd.DataFrame(
        tuning_results
    )

    results_df = results_df.sort_values(
        by="validation_macro_f1",
        ascending=False
    ).reset_index(drop=True)

    results_df["rank"] = (
        np.arange(len(results_df)) + 1
    )

    results_path = (
        REPORT_DIR
        / "tuned_model_comparison.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\n[TUNED MODEL RANKING]")

    print(
        results_df[
            [
                "rank",
                "model",
                "best_cv_macro_f1",
                "validation_accuracy",
                "validation_macro_f1",
                "validation_weighted_f1"
            ]
        ].to_string(index=False)
    )

    return results_df, tuned_models


# ============================================================
# SECTION 10 - COMPARE BASELINE AND TUNED MODELS
# ============================================================

def compare_baseline_and_tuned(
    tuned_results
):

    section("BASELINE VS TUNED MODEL COMPARISON")

    baseline_results_path = (
        PROJECT_ROOT
        / "reports"
        / "baseline_models"
        / "baseline_model_comparison.csv"
    )

    evaluation_results_path = (
        PROJECT_ROOT
        / "reports"
        / "model_evaluation"
        / "detailed_model_evaluation.csv"
    )

    baseline_df = None

    if baseline_results_path.exists():

        baseline_df = pd.read_csv(
            baseline_results_path
        )

        print(
            "[INFO] Baseline comparison file loaded."
        )

    elif evaluation_results_path.exists():

        baseline_df = pd.read_csv(
            evaluation_results_path
        )

        print(
            "[INFO] Detailed evaluation file loaded."
        )

    else:

        print(
            "[WARNING] Baseline comparison file not found."
        )

        print(
            "[INFO] Tuned model comparison will still be saved."
        )

        return None

    # Normalize column names

    baseline_df.columns = (
        baseline_df.columns
        .str.lower()
        .str.strip()
    )

    tuned_df = tuned_results.copy()

    tuned_df.columns = (
        tuned_df.columns
        .str.lower()
        .str.strip()
    )

    # Support the actual baseline comparison CSV schema.
    if "model" not in baseline_df.columns:
        if "model_name" in baseline_df.columns:
            baseline_df = baseline_df.rename(
                columns={"model_name": "model"}
            )
        else:
            print("[WARNING] Baseline model column not found.")
            print("[INFO] Available columns:", list(baseline_df.columns))
            return None

    # Normalize model names consistently.
    baseline_df["model"] = (
        baseline_df["model"]
        .astype(str)
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", "_", regex=True)
    )

    tuned_df["model"] = (
        tuned_df["model"]
        .astype(str)
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", "_", regex=True)
    )

    # Find Macro F1 column

    possible_f1_columns = [
        "macro_f1",
        "macro_f1_score",
        "f1_macro"
    ]

    baseline_f1_column = None

    for column in possible_f1_columns:

        if column in baseline_df.columns:

            baseline_f1_column = column

            break

    if baseline_f1_column is None:

        print(
            "[WARNING] Baseline Macro F1 column not found."
        )

        print(
            "[INFO] Available columns:"
        )

        print(
            list(baseline_df.columns)
        )

        return None

    baseline_df = baseline_df[
        [
            "model",
            baseline_f1_column
        ]
    ].copy()

    baseline_df = baseline_df.rename(
        columns={
            baseline_f1_column: "baseline_macro_f1"
        }
    )

    tuned_df = tuned_df[
        [
            "model",
            "validation_macro_f1"
        ]
    ].copy()

    tuned_df = tuned_df.rename(
        columns={
            "validation_macro_f1": "tuned_macro_f1"
        }
    )

    comparison_df = baseline_df.merge(
        tuned_df,
        on="model",
        how="inner"
    )

    comparison_df["f1_improvement"] = (
        comparison_df["tuned_macro_f1"]
        - comparison_df["baseline_macro_f1"]
    )

    comparison_df["improvement_percentage"] = (
        comparison_df["f1_improvement"]
        / comparison_df["baseline_macro_f1"].replace(
            0,
            np.nan
        )
    ) * 100

    comparison_path = (
        REPORT_DIR
        / "baseline_vs_tuned_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    print(
        comparison_df.to_string(
            index=False
        )
    )

    return comparison_df


# ============================================================
# SECTION 11 - SAVE TUNING SUMMARY
# ============================================================

def generate_summary(
    results_df,
    comparison_df,
    total_time
):

    section("GENERATING TUNING SUMMARY")

    summary_path = (
        REPORT_DIR
        / "hyperparameter_tuning_summary.txt"
    )

    best_model = results_df.iloc[0]

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "HYPERPARAMETER TUNING SUMMARY\n"
        )

        file.write(
            "=" * 70 + "\n\n"
        )

        file.write(
            f"Models tuned: {len(results_df)}\n"
        )

        file.write(
            f"Maximum tuning samples: {MAX_TUNING_SAMPLES:,}\n"
        )

        file.write(
            f"Cross-validation folds: {CV_FOLDS}\n"
        )

        file.write(
            f"Search iterations per model: {N_ITER_SEARCH}\n"
        )

        file.write(
            f"Total execution time: {total_time:.2f} seconds\n\n"
        )

        file.write(
            "TUNED MODEL RANKING\n"
        )

        file.write(
            "-" * 70 + "\n"
        )

        for _, row in results_df.iterrows():

            file.write(
                f"{int(row['rank'])}. {row['model']}\n"
            )

            file.write(
                f"   CV Macro F1: {row['best_cv_macro_f1']:.4f}\n"
            )

            file.write(
                f"   Validation Macro F1: "
                f"{row['validation_macro_f1']:.4f}\n"
            )

            file.write(
                f"   Validation Accuracy: "
                f"{row['validation_accuracy']:.4f}\n\n"
            )

        file.write(
            "BEST TUNED MODEL\n"
        )

        file.write(
            "-" * 70 + "\n"
        )

        file.write(
            f"Model: {best_model['model']}\n"
        )

        file.write(
            f"Validation Macro F1: "
            f"{best_model['validation_macro_f1']:.4f}\n"
        )

        file.write(
            f"Validation Accuracy: "
            f"{best_model['validation_accuracy']:.4f}\n"
        )

        file.write(
            f"Best CV Macro F1: "
            f"{best_model['best_cv_macro_f1']:.4f}\n"
        )

        if comparison_df is not None:

            file.write(
                "\nBASELINE VS TUNED\n"
            )

            file.write(
                "-" * 70 + "\n"
            )

            for _, row in comparison_df.iterrows():

                file.write(
                    f"{row['model']}\n"
                )

                file.write(
                    f"   Baseline Macro F1: "
                    f"{row['baseline_macro_f1']:.4f}\n"
                )

                file.write(
                    f"   Tuned Macro F1: "
                    f"{row['tuned_macro_f1']:.4f}\n"
                )

                file.write(
                    f"   F1 Improvement: "
                    f"{row['f1_improvement']:.4f}\n\n"
                )

    print(
        f"[SUCCESS] Summary saved: {summary_path}"
    )


# ============================================================
# SECTION 12 - MAIN EXECUTION
# ============================================================

def main():

    start_time = time.time()

    section(
        "MODULE 19 - HYPERPARAMETER TUNING"
    )

    try:

        # 1. Create directories

        create_directories()

        # 2. Load train and validation datasets

        (
            X_train,
            y_train,
            X_validation,
            y_validation
        ) = load_data()

        # 3. Load encoder

        encoder, class_names = (
            load_label_encoder()
        )

        # 4. Prepare tuning sample

        (
            X_tuning,
            y_tuning
        ) = create_tuning_sample(
            X_train,
            y_train
        )

        # 5. Configure models

        configurations = (
            create_search_configurations()
        )

        # 6. Tune models

        (
            results_df,
            tuned_models
        ) = tune_all_models(

            configurations,

            X_tuning,

            y_tuning,

            X_validation,

            y_validation,

            class_names
        )

        # 7. Compare baseline and tuned models

        comparison_df = (
            compare_baseline_and_tuned(
                results_df
            )
        )

        # 8. Summary

        total_time = (
            time.time() - start_time
        )

        generate_summary(
            results_df,
            comparison_df,
            total_time
        )

        # 9. Final status

        section(
            "MODULE 19 COMPLETED SUCCESSFULLY"
        )

        print(
            "[SUCCESS] Hyperparameter tuning completed."
        )

        print(
            f"[SUCCESS] Models tuned: {len(tuned_models)}"
        )

        print(
            f"[SUCCESS] Best model: {results_df.iloc[0]['model']}"
        )

        print(
            f"[SUCCESS] Best validation Macro F1: "
            f"{results_df.iloc[0]['validation_macro_f1']:.4f}"
        )

        print(
            f"[SUCCESS] Total execution time: "
            f"{total_time:.2f} seconds"
        )

        print(
            f"[SUCCESS] Reports directory: {REPORT_DIR}"
        )

    except Exception as error:

        section(
            "MODULE 19 FAILED"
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