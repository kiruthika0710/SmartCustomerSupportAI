# ============================================================
# MODULE 21 - MODEL EXPLAINABILITY & FEATURE IMPORTANCE
# Project: Smart Customer Support Ticket Prioritization
# ============================================================

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import joblib

from scipy.sparse import load_npz

from sklearn.metrics import f1_score
from sklearn.inspection import permutation_importance

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models" / "final"

PREPROCESSING_DIR = PROJECT_ROOT / "models" / "preprocessing"

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "model_ready"

REPORT_DIR = PROJECT_ROOT / "reports" / "model_explainability"

RANDOM_STATE = 42

# Sampling limits to reduce memory and computation.
PERMUTATION_SAMPLE_SIZE = 1000
SHAP_SAMPLE_SIZE = 150
BACKGROUND_SAMPLE_SIZE = 50

# Limit permutation importance to the most relevant
# features where feature count is very high.
MAX_PERMUTATION_FEATURES = 40

PERMUTATION_REPEATS = 2

TOP_FEATURES_TO_PLOT = 20


# ============================================================
# SECTION 1 - DIRECTORY SETUP
# ============================================================

def section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def create_directories():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    (REPORT_DIR / "plots").mkdir(
        parents=True,
        exist_ok=True
    )

    (REPORT_DIR / "shap").mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# SECTION 2 - LOAD FINAL MODEL
# ============================================================

def load_final_model():

    section("LOADING FINAL MODEL")

    model_path = (
        MODEL_DIR
        / "final_priority_model.joblib"
    )

    metadata_path = (
        MODEL_DIR
        / "final_priority_model_metadata.joblib"
    )

    if not model_path.exists():

        raise FileNotFoundError(
            f"Final model not found: {model_path}"
        )

    model = joblib.load(
        model_path
    )

    metadata = None

    if metadata_path.exists():

        metadata = joblib.load(
            metadata_path
        )

    print(
        "[SUCCESS] Final model loaded."
    )

    if metadata:

        print(
            f"[INFO] Model name: "
            f"{metadata.get('selected_model', 'Unknown')}"
        )

    print(
        f"[INFO] Model type: {type(model).__name__}"
    )

    return model, metadata


# ============================================================
# SECTION 3 - LOAD TEST DATA FOR EXPLAINABILITY
# ============================================================

def load_test_data():

    section("LOADING TEST DATA")

    X_test_path = DATA_DIR / "test_X.npz"

    y_test_path = DATA_DIR / "test_y.parquet"

    if not X_test_path.exists():

        raise FileNotFoundError(
            f"Test features missing: {X_test_path}"
        )

    if not y_test_path.exists():

        raise FileNotFoundError(
            f"Test target missing: {y_test_path}"
        )

    X_test = load_npz(
        X_test_path
    )

    y_test_df = pd.read_parquet(
        y_test_path
    )

    y_test = y_test_df[
        "encoded_target"
    ].to_numpy()

    print(
        f"[INFO] Test matrix shape: {X_test.shape}"
    )

    print(
        f"[INFO] Test records: {len(y_test):,}"
    )

    if X_test.shape[0] != len(y_test):

        raise ValueError(
            "Feature and target row count mismatch."
        )

    return X_test, y_test


# ============================================================
# SECTION 4 - LOAD FEATURE NAMES
# ============================================================

def load_feature_names(
    feature_count
):

    section("LOADING FEATURE NAMES")

    feature_names_path = (
        DATA_DIR
        / "feature_names.csv"
    )

    feature_names = None

    if feature_names_path.exists():

        try:

            feature_df = pd.read_csv(
                feature_names_path
            )

            # Look for a suitable feature-name column.

            possible_columns = [
                "feature_name",
                "feature",
                "name",
                "transformed_feature",
                "column"
            ]

            selected_column = None

            for column in possible_columns:

                if column in feature_df.columns:

                    selected_column = column

                    break

            if selected_column is not None:

                feature_names = (
                    feature_df[selected_column]
                    .astype(str)
                    .tolist()
                )

            else:

                feature_names = (
                    feature_df.iloc[:, 0]
                    .astype(str)
                    .tolist()
                )

        except Exception as error:

            print(
                f"[WARNING] Could not read feature names: {error}"
            )

    if feature_names is None:

        feature_names = [
            f"feature_{index}"
            for index in range(feature_count)
        ]

    if len(feature_names) != feature_count:

        print(
            "[WARNING] Feature-name count does not match matrix."
        )

        print(
            f"[INFO] Names: {len(feature_names)}"
        )

        print(
            f"[INFO] Matrix features: {feature_count}"
        )

        feature_names = [
            f"feature_{index}"
            for index in range(feature_count)
        ]

    print(
        f"[INFO] Loaded feature names: {len(feature_names):,}"
    )

    return np.array(
        feature_names,
        dtype=str
    )


# ============================================================
# SECTION 5 - CREATE EXPLAINABILITY SAMPLES
# ============================================================

def create_samples(
    X_test,
    y_test
):

    section(
        "CREATING EXPLAINABILITY SAMPLES"
    )

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    total_records = X_test.shape[0]

    permutation_size = min(
        PERMUTATION_SAMPLE_SIZE,
        total_records
    )

    shap_size = min(
        SHAP_SAMPLE_SIZE,
        total_records
    )

    background_size = min(
        BACKGROUND_SAMPLE_SIZE,
        total_records
    )

    indices = rng.choice(
        total_records,
        size=max(
            permutation_size,
            shap_size,
            background_size
        ),
        replace=False
    )

    X_sample = X_test[
        indices[:permutation_size]
    ]

    y_sample = y_test[
        indices[:permutation_size]
    ]

    X_shap_sample = X_test[
        indices[:shap_size]
    ]

    X_background = X_test[
        indices[:background_size]
    ]

    # Convert only small samples to dense format.
    # This avoids converting the entire dataset.

    X_sample_dense = X_sample.toarray()

    X_shap_dense = X_shap_sample.toarray()

    X_background_dense = X_background.toarray()

    print(
        f"[INFO] Permutation sample: {X_sample_dense.shape}"
    )

    print(
        f"[INFO] SHAP sample: {X_shap_dense.shape}"
    )

    print(
        f"[INFO] Background sample: {X_background_dense.shape}"
    )

    return (
        X_sample_dense,
        y_sample,
        X_shap_dense,
        X_background_dense
    )


# ============================================================
# SECTION 6 - MODEL-BASED FEATURE IMPORTANCE
# ============================================================

def extract_model_feature_importance(
    model,
    feature_names
):

    section(
        "EXTRACTING MODEL FEATURE IMPORTANCE"
    )

    importance_values = None

    # Tree-based models

    if hasattr(
        model,
        "feature_importances_"
    ):

        importance_values = (
            model.feature_importances_
        )

        print(
            "[INFO] Using model feature_importances_"
        )

    # Logistic Regression

    elif hasattr(
        model,
        "coef_"
    ):

        coefficients = model.coef_

        # For multiclass models, calculate the mean
        # absolute coefficient across all classes.

        if coefficients.ndim == 2:

            importance_values = np.mean(
                np.abs(coefficients),
                axis=0
            )

        else:

            importance_values = np.abs(
                coefficients
            )

        print(
            "[INFO] Using absolute Logistic Regression coefficients"
        )

    else:

        print(
            "[WARNING] Model does not expose native feature importance."
        )

        return None

    if len(importance_values) != len(feature_names):

        print(
            "[WARNING] Importance count does not match feature names."
        )

        return None

    importance_df = pd.DataFrame({

        "feature": feature_names,

        "importance": importance_values

    })

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False
    ).reset_index(
        drop=True
    )

    importance_df["importance_percentage"] = (
        importance_df["importance"]
        / importance_df["importance"].sum()
        * 100
    )

    output_path = (
        REPORT_DIR
        / "model_feature_importance.csv"
    )

    importance_df.to_csv(
        output_path,
        index=False
    )

    print(
        "\n[TOP MODEL FEATURES]"
    )

    print(
        importance_df.head(20).to_string(
            index=False
        )
    )

    print(
        f"\n[SUCCESS] Saved: {output_path}"
    )

    return importance_df

# ============================================================
# CORRECTED SECTION 7 - PERMUTATION FEATURE IMPORTANCE
# ============================================================

def generate_permutation_importance(
    model,
    X_sample,
    y_sample,
    feature_names,
    model_importance_df=None
):

    section(
        "PERMUTATION FEATURE IMPORTANCE"
    )

    if model_importance_df is not None:

        selected_features = (
            model_importance_df
            .head(MAX_PERMUTATION_FEATURES)["feature"]
            .tolist()
        )

        feature_indices = [
            np.where(
                feature_names == feature
            )[0][0]
            for feature in selected_features
        ]

    else:

        feature_indices = list(
            range(
                min(
                    MAX_PERMUTATION_FEATURES,
                    len(feature_names)
                )
            )
        )

        selected_features = feature_names[
            feature_indices
        ].tolist()

    print(
        f"[INFO] Features being evaluated: {len(feature_indices)}"
    )

    print(
        f"[INFO] Evaluation records: {len(y_sample):,}"
    )

    print(
        "[INFO] Calculating baseline Macro F1..."
    )

    baseline_predictions = model.predict(
        X_sample
    )

    baseline_score = f1_score(
        y_sample,
        baseline_predictions,
        average="macro",
        zero_division=0
    )

    print(
        f"[INFO] Baseline Macro F1: {baseline_score:.4f}"
    )

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    importance_results = []

    start_time = time.time()

    for position, feature_index in enumerate(
        feature_indices,
        start=1
    ):

        feature_name = feature_names[
            feature_index
        ]

        score_drops = []

        for repeat in range(
            PERMUTATION_REPEATS
        ):

            # Copy the full feature matrix.
            # Only the selected column is shuffled.

            X_permuted = X_sample.copy()

            shuffled_values = (
                X_permuted[:, feature_index].copy()
            )

            rng.shuffle(
                shuffled_values
            )

            X_permuted[:, feature_index] = (
                shuffled_values
            )

            predictions = model.predict(
                X_permuted
            )

            permuted_score = f1_score(
                y_sample,
                predictions,
                average="macro",
                zero_division=0
            )

            score_drop = (
                baseline_score
                - permuted_score
            )

            score_drops.append(
                score_drop
            )

        importance_results.append({

            "feature": feature_name,

            "permutation_importance_mean": np.mean(
                score_drops
            ),

            "permutation_importance_std": np.std(
                score_drops
            )
        })

        print(
            f"[{position}/{len(feature_indices)}] "
            f"{feature_name}: "
            f"{np.mean(score_drops):.6f}"
        )

    elapsed_time = (
        time.time() - start_time
    )

    importance_df = pd.DataFrame(
        importance_results
    )

    importance_df = importance_df.sort_values(
        "permutation_importance_mean",
        ascending=False
    ).reset_index(
        drop=True
    )

    output_path = (
        REPORT_DIR
        / "permutation_feature_importance.csv"
    )

    importance_df.to_csv(
        output_path,
        index=False
    )

    print(
        "\n[TOP PERMUTATION FEATURES]"
    )

    print(
        importance_df.head(20).to_string(
            index=False
        )
    )

    print(
        f"\n[INFO] Execution time: {elapsed_time:.2f} seconds"
    )

    print(
        f"[SUCCESS] Saved: {output_path}"
    )

    return importance_df


# ============================================================
# SECTION 8 - GENERATE SHAP EXPLANATIONS
# ============================================================

def generate_shap_explanations(
    model,
    X_shap,
    X_background,
    feature_names
):

    section(
        "SHAP EXPLAINABILITY"
    )

    try:

        import shap

    except ImportError:

        print(
            "[WARNING] SHAP is not installed."
        )

        print(
            "[INFO] Skipping SHAP analysis."
        )

        return None

    print(
        f"[INFO] SHAP version: {shap.__version__}"
    )

    print(
        f"[INFO] SHAP model: {type(model).__name__}"
    )

    shap_values = None

    explanation_type = None

    # --------------------------------------------------------
    # TREE MODELS
    # --------------------------------------------------------

    tree_model_names = (
        "DecisionTreeClassifier",
        "RandomForestClassifier",
        "ExtraTreesClassifier"
    )

    try:

        if type(model).__name__ in tree_model_names:

            print(
                "[INFO] Using SHAP TreeExplainer."
            )

            explainer = shap.TreeExplainer(
                model
            )

            shap_values = explainer.shap_values(
                X_shap
            )

            explanation_type = "Tree SHAP"

        # ----------------------------------------------------
        # LINEAR MODELS
        # ----------------------------------------------------

        elif type(model).__name__ == "LogisticRegression":

            print(
                "[INFO] Using SHAP LinearExplainer."
            )

            explainer = shap.LinearExplainer(
                model,
                X_background
            )

            shap_values = explainer.shap_values(
                X_shap
            )

            explanation_type = "Linear SHAP"

        # ----------------------------------------------------
        # OTHER MODEL TYPES
        # ----------------------------------------------------

        else:

            print(
                "[INFO] Trying general SHAP Explainer."
            )

            explainer = shap.Explainer(
                model.predict,
                X_background
            )

            explanation = explainer(
                X_shap
            )

            shap_values = explanation.values

            explanation_type = "General SHAP"

    except Exception as error:

        print(
            "[WARNING] SHAP calculation failed."
        )

        print(
            f"[WARNING] Reason: {error}"
        )

        print(
            "[INFO] Native and permutation importance "
            "reports will still be available."
        )

        return None

    # --------------------------------------------------------
    # NORMALIZE SHAP OUTPUT SHAPE
    # --------------------------------------------------------

    # Multiclass SHAP output may be:
    # - list containing one matrix per class
    # - array with shape samples x features x classes
    # - array with shape classes x samples x features

    if isinstance(
        shap_values,
        list
    ):

        shap_array = np.stack(
            [
                np.asarray(values)
                for values in shap_values
            ],
            axis=0
        )

        # Shape:
        # classes x samples x features

        mean_absolute_values = np.mean(
            np.abs(shap_array),
            axis=(0, 1)
        )

        # For plots, aggregate over classes.

        plot_values = np.mean(
            np.abs(shap_array),
            axis=0
        )

        plot_values = (
            plot_values
            * np.sign(
                np.mean(
                    shap_array,
                    axis=0
                )
            )
        )

    else:

        shap_array = np.asarray(
            shap_values
        )

        if shap_array.ndim == 2:

            mean_absolute_values = np.mean(
                np.abs(shap_array),
                axis=0
            )

            plot_values = shap_array

        elif shap_array.ndim == 3:

            # Common format:
            # samples x features x classes

            if shap_array.shape[0] == X_shap.shape[0]:

                mean_absolute_values = np.mean(
                    np.abs(shap_array),
                    axis=(0, 2)
                )

                plot_values = np.mean(
                    shap_array,
                    axis=2
                )

            # Alternative format:
            # classes x samples x features

            elif shap_array.shape[1] == X_shap.shape[0]:

                mean_absolute_values = np.mean(
                    np.abs(shap_array),
                    axis=(0, 1)
                )

                plot_values = np.mean(
                    shap_array,
                    axis=0
                )

            else:

                print(
                    "[WARNING] Unknown SHAP array format."
                )

                return None

        else:

            print(
                "[WARNING] Unsupported SHAP array dimensions:"
                f" {shap_array.shape}"
            )

            return None

    if len(mean_absolute_values) != len(feature_names):

        print(
            "[WARNING] SHAP feature count mismatch."
        )

        return None

    # --------------------------------------------------------
    # SHAP IMPORTANCE REPORT
    # --------------------------------------------------------

    shap_importance_df = pd.DataFrame({

        "feature": feature_names,

        "mean_absolute_shap": mean_absolute_values

    })

    shap_importance_df = (
        shap_importance_df
        .sort_values(
            "mean_absolute_shap",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )

    output_path = (
        REPORT_DIR
        / "shap"
        / "shap_feature_importance.csv"
    )

    shap_importance_df.to_csv(
        output_path,
        index=False
    )

    print(
        "\n[TOP SHAP FEATURES]"
    )

    print(
        shap_importance_df.head(20).to_string(
            index=False
        )
    )

    print(
        f"\n[SUCCESS] SHAP report saved: {output_path}"
    )

    # --------------------------------------------------------
    # SHAP SUMMARY PLOT
    # --------------------------------------------------------

    try:

        max_features = min(
            TOP_FEATURES_TO_PLOT,
            len(feature_names)
        )
        top_names = (
            shap_importance_df
            .head(max_features)["feature"]
            .to_numpy()
        )

        # Find the correct original column indices
        # from the full transformed feature list.

        top_indices = [
            np.where(
                feature_names == feature
            )[0][0]
            for feature in top_names
        ]

        shap_plot_data = plot_values[
            :, top_indices
        ]

        feature_plot_data = X_shap[
            :, top_indices
        ]

        plt.figure(
            figsize=(12, 8)
        )

        shap.summary_plot(

            shap_plot_data,

            feature_plot_data,

            feature_names=top_names,

            max_display=max_features,

            show=False

        )

        plt.tight_layout()

        plot_path = (
            REPORT_DIR
            / "plots"
            / "shap_summary_plot.png"
        )

        plt.savefig(
            plot_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close()

        print(
            f"[SUCCESS] SHAP plot saved: {plot_path}"
        )

    except Exception as error:

        print(
            "[WARNING] SHAP visualization failed:"
        )

        print(
            error
        )

    return shap_importance_df


# ============================================================
# SECTION 9 - FEATURE IMPORTANCE VISUALIZATION
# ============================================================

def create_importance_plot(
    importance_df,
    value_column,
    title,
    filename,
    x_label
):

    if importance_df is None:

        print(
            f"[INFO] Skipping plot: {title}"
        )

        return

    if importance_df.empty:

        return

    top_df = importance_df.head(
        TOP_FEATURES_TO_PLOT
    ).copy()

    top_df = top_df.sort_values(
        value_column,
        ascending=True
    )

    plt.figure(
        figsize=(12, 8)
    )

    plt.barh(
        top_df["feature"],
        top_df[value_column]
    )

    plt.title(
        title
    )

    plt.xlabel(
        x_label
    )

    plt.ylabel(
        "Feature"
    )

    plt.tight_layout()

    plot_path = (
        REPORT_DIR
        / "plots"
        / filename
    )

    plt.savefig(
        plot_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"[SUCCESS] Plot saved: {plot_path}"
    )


# ============================================================
# SECTION 10 - COMPARE FEATURE IMPORTANCE METHODS
# ============================================================

def compare_importance_methods(
    model_importance_df,
    permutation_df,
    shap_df
):

    section(
        "COMPARING FEATURE IMPORTANCE METHODS"
    )

    combined_df = None

    # --------------------------------------------------------
    # MODEL IMPORTANCE
    # --------------------------------------------------------

    if model_importance_df is not None:

        combined_df = model_importance_df[
            [
                "feature",
                "importance"
            ]
        ].rename(
            columns={
                "importance": "model_importance"
            }
        )

    # --------------------------------------------------------
    # PERMUTATION IMPORTANCE
    # --------------------------------------------------------

    if permutation_df is not None:

        if combined_df is None:

            combined_df = permutation_df[
                [
                    "feature",
                    "permutation_importance_mean"
                ]
            ].copy()

        else:

            combined_df = combined_df.merge(
                permutation_df[
                    [
                        "feature",
                        "permutation_importance_mean"
                    ]
                ],
                on="feature",
                how="outer"
            )

    # --------------------------------------------------------
    # SHAP IMPORTANCE
    # --------------------------------------------------------

    if shap_df is not None:

        if combined_df is None:

            combined_df = shap_df[
                [
                    "feature",
                    "mean_absolute_shap"
                ]
            ].copy()

        else:

            combined_df = combined_df.merge(
                shap_df[
                    [
                        "feature",
                        "mean_absolute_shap"
                    ]
                ],
                on="feature",
                how="outer"
            )

    if combined_df is None:

        print(
            "[WARNING] No feature importance results available."
        )

        return None

    combined_df = combined_df.fillna(
        0
    )

    output_path = (
        REPORT_DIR
        / "feature_importance_comparison.csv"
    )

    combined_df.to_csv(
        output_path,
        index=False
    )

    print(
        combined_df.head(30).to_string(
            index=False
        )
    )

    print(
        f"\n[SUCCESS] Comparison saved: {output_path}"
    )

    return combined_df


# ============================================================
# SECTION 11 - GENERATE SUMMARY
# ============================================================

def generate_summary(
    model,
    metadata,
    model_importance_df,
    permutation_df,
    shap_df,
    total_time
):

    section(
        "GENERATING EXPLAINABILITY SUMMARY"
    )

    summary_path = (
        REPORT_DIR
        / "explainability_summary.txt"
    )

    model_name = (
        metadata.get(
            "selected_model",
            type(model).__name__
        )
        if metadata
        else type(model).__name__
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "MODEL EXPLAINABILITY SUMMARY\n"
        )

        file.write(
            "=" * 70 + "\n\n"
        )

        file.write(
            f"Model: {model_name}\n"
        )

        file.write(
            f"Model type: {type(model).__name__}\n"
        )

        file.write(
            f"Execution time: {total_time:.2f} seconds\n\n"
        )

        # ----------------------------------------------------
        # MODEL IMPORTANCE
        # ----------------------------------------------------

        if model_importance_df is not None:

            file.write(
                "TOP MODEL-BASED FEATURES\n"
            )

            file.write(
                "-" * 70 + "\n"
            )

            for _, row in model_importance_df.head(10).iterrows():

                file.write(
                    f"{row['feature']}: "
                    f"{row['importance']:.6f}\n"
                )

            file.write(
                "\n"
            )

        # ----------------------------------------------------
        # PERMUTATION
        # ----------------------------------------------------

        if permutation_df is not None:

            file.write(
                "TOP PERMUTATION FEATURES\n"
            )

            file.write(
                "-" * 70 + "\n"
            )

            for _, row in permutation_df.head(10).iterrows():

                file.write(
                    f"{row['feature']}: "
                    f"{row['permutation_importance_mean']:.6f}\n"
                )

            file.write(
                "\n"
            )

        # ----------------------------------------------------
        # SHAP
        # ----------------------------------------------------

        if shap_df is not None:

            file.write(
                "TOP SHAP FEATURES\n"
            )

            file.write(
                "-" * 70 + "\n"
            )

            for _, row in shap_df.head(10).iterrows():

                file.write(
                    f"{row['feature']}: "
                    f"{row['mean_absolute_shap']:.6f}\n"
                )

            file.write(
                "\n"
            )

        file.write(
            "INTERPRETATION NOTES\n"
        )

        file.write(
            "-" * 70 + "\n"
        )

        file.write(
            "Feature importance indicates association with model predictions "
            "and does not establish causality.\n"
        )

        file.write(
            "Permutation importance measures the change in model performance "
            "after a feature is shuffled.\n"
        )

        file.write(
            "SHAP values estimate the contribution of features to model "
            "outputs relative to a background dataset.\n"
        )

        file.write(
            "The explainability analysis used a sample of the test data "
            "for computational efficiency.\n"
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
        "MODULE 21 - MODEL EXPLAINABILITY"
    )

    try:

        # 1. Create directories

        create_directories()

        # 2. Load final model

        model, metadata = (
            load_final_model()
        )

        # 3. Load test data

        X_test, y_test = (
            load_test_data()
        )

        # 4. Load feature names

        feature_names = (
            load_feature_names(
                X_test.shape[1]
            )
        )

        # 5. Create samples

        (
            X_permutation,
            y_permutation,
            X_shap,
            X_background
        ) = create_samples(
            X_test,
            y_test
        )

        # 6. Model-based importance

        model_importance_df = (
            extract_model_feature_importance(
                model,
                feature_names
            )
        )

        # 7. Permutation importance

        permutation_df = (
            generate_permutation_importance(
                model,
                X_permutation,
                y_permutation,
                feature_names,
                model_importance_df
            )
        )

        # 8. SHAP

        shap_df = (
            generate_shap_explanations(
                model,
                X_shap,
                X_background,
                feature_names
            )
        )

        # 9. Feature importance plots

        create_importance_plot(

            model_importance_df,

            "importance",

            "Model-Based Feature Importance",

            "model_feature_importance.png",

            "Importance"
        )

        create_importance_plot(

            permutation_df,

            "permutation_importance_mean",

            "Permutation Feature Importance",

            "permutation_feature_importance.png",

            "Mean Macro F1 Decrease"
        )

        create_importance_plot(

            shap_df,

            "mean_absolute_shap",

            "Mean Absolute SHAP Importance",

            "shap_feature_importance.png",

            "Mean Absolute SHAP Value"
        )

        # 10. Compare methods

        comparison_df = (
            compare_importance_methods(
                model_importance_df,
                permutation_df,
                shap_df
            )
        )

        # 11. Summary

        total_time = (
            time.time() - start_time
        )

        generate_summary(
            model,
            metadata,
            model_importance_df,
            permutation_df,
            shap_df,
            total_time
        )

        # ----------------------------------------------------
        # FINAL STATUS
        # ----------------------------------------------------

        section(
            "MODULE 21 COMPLETED SUCCESSFULLY"
        )

        print(
            "[SUCCESS] Model explainability completed."
        )

        print(
            f"[SUCCESS] Model: {type(model).__name__}"
        )

        print(
            "[SUCCESS] Native feature importance generated "
            if model_importance_df is not None
            else "[INFO] Native feature importance unavailable.\n"
        )

        print(
            "[SUCCESS] Permutation importance generated."
            if permutation_df is not None
            else "[WARNING] Permutation importance unavailable."
        )

        print(
            "[SUCCESS] SHAP generated."
            if shap_df is not None
            else "[INFO] SHAP unavailable or skipped."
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
            "MODULE 21 FAILED"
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