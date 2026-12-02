"""
MODULE 28
AUTOMATED MODEL RETRAINING & MODEL LIFECYCLE MANAGEMENT

Capabilities:
- Retraining trigger evaluation
- Dataset readiness validation
- Candidate model training
- Candidate/current model comparison
- Promotion / rejection decision
- Retraining history
- Lifecycle report generation

This module uses a controlled retraining workflow.
It does not automatically replace a production model without
meeting the configured acceptance criteria.
"""

from pathlib import Path
from datetime import datetime
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier

import joblib


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_DIR = PROJECT_ROOT / "data" / "samples"

MODEL_DIR = PROJECT_ROOT / "models" / "retraining"

REPORT_DIR = PROJECT_ROOT / "reports" / "automated_retraining"

DATASET_FILE = SAMPLE_DIR / "retraining_dataset.csv"

CURRENT_MODEL_FILE = MODEL_DIR / "current_model.joblib"

CANDIDATE_MODEL_FILE = MODEL_DIR / "candidate_model.joblib"

HISTORY_FILE = REPORT_DIR / "retraining_history.csv"

SUMMARY_FILE = REPORT_DIR / "retraining_summary.txt"

METRICS_FILE = REPORT_DIR / "retraining_metrics.csv"

LIFECYCLE_FILE = REPORT_DIR / "model_lifecycle.json"


# ============================================================
# RETRAINING CONFIGURATION
# ============================================================

MINIMUM_DATASET_SIZE = 100

RETRAINING_INTERVAL_DAYS = 30

DRIFT_TRIGGER_THRESHOLD = 0.25

PERFORMANCE_TRIGGER_THRESHOLD = 0.05

MINIMUM_MACRO_F1 = 0.30

MAXIMUM_ALLOWED_F1_DEGRADATION = 0.02

REQUIRE_CANDIDATE_IMPROVEMENT = True

RANDOM_STATE = 42


# ============================================================
# SAMPLE DATASET
# ============================================================

SAMPLE_DATA = [
    {
        "ticket_text": "Payment transaction failed",
        "customer_type": "Premium",
        "ticket_channel": "Email",
        "priority": "High",
    },
    {
        "ticket_text": "Cannot login to account",
        "customer_type": "Standard",
        "ticket_channel": "Web",
        "priority": "Medium",
    },
    {
        "ticket_text": "Server crash production application",
        "customer_type": "Enterprise",
        "ticket_channel": "Phone",
        "priority": "Urgent",
    },
    {
        "ticket_text": "Need refund for subscription",
        "customer_type": "Premium",
        "ticket_channel": "Chat",
        "priority": "High",
    },
    {
        "ticket_text": "General information request",
        "customer_type": "Standard",
        "ticket_channel": "Email",
        "priority": "Low",
    },
    {
        "ticket_text": "Dashboard report is incorrect",
        "customer_type": "Enterprise",
        "ticket_channel": "Web",
        "priority": "High",
    },
    {
        "ticket_text": "Password reset request",
        "customer_type": "Standard",
        "ticket_channel": "Chat",
        "priority": "Low",
    },
    {
        "ticket_text": "Urgent API outage affects customers",
        "customer_type": "Enterprise",
        "ticket_channel": "Phone",
        "priority": "Urgent",
    },
]


# ============================================================
# LIFECYCLE ENGINE
# ============================================================

class AutomatedRetrainingEngine:

    def __init__(self):

        print("=" * 75)
        print("AUTOMATED RETRAINING ENGINE")
        print("=" * 75)

        self.history = []

        self.current_metrics = {}

        self.candidate_metrics = {}

        MODEL_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

    # --------------------------------------------------------
    # DATA LOADING
    # --------------------------------------------------------

    def load_dataset(self):

        if DATASET_FILE.exists():

            dataframe = pd.read_csv(
                DATASET_FILE
            )

        else:

            dataframe = pd.DataFrame(
                SAMPLE_DATA
            )

            SAMPLE_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            dataframe.to_csv(
                DATASET_FILE,
                index=False
            )

            print(
                f"Sample dataset created: {DATASET_FILE}"
            )

        print(
            f"Dataset records: {len(dataframe):,}"
        )

        return dataframe

    # --------------------------------------------------------
    # DATA READINESS
    # --------------------------------------------------------

    def validate_dataset(
        self,
        dataframe
    ):

        required_columns = [
            "ticket_text",
            "priority",
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in dataframe.columns
        ]

        if missing_columns:

            raise ValueError(
                "Required columns missing: "
                + ", ".join(missing_columns)
            )

        if len(dataframe) < MINIMUM_DATASET_SIZE:

            warnings.warn(
                f"Dataset has {len(dataframe)} records. "
                f"Recommended minimum is "
                f"{MINIMUM_DATASET_SIZE}. "
                "The demonstration will continue."
            )

        dataframe = dataframe.copy()

        dataframe = dataframe.dropna(
            subset=[
                "ticket_text",
                "priority",
            ]
        )

        dataframe["ticket_text"] = (
            dataframe[
                "ticket_text"
            ]
            .astype(str)
        )

        dataframe["priority"] = (
            dataframe[
                "priority"
            ]
            .astype(str)
            .str.strip()
        )

        dataframe = dataframe[
            dataframe[
                "priority"
            ].isin([
                "Low",
                "Medium",
                "High",
                "Urgent",
            ])
        ]

        if dataframe.empty:

            raise ValueError(
                "No valid labeled training records found."
            )

        print(
            f"Valid training records: "
            f"{len(dataframe):,}"
        )

        print(
            "Class distribution:"
        )

        print(
            dataframe[
                "priority"
            ].value_counts()
        )

        return dataframe

    # --------------------------------------------------------
    # RETRAINING TRIGGER
    # --------------------------------------------------------

    def check_retraining_trigger(
        self,
        drift_score=0.0,
        performance_drop=0.0,
        last_training_date=None
    ):

        reasons = []

        # Drift trigger
        if (
            drift_score
            >= DRIFT_TRIGGER_THRESHOLD
        ):

            reasons.append(
                "Feature drift threshold exceeded"
            )

        # Performance trigger
        if (
            performance_drop
            >= PERFORMANCE_TRIGGER_THRESHOLD
        ):

            reasons.append(
                "Model performance degradation detected"
            )

        # Time trigger
        if last_training_date is not None:

            try:

                last_training = (
                    pd.to_datetime(
                        last_training_date
                    )
                )

                days_since_training = (
                    datetime.now()
                    - last_training.to_pydatetime()
                ).days

                if (
                    days_since_training
                    >= RETRAINING_INTERVAL_DAYS
                ):

                    reasons.append(
                        "Scheduled retraining interval reached"
                    )

            except Exception:

                warnings.warn(
                    "Invalid last training date. "
                    "Scheduled trigger skipped."
                )

        # No trigger
        if not reasons:

            decision = "NOT_REQUIRED"

        else:

            decision = "REQUIRED"

        return {
            "decision": decision,
            "reasons": reasons,
            "drift_score": drift_score,
            "performance_drop": performance_drop,
        }

    # --------------------------------------------------------
    # FEATURE PREPARATION
    # --------------------------------------------------------

    def prepare_features(
        self,
        dataframe
    ):

        dataframe = dataframe.copy()

        text_column = (
            "ticket_text"
        )

        categorical_columns = [
            column
            for column in [
                "customer_type",
                "ticket_channel",
            ]
            if column in dataframe.columns
        ]

        features = dataframe[
            [text_column]
            + categorical_columns
        ]

        target = dataframe[
            "priority"
        ]

        # Text transformer
        text_transformer = (
            TfidfVectorizer(
                max_features=3000,
                ngram_range=(1, 2),
                min_df=1,
            )
        )

        transformers = [
            (
                "text",
                text_transformer,
                text_column,
            )
        ]

        if categorical_columns:

            categorical_transformer = (
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="most_frequent"
                        ),
                    ),
                    (
                        "onehot",
                        OneHotEncoder(
                            handle_unknown="ignore"
                        ),
                    ),
                ])
            )

            transformers.append(
                (
                    "categorical",
                    categorical_transformer,
                    categorical_columns,
                )
            )

        preprocessor = (
            ColumnTransformer(
                transformers=transformers
            )
        )

        label_encoder = (
            LabelEncoder()
        )

        encoded_target = (
            label_encoder.fit_transform(
                target
            )
        )

        return (
            features,
            encoded_target,
            preprocessor,
            label_encoder,
        )

    # --------------------------------------------------------
    # TRAIN / VALIDATION SPLIT
    # --------------------------------------------------------

    def split_data(
        self,
        features,
        target
    ):

        try:

            return train_test_split(
                features,
                target,
                test_size=0.25,
                random_state=RANDOM_STATE,
                stratify=target,
            )

        except ValueError:

            warnings.warn(
                "Stratified split failed. "
                "Using non-stratified split."
            )

            return train_test_split(
                features,
                target,
                test_size=0.25,
                random_state=RANDOM_STATE,
            )

    # --------------------------------------------------------
    # TRAIN MODEL
    # --------------------------------------------------------

    def train_candidate(
        self,
        dataframe
    ):

        print("\nTRAINING CANDIDATE MODEL")

        (
            features,
            target,
            preprocessor,
            label_encoder,
        ) = self.prepare_features(
            dataframe
        )

        (
            X_train,
            X_validation,
            y_train,
            y_validation,
        ) = self.split_data(
            features,
            target
        )

        # Fit preprocessing only on train data
        X_train_processed = (
            preprocessor.fit_transform(
                X_train
            )
        )

        X_validation_processed = (
            preprocessor.transform(
                X_validation
            )
        )

        models = {
            "LogisticRegression": (
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                )
            ),

            "RandomForest": (
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=12,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )
            ),

            "ExtraTrees": (
                ExtraTreesClassifier(
                    n_estimators=100,
                    max_depth=12,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )
            ),
        }

        comparison = []

        best_model = None

        best_model_name = None

        best_macro_f1 = -1

        best_accuracy = 0

        for model_name, model in (
            models.items()
        ):

            print(
                f"\nTraining: {model_name}"
            )

            model.fit(
                X_train_processed,
                y_train
            )

            predictions = (
                model.predict(
                    X_validation_processed
                )
            )

            macro_f1 = (
                f1_score(
                    y_validation,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            )

            accuracy = (
                accuracy_score(
                    y_validation,
                    predictions
                )
            )

            comparison.append({
                "model": model_name,
                "macro_f1": macro_f1,
                "accuracy": accuracy,
            })

            print(
                f"Macro F1: {macro_f1:.4f}"
            )

            print(
                f"Accuracy: {accuracy:.4f}"
            )

            if (
                macro_f1
                > best_macro_f1
            ):

                best_macro_f1 = macro_f1

                best_accuracy = accuracy

                best_model = model

                best_model_name = model_name

        # Refit preprocessing and best model on full dataset
        full_processed = (
            preprocessor.fit_transform(
                features
            )
        )

        best_model.fit(
            full_processed,
            target
        )

        candidate_artifact = {
            "model": best_model,
            "model_name": best_model_name,
            "preprocessor": preprocessor,
            "label_encoder": label_encoder,
            "classes": label_encoder.classes_,
            "validation_macro_f1": best_macro_f1,
            "validation_accuracy": best_accuracy,
            "trained_at": datetime.now().isoformat(),
        }

        joblib.dump(
            candidate_artifact,
            CANDIDATE_MODEL_FILE
        )

        self.candidate_metrics = {
            "model_name": best_model_name,
            "macro_f1": best_macro_f1,
            "accuracy": best_accuracy,
            "comparison": comparison,
        }

        print(
            f"\nBest candidate: {best_model_name}"
        )

        print(
            f"Candidate Macro F1: "
            f"{best_macro_f1:.4f}"
        )

        return candidate_artifact

    # --------------------------------------------------------
    # CURRENT MODEL
    # --------------------------------------------------------

    def load_current_model(self):

        if CURRENT_MODEL_FILE.exists():

            return joblib.load(
                CURRENT_MODEL_FILE
            )

        return None

    # --------------------------------------------------------
    # PROMOTION DECISION
    # --------------------------------------------------------

    def evaluate_promotion(
        self,
        candidate,
        current
    ):

        candidate_f1 = (
            candidate[
                "validation_macro_f1"
            ]
        )

        candidate_accuracy = (
            candidate[
                "validation_accuracy"
            ]
        )

        if current is None:

            if (
                candidate_f1
                >= MINIMUM_MACRO_F1
            ):

                decision = "PROMOTE"

                reason = (
                    "No existing model. Candidate passed "
                    "minimum Macro F1 threshold."
                )

            else:

                decision = "REJECT"

                reason = (
                    "Candidate did not meet minimum "
                    "Macro F1 threshold."
                )

            return {
                "decision": decision,
                "reason": reason,
                "candidate_macro_f1": candidate_f1,
                "current_macro_f1": None,
                "candidate_accuracy": candidate_accuracy,
            }

        current_f1 = (
            current.get(
                "validation_macro_f1",
                0
            )
        )

        current_accuracy = (
            current.get(
                "validation_accuracy",
                0
            )
        )

        difference = (
            candidate_f1
            - current_f1
        )

        if (
            candidate_f1
            < MINIMUM_MACRO_F1
        ):

            decision = "REJECT"

            reason = (
                "Candidate is below minimum "
                "Macro F1 threshold."
            )

        elif (
            difference
            < -MAXIMUM_ALLOWED_F1_DEGRADATION
        ):

            decision = "REJECT"

            reason = (
                "Candidate Macro F1 degraded beyond "
                "allowed threshold."
            )

        elif (
            REQUIRE_CANDIDATE_IMPROVEMENT
            and difference <= 0
        ):

            decision = "REJECT"

            reason = (
                "Candidate did not improve Macro F1."
            )

        else:

            decision = "PROMOTE"

            reason = (
                "Candidate passed acceptance criteria."
            )

        return {
            "decision": decision,
            "reason": reason,
            "candidate_macro_f1": candidate_f1,
            "current_macro_f1": current_f1,
            "candidate_accuracy": candidate_accuracy,
            "current_accuracy": current_accuracy,
            "macro_f1_difference": difference,
        }

    # --------------------------------------------------------
    # PROMOTE MODEL
    # --------------------------------------------------------

    def promote_candidate(
        self,
        candidate
    ):

        if candidate is None:

            raise ValueError(
                "Candidate artifact is missing."
            )

        joblib.dump(
            candidate,
            CURRENT_MODEL_FILE
        )

        print(
            "\n[SUCCESS] Candidate model promoted "
            "to current model."
        )

    # --------------------------------------------------------
    # HISTORY
    # --------------------------------------------------------

    def record_history(
        self,
        trigger,
        metrics,
        decision
    ):

        record = {
            "timestamp": datetime.now().isoformat(),
            "trigger": trigger,
            "candidate_model": metrics.get(
                "model_name"
            ),
            "candidate_macro_f1": metrics.get(
                "macro_f1"
            ),
            "candidate_accuracy": metrics.get(
                "accuracy"
            ),
            "decision": decision.get(
                "decision"
            ),
            "reason": decision.get(
                "reason"
            ),
        }

        self.history.append(
            record
        )

        history_df = (
            pd.DataFrame(
                self.history
            )
        )

        if HISTORY_FILE.exists():

            existing = (
                pd.read_csv(
                    HISTORY_FILE
                )
            )

            history_df = pd.concat(
                [
                    existing,
                    history_df,
                ],
                ignore_index=True
            )

        history_df.to_csv(
            HISTORY_FILE,
            index=False
        )

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    def save_metrics(
        self,
        metrics,
        decision
    ):

        comparison = (
            pd.DataFrame(
                metrics.get(
                    "comparison",
                    []
                )
            )
        )

        if not comparison.empty:

            comparison.to_csv(
                METRICS_FILE,
                index=False
            )

        lifecycle = {
            "updated_at": datetime.now().isoformat(),
            "candidate": metrics,
            "promotion_decision": decision,
        }

        with open(
            LIFECYCLE_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                lifecycle,
                file,
                indent=4,
                default=str
            )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    def save_summary(
        self,
        trigger,
        decision,
        metrics
    ):

        with open(
            SUMMARY_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                "AUTOMATED RETRAINING SUMMARY\n"
            )

            file.write("=" * 75 + "\n\n")

            file.write(
                f"Generated: {datetime.now()}\n"
            )

            file.write(
                f"Retraining trigger: "
                f"{trigger['decision']}\n"
            )

            file.write(
                "Trigger reasons:\n"
            )

            for reason in (
                trigger[
                    "reasons"
                ]
            ):

                file.write(
                    f"- {reason}\n"
                )

            file.write("\n")

            file.write(
                f"Candidate model: "
                f"{metrics['model_name']}\n"
            )

            file.write(
                f"Candidate Macro F1: "
                f"{metrics['macro_f1']:.4f}\n"
            )

            file.write(
                f"Candidate Accuracy: "
                f"{metrics['accuracy']:.4f}\n"
            )

            file.write("\n")

            file.write(
                f"Promotion decision: "
                f"{decision['decision']}\n"
            )

            file.write(
                f"Reason: "
                f"{decision['reason']}\n"
            )

            file.write("\n")

            file.write(
                "NOTE: Sample training data is used "
                "when the demonstration dataset is small. "
                "Production retraining requires sufficient "
                "real labeled tickets and a separate "
                "untouched evaluation dataset.\n"
            )

    # --------------------------------------------------------
    # RUN
    # --------------------------------------------------------

    def run(self):

        dataframe = (
            self.load_dataset()
        )

        dataframe = (
            self.validate_dataset(
                dataframe
            )
        )

        print("\nRETRAINING TRIGGER CHECK")

        # Demo trigger. In later integration modules,
        # drift and performance values will come from
        # monitoring reports.
        trigger = (
            self.check_retraining_trigger(
                drift_score=0.30,
                performance_drop=0.06,
                last_training_date="2026-01-01",
            )
        )

        print(
            f"Decision: {trigger['decision']}"
        )

        for reason in (
            trigger[
                "reasons"
            ]
        ):

            print(
                f"- {reason}"
            )

        if (
            trigger[
                "decision"
            ]
            != "REQUIRED"
        ):

            print(
                "\nRetraining not required."
            )

            return

        candidate = (
            self.train_candidate(
                dataframe
            )
        )

        current = (
            self.load_current_model()
        )

        decision = (
            self.evaluate_promotion(
                candidate,
                current
            )
        )

        print("\nPROMOTION DECISION")

        print("=" * 75)

        print(
            f"Decision: {decision['decision']}"
        )

        print(
            f"Reason: {decision['reason']}"
        )

        if (
            decision[
                "decision"
            ]
            == "PROMOTE"
        ):

            self.promote_candidate(
                candidate
            )

        else:

            print(
                "\nCandidate rejected. "
                "Current model remains unchanged."
            )

        # Save history and reports
        self.record_history(
            trigger,
            self.candidate_metrics,
            decision
        )

        self.save_metrics(
            self.candidate_metrics,
            decision
        )

        self.save_summary(
            trigger,
            decision,
            self.candidate_metrics
        )

        print("\n")

        print("=" * 75)

        print(
            "MODULE 28 FINISHED SUCCESSFULLY"
        )

        print("=" * 75)

        print(
            f"Candidate model: "
            f"{self.candidate_metrics['model_name']}"
        )

        print(
            f"Candidate Macro F1: "
            f"{self.candidate_metrics['macro_f1']:.4f}"
        )

        print(
            f"Promotion decision: "
            f"{decision['decision']}"
        )

        print(
            f"Summary: {SUMMARY_FILE}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    engine = (
        AutomatedRetrainingEngine()
    )

    engine.run()


if __name__ == "__main__":

    main()