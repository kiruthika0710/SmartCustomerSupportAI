
"""
MODULE 23 - MODEL INFERENCE PIPELINE & PREDICTION ENGINE

Purpose:
    - Load the latest registered model
    - Load preprocessing and label encoding artifacts
    - Process new support tickets
    - Generate priority predictions
    - Generate probability/confidence scores
    - Save prediction results

Project:
    Smart Customer Support Ticket Prioritization
    & SLA Risk Prediction System

NOTE:
    This is an initial inference prototype.
    Some training features may not be available when a new
    ticket is first submitted. In particular, SLA target hours,
    customer satisfaction, reopen count and other operational
    fields must be reviewed for prediction-time availability.
"""

from pathlib import Path
from datetime import datetime
import json
import re
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REGISTRY_ROOT = (
    PROJECT_ROOT
    / "models"
    / "registry"
    / "priority_model"
)

LATEST_MODEL_POINTER = (
    REGISTRY_ROOT
    / "latest.json"
)

PREPROCESSOR_PATH = (
    PROJECT_ROOT
    / "models"
    / "preprocessing"
    / "preprocessor.joblib"
)

LABEL_ENCODER_PATH = (
    PROJECT_ROOT
    / "models"
    / "preprocessing"
    / "priority_label_encoder.joblib"
)

FEATURE_NAMES_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_ready"
    / "feature_names.csv"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "predictions"
)

PREDICTION_REPORT_ROOT = (
    PROJECT_ROOT
    / "reports"
    / "inference"
)

SAMPLE_INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "samples"
    / "new_tickets.csv"
)

PREDICTION_OUTPUT_PATH = (
    OUTPUT_ROOT
    / "predictions.csv"
)

PREDICTION_SUMMARY_PATH = (
    PREDICTION_REPORT_ROOT
    / "inference_summary.txt"
)


# ============================================================
# TEXT FEATURE CONFIGURATION
# FEATURE_ALIGNMENT_PATCH_V1

URGENCY_KEYWORDS = [
    "urgent", "urgently", "immediately", "emergency",
    "critical", "crashing", "crash", "down", "outage",
    "blocked", "blocking", "cannot", "can't", "unable",
    "failed", "failure", "broken", "stuck", "asap",
    "deadline", "incident",
]

TECHNICAL_KEYWORDS = [
    "server", "database", "api", "network", "system",
    "software", "hardware", "application", "error", "bug",
    "code", "configuration", "config", "deployment",
    "integration", "backend", "frontend", "cloud",
    "security", "firewall",
]

ACCESS_KEYWORDS = [
    "login", "log in", "sign in", "password", "account",
    "access", "permission", "authentication",
    "authorization", "locked", "unlock", "credential",
    "user", "profile", "reset",
]

PAYMENT_KEYWORDS = [
    "payment", "pay", "billing", "invoice", "refund",
    "charge", "charged", "transaction", "subscription",
    "credit card", "debit card", "money", "pricing", "cost",
]

DATA_KEYWORDS = [
    "data", "dataset", "file", "document", "upload",
    "download", "backup", "storage", "record", "report",
    "export", "import", "spreadsheet", "csv", "information",
]


# UTILITIES
# ============================================================

def section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def create_directories():

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    PREDICTION_REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )


def make_keyword_pattern(keywords):
    if not keywords:
        return None

    escaped_keywords = [
        re.escape(keyword)
        for keyword in keywords
    ]

    return "(" + "|".join(escaped_keywords) + ")"


def count_keyword_matches(text, keywords):

    if not keywords:
        return 0

    normalized_text = str(text)

    pattern = make_keyword_pattern(keywords)

    # Match training behavior using PyArrow's regex engine.
    text_array = pa.array(
        [normalized_text],
        type=pa.string(),
    )

    result = pc.count_substring_regex(
        text_array,
        pattern,
        ignore_case=True,
    )

    return int(
        result.to_numpy(
            zero_copy_only=False
        )[0]
    )


def keyword_present(text, keywords):

    return int(
        count_keyword_matches(
            text,
            keywords,
        ) > 0
    )


# LOAD LATEST MODEL FROM REGISTRY
# ============================================================

def load_registered_model():

    section(
        "LOADING REGISTERED MODEL"
    )

    if not LATEST_MODEL_POINTER.exists():

        raise FileNotFoundError(
            "Latest model pointer not found.\n"
            "Run Module 22 first."
        )

    with open(
        LATEST_MODEL_POINTER,
        "r",
        encoding="utf-8"
    ) as file:

        latest_information = json.load(
            file
        )

    model_version = (
        latest_information.get(
            "latest_version"
        )
    )

    artifact_path = (
        latest_information.get(
            "artifact_path"
        )
    )

    if not artifact_path:

        raise ValueError(
            "Model artifact path missing "
            "from latest.json."
        )

    model_path = Path(
        artifact_path
    )

    # Fallback to the version folder if the
    # stored artifact path is unavailable.
    if not model_path.exists():

        model_path = (
            REGISTRY_ROOT
            / model_version
            / "model.joblib"
        )

    if not model_path.exists():

        raise FileNotFoundError(
            f"Registered model not found:\n"
            f"{model_path}"
        )

    model = joblib.load(
        model_path
    )

    print(
        "[SUCCESS] Registered model loaded."
    )

    print(
        f"[INFO] Model version: {model_version}"
    )

    print(
        f"[INFO] Model type: "
        f"{type(model).__name__}"
    )

    print(
        f"[INFO] Model path: {model_path}"
    )

    return (
        model,
        model_version,
        model_path
    )


# ============================================================
# LOAD PREPROCESSOR
# ============================================================

def load_preprocessor():

    section(
        "LOADING PREPROCESSOR"
    )

    if not PREPROCESSOR_PATH.exists():

        raise FileNotFoundError(
            f"Preprocessor not found:\n"
            f"{PREPROCESSOR_PATH}\n"
            "Check Module 16."
        )

    preprocessor = joblib.load(
        PREPROCESSOR_PATH
    )

    print(
        "[SUCCESS] Preprocessor loaded."
    )

    print(
        f"[INFO] Preprocessor type: "
        f"{type(preprocessor).__name__}"
    )

    return preprocessor


# ============================================================
# LOAD LABEL ENCODER
# ============================================================

def load_label_encoder():

    section(
        "LOADING PRIORITY LABEL ENCODER"
    )

    if not LABEL_ENCODER_PATH.exists():

        raise FileNotFoundError(
            f"Label encoder not found:\n"
            f"{LABEL_ENCODER_PATH}"
        )

    label_encoder = joblib.load(
        LABEL_ENCODER_PATH
    )

    print(
        "[SUCCESS] Priority label encoder loaded."
    )

    if hasattr(
        label_encoder,
        "classes_"
    ):

        print(
            f"[INFO] Classes: "
            f"{label_encoder.classes_}"
        )

    return label_encoder


# ============================================================
# LOAD FEATURE NAMES
# ============================================================

def load_feature_names():

    section(
        "LOADING FEATURE NAMES"
    )

    if not FEATURE_NAMES_PATH.exists():

        raise FileNotFoundError(
            f"Feature names file not found:\n"
            f"{FEATURE_NAMES_PATH}"
        )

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

        if selected_column is None:

            selected_column = (
                feature_df.columns[0]
            )

        feature_names = (
            feature_df[
                selected_column
            ]
            .astype(str)
            .tolist()
        )

    print(
        f"[SUCCESS] Feature names loaded: "
        f"{len(feature_names)}"
    )

    return feature_names


# ============================================================
# FEATURE ENGINEERING FOR NEW TICKETS
# ============================================================

def extract_ticket_features(ticket):

    # Training normalizes whitespace before feature extraction.
    description = str(
        ticket.get(
            "ticket_text",
            ticket.get("description", ""),
        ) or ""
    )

    description = re.sub(
        r"\s+",
        " ",
        description,
    ).strip()

    words = re.findall(
        r"\b\w+\b",
        description,
    )

    word_count = len(words)

    # Text features aligned with training.
    character_count = len(description)

    uppercase_count = len(
        re.findall(
            r"[A-Z]",
            description,
        )
    )

    digit_count = len(
        re.findall(
            r"\d",
            description,
        )
    )

    punctuation_count = len(
        re.findall(
            r"[^\w\s]",
            description,
        )
    )

    exclamation_count = description.count("!")

    question_count = description.count("?")

    average_word_length = (
        len(
            re.sub(
                r"\s",
                "",
                description,
            )
        ) / word_count
        if word_count
        else 0.0
    )

    # Keyword features: use the exact training keyword arrays.
    urgent_count = count_keyword_matches(
        description,
        URGENCY_KEYWORDS,
    )

    technical_count = count_keyword_matches(
        description,
        TECHNICAL_KEYWORDS,
    )

    access_count = count_keyword_matches(
        description,
        ACCESS_KEYWORDS,
    )

    payment_count = count_keyword_matches(
        description,
        PAYMENT_KEYWORDS,
    )

    data_count = count_keyword_matches(
        description,
        DATA_KEYWORDS,
    )

    # Training converts timestamps to UTC.
    created_at = ticket.get("created_at")

    timestamp = pd.to_datetime(
        created_at,
        errors="coerce",
        utc=True,
    )

    if pd.isna(timestamp):

        created_hour = -1
        created_day_of_week = -1
        created_day_of_month = -1
        created_month = -1
        created_year = -1

        is_morning = 0
        is_afternoon = 0
        is_evening = 0
        is_night = 0
        is_weekend = 0

    else:

        created_hour = int(timestamp.hour)
        created_day_of_week = int(timestamp.dayofweek)
        created_day_of_month = int(timestamp.day)
        created_month = int(timestamp.month)
        created_year = int(timestamp.year)

        is_morning = int(
            6 <= created_hour < 12
        )

        is_afternoon = int(
            12 <= created_hour < 18
        )

        is_evening = int(
            18 <= created_hour < 22
        )

        is_night = int(
            created_hour >= 22 or created_hour < 6
        )

        is_weekend = int(
            created_day_of_week >= 5
        )

    # Return selected model features only.
    # The order is enforced later by feature_names.
    features = {

        "text_question_count": question_count,

        "text_average_word_length": (
            average_word_length
        ),

        "text_character_count": (
            character_count
        ),

        "numeric_customer_tenure_months": (
            ticket.get(
                "customer_tenure_months",
                np.nan,
            )
        ),

        "numeric_customer_age": (
            ticket.get(
                "customer_age",
                np.nan,
            )
        ),

        "created_day_of_month": (
            created_day_of_month
        ),

        "created_hour": (
            created_hour
        ),

        "created_month": (
            created_month
        ),

        "text_uppercase_character_count": (
            uppercase_count
        ),

        "text_word_count": (
            word_count
        ),

        "numeric_previous_tickets": (
            ticket.get(
                "previous_tickets",
                np.nan,
            )
        ),

        "created_day_of_week": (
            created_day_of_week
        ),

        "text_punctuation_count": (
            punctuation_count
        ),

        "access_keyword_count": (
            access_count
        ),

        "data_keyword_count": (
            data_count
        ),

        "created_year": (
            created_year
        ),

        "payment_keyword_count": (
            payment_count
        ),

        "data_keyword_present": (
            int(data_count > 0)
        ),

        "payment_keyword_present": (
            int(payment_count > 0)
        ),

        "access_keyword_present": (
            int(access_count > 0)
        ),

        "created_is_afternoon": (
            is_afternoon
        ),

        "urgent_keyword_count": (
            urgent_count
        ),

        "created_is_morning": (
            is_morning
        ),

        "technical_keyword_count": (
            technical_count
        ),

        "technical_keyword_present": (
            int(technical_count > 0)
        ),

        "urgent_keyword_present": (
            int(urgent_count > 0)
        ),

        "text_digit_count": (
            digit_count
        ),

        "created_is_evening": (
            is_evening
        ),

        "created_is_weekend": (
            is_weekend
        ),

        "created_is_night": (
            is_night
        ),
    }

    return features


# PREPARE INPUT DATAFRAME
# ============================================================

def prepare_input_dataframe(
    ticket,
    feature_names
):

    section(
        "PREPARING INPUT FEATURES"
    )

    feature_dictionary = (
        extract_ticket_features(
            ticket
        )
    )

    input_df = pd.DataFrame(
        [feature_dictionary]
    )

    # Add missing expected features
    for feature in feature_names:

        if feature not in input_df.columns:

            input_df[feature] = np.nan

    # Select expected features in the
    # same order as training.
    input_df = input_df[
        feature_names
    ]

    print(
        "[SUCCESS] Input feature dataframe prepared."
    )

    print(
        f"[INFO] Input shape: "
        f"{input_df.shape}"
    )

    print(
        f"[INFO] Expected features: "
        f"{len(feature_names)}"
    )

    return input_df


# ============================================================
# TRANSFORM INPUT
# ============================================================

def transform_input(
    input_df,
    preprocessor
):

    section(
        "TRANSFORMING INPUT DATA"
    )

    transformed_input = (
        preprocessor.transform(
            input_df
        )
    )

    if hasattr(
        transformed_input,
        "shape"
    ):

        print(
            "[SUCCESS] Input transformed."
        )

        print(
            f"[INFO] Transformed shape: "
            f"{transformed_input.shape}"
        )

    return transformed_input


# ============================================================
# PREDICT PRIORITY
# ============================================================

def decode_prediction(
    predicted_value,
    label_encoder
):

    try:

        decoded = (
            label_encoder.inverse_transform(
                [
                    predicted_value
                ]
            )
        )

        return str(
            decoded[0]
        )

    except Exception:

        return str(
            predicted_value
        )


def predict_ticket(
    ticket,
    model,
    preprocessor,
    label_encoder,
    feature_names,
    model_version
):

    section(
        "PREDICTING TICKET PRIORITY"
    )

    ticket_id = ticket.get(
        "ticket_id",
        "NEW_TICKET"
    )

    input_df = (
        prepare_input_dataframe(
            ticket,
            feature_names
        )
    )

    transformed_input = (
        transform_input(
            input_df,
            preprocessor
        )
    )

    # Ensure transformed feature count
    # matches trained model input count.
    expected_count = getattr(
        model,
        "n_features_in_",
        None
    )

    actual_count = (
        transformed_input.shape[1]
    )

    if (
        expected_count is not None
        and actual_count != expected_count
    ):

        raise ValueError(
            "Transformed feature count mismatch!\n"
            f"Model expects: {expected_count}\n"
            f"Preprocessor produced: {actual_count}\n"
            "Check Module 16 feature preparation "
            "and feature_names.csv."
        )

    # Prediction
    predicted_encoded = (
        model.predict(
            transformed_input
        )[0]
    )

    predicted_priority = (
        decode_prediction(
            predicted_encoded,
            label_encoder
        )
    )

    # Probabilities
    probabilities = {}

    confidence = None

    if hasattr(
        model,
        "predict_proba"
    ):

        probability_array = (
            model.predict_proba(
                transformed_input
            )[0]
        )

        model_classes = (
            model.classes_
        )

        for index, class_value in (
            enumerate(model_classes)
        ):

            decoded_class = (
                decode_prediction(
                    class_value,
                    label_encoder
                )
            )

            probabilities[
                decoded_class
            ] = float(
                probability_array[index]
            )

        confidence = float(
            np.max(
                probability_array
            )
        )

    # Timestamp
    prediction_timestamp = (
        datetime.now().isoformat(
            timespec="seconds"
        )
    )

    result = {

        "ticket_id": ticket_id,

        "predicted_priority": (
            predicted_priority
        ),

        "prediction_confidence": (
            confidence
        ),

        "prediction_timestamp": (
            prediction_timestamp
        ),

        "model_version": (
            model_version
        ),

        "probabilities": (
            probabilities
        )
    }

    print(
        "[SUCCESS] Prediction generated."
    )

    print(
        f"[INFO] Ticket ID: {ticket_id}"
    )

    print(
        f"[INFO] Predicted priority: "
        f"{predicted_priority}"
    )

    if confidence is not None:

        print(
            f"[INFO] Confidence: "
            f"{confidence:.4f}"
        )

    print(
        "\n[CLASS PROBABILITIES]"
    )

    for label, probability in (
        probabilities.items()
    ):

        print(
            f"{label}: {probability:.4f}"
        )

    return result


# ============================================================
# LOAD SAMPLE TICKETS
# ============================================================

def load_sample_tickets():

    section(
        "LOADING SAMPLE TICKETS"
    )

    if SAMPLE_INPUT_PATH.exists():

        tickets_df = pd.read_csv(
            SAMPLE_INPUT_PATH
        )

        tickets = (
            tickets_df.to_dict(
                orient="records"
            )
        )

        print(
            f"[SUCCESS] Sample tickets loaded: "
            f"{len(tickets)}"
        )

        return tickets

    # Default sample tickets for first execution
    tickets = [

        {
            "ticket_id": "NEW-1001",

            "ticket_text": (
                "URGENT! I cannot access my account. "
                "The login system is completely down "
                "and I need help immediately."
            ),

            "created_at": (
                datetime.now().isoformat()
            ),

            "customer_type": "Premium",

            "ticket_channel": "Email"
        },

        {
            "ticket_id": "NEW-1002",

            "ticket_text": (
                "I have a question about my invoice "
                "and the payment amount."
            ),

            "created_at": (
                datetime.now().isoformat()
            ),

            "customer_type": "Regular",

            "ticket_channel": "Web"
        },

        {
            "ticket_id": "NEW-1003",

            "ticket_text": (
                "Please help me export a report "
                "from the database."
            ),

            "created_at": (
                datetime.now().isoformat()
            ),

            "customer_type": "Regular",

            "ticket_channel": "Chat"
        }
    ]

    print(
        "[INFO] Using built-in sample tickets."
    )

    print(
        f"[INFO] Sample count: {len(tickets)}"
    )

    return tickets


# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_predictions(
    prediction_results
):

    section(
        "SAVING PREDICTIONS"
    )

    results_df = pd.DataFrame(
        prediction_results
    )

    # Convert probability dictionary into JSON
    results_df[
        "probabilities"
    ] = results_df[
        "probabilities"
    ].apply(
        lambda value: json.dumps(
            value
        )
    )

    results_df.to_csv(
        PREDICTION_OUTPUT_PATH,
        index=False
    )

    print(
        "[SUCCESS] Predictions saved."
    )

    print(
        f"[INFO] File: "
        f"{PREDICTION_OUTPUT_PATH}"
    )

    print(
        f"[INFO] Predictions saved: "
        f"{len(results_df)}"
    )

    return results_df


# ============================================================
# GENERATE INFERENCE SUMMARY
# ============================================================

def generate_inference_summary(
    results_df,
    model_version,
    execution_time
):

    section(
        "GENERATING INFERENCE SUMMARY"
    )

    summary_lines = [

        "=" * 75,

        "MODULE 23 - INFERENCE SUMMARY",

        "=" * 75,

        "",

        f"Model Version: {model_version}",

        f"Total Predictions: {len(results_df)}",

        f"Execution Time: "
        f"{execution_time:.4f} seconds",

        "",

        "PREDICTED PRIORITY DISTRIBUTION",

        "-" * 75
    ]

    distribution = (
        results_df[
            "predicted_priority"
        ]
        .value_counts()
    )

    for label, count in (
        distribution.items()
    ):

        summary_lines.append(
            f"{label}: {count}"
        )

    summary_lines.extend([

        "",

        "PREDICTION RESULTS",

        "-" * 75
    ])

    for _, row in (
        results_df.iterrows()
    ):

        summary_lines.append(
            f"Ticket: {row['ticket_id']}"
        )

        summary_lines.append(
            f"Predicted Priority: "
            f"{row['predicted_priority']}"
        )

        summary_lines.append(
            f"Confidence: "
            f"{row['prediction_confidence']}"
        )

        summary_lines.append(
            ""
        )

    summary_lines.extend([

        "=" * 75,

        "INFERENCE COMPLETED",

        "=" * 75
    ])

    with open(
        PREDICTION_SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(
                summary_lines
            )
        )

    print(
        "[SUCCESS] Inference summary saved."
    )

    print(
        f"[INFO] Summary path: "
        f"{PREDICTION_SUMMARY_PATH}"
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    start_time = time.time()

    section(
        "MODULE 23 - INFERENCE PIPELINE"
    )

    print(
        f"[INFO] Project root: "
        f"{PROJECT_ROOT}"
    )

    create_directories()

    # 1. Load registered model
    (
        model,
        model_version,
        model_path
    ) = load_registered_model()

    # 2. Load preprocessor
    preprocessor = (
        load_preprocessor()
    )

    # 3. Load target encoder
    label_encoder = (
        load_label_encoder()
    )

    # 4. Load feature schema
    feature_names = (
        load_feature_names()
    )

    # 5. Load sample tickets
    tickets = (
        load_sample_tickets()
    )

    # 6. Generate predictions
    prediction_results = []

    for index, ticket in (
        enumerate(tickets, start=1)
    ):

        print(
            f"\n[INFO] Processing ticket "
            f"{index}/{len(tickets)}"
        )

        result = (
            predict_ticket(
                ticket,
                model,
                preprocessor,
                label_encoder,
                feature_names,
                model_version
            )
        )

        prediction_results.append(
            result
        )

    # 7. Save predictions
    results_df = (
        save_predictions(
            prediction_results
        )
    )

    execution_time = (
        time.time() - start_time
    )

    # 8. Generate summary
    generate_inference_summary(
        results_df,
        model_version,
        execution_time
    )

    # 9. Final result
    section(
        "MODULE 23 COMPLETED SUCCESSFULLY"
    )

    print(
        "[SUCCESS] Registered model loaded."
    )

    print(
        f"[SUCCESS] Model version: "
        f"{model_version}"
    )

    print(
        "[SUCCESS] Preprocessing completed."
    )

    print(
        "[SUCCESS] Priority predictions generated."
    )

    print(
        "[SUCCESS] Confidence scores generated."
    )

    print(
        f"[SUCCESS] Tickets processed: "
        f"{len(prediction_results)}"
    )

    print(
        f"[SUCCESS] Execution time: "
        f"{execution_time:.2f} seconds"
    )

    print(
        f"[SUCCESS] Output: "
        f"{PREDICTION_OUTPUT_PATH}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        section(
            "MODULE 23 FAILED"
        )

        print(
            f"[ERROR] {error}"
        )

        raise
