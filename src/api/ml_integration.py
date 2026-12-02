"""
MODULE 32 - ML MODEL INTEGRATION SERVICE

Connects the registered priority ML model from Module 23
to the FastAPI backend.

This module:
- Loads the registered model and preprocessing artifacts
- Reuses the existing Module 23 inference functions
- Predicts ticket priority using the actual ML model
- Returns prediction confidence and class probabilities
- Keeps the model loaded for repeated API requests
"""

from functools import lru_cache
from typing import Any, Dict

# Reuse the existing inference pipeline from Module 23
from src.models.inference_pipeline import (
    load_registered_model,
    load_preprocessor,
    load_label_encoder,
    load_feature_names,
    predict_ticket,
)


class MLModelIntegrationError(Exception):
    """Raised when ML integration fails."""
    pass


class PriorityMLService:

    def __init__(self):
        self.model = None
        self.model_version = None
        self.model_path = None
        self.preprocessor = None
        self.label_encoder = None
        self.feature_names = None
        self.is_loaded = False

    # --------------------------------------------------------
    # LOAD ARTIFACTS
    # --------------------------------------------------------

    def load(self):

        if self.is_loaded:
            return

        print("\n" + "=" * 70)
        print("MODULE 32 - LOADING ML MODEL FOR API")
        print("=" * 70)

        try:

            # Load registered model
            (
                self.model,
                self.model_version,
                self.model_path
            ) = load_registered_model()

            # Load preprocessing pipeline
            self.preprocessor = load_preprocessor()

            # Load priority label encoder
            self.label_encoder = load_label_encoder()

            # Load feature schema
            self.feature_names = load_feature_names()

            # Validate loaded artifacts
            if self.model is None:
                raise ValueError("ML model is None.")

            if self.preprocessor is None:
                raise ValueError("Preprocessor is None.")

            if self.label_encoder is None:
                raise ValueError("Label encoder is None.")

            if not self.feature_names:
                raise ValueError("Feature list is empty.")

            self.is_loaded = True

            print("[SUCCESS] ML service loaded successfully.")
            print(f"[INFO] Model version: {self.model_version}")
            print(f"[INFO] Model type: {type(self.model).__name__}")
            print(f"[INFO] Features: {len(self.feature_names)}")

        except Exception as error:

            self.is_loaded = False

            raise MLModelIntegrationError(
                f"Failed to load ML model integration: {error}"
            ) from error

    # --------------------------------------------------------
    # PREDICT PRIORITY
    # --------------------------------------------------------

    def predict_priority(
        self,
        ticket_id: str,
        ticket_text: str,
        customer_type: str = "Unknown",
        ticket_channel: str = "Unknown",
        created_at: str = None,
        customer_age: Any = None,
        customer_tenure_months: Any = None,
        customer_satisfaction_score: Any = None,
        issue_complexity_score: Any = None,
        previous_tickets: Any = None,
        reopen_count: Any = None,
        paused_hours: Any = None,
        sla_target_hours: Any = None,
    ) -> Dict[str, Any]:

        if not self.is_loaded:
            self.load()

        # Construct the input ticket expected by Module 23
        ticket = {
            "ticket_id": ticket_id,
            "ticket_text": ticket_text,
            "customer_type": customer_type,
            "ticket_channel": ticket_channel,
            "created_at": created_at,
            "customer_age": customer_age,
            "customer_tenure_months": customer_tenure_months,
            "customer_satisfaction_score": customer_satisfaction_score,
            "issue_complexity_score": issue_complexity_score,
            "previous_tickets": previous_tickets,
            "reopen_count": reopen_count,
            "paused_hours": paused_hours,
            "sla_target_hours": sla_target_hours,
        }

        try:

            result = predict_ticket(
                ticket=ticket,
                model=self.model,
                preprocessor=self.preprocessor,
                label_encoder=self.label_encoder,
                feature_names=self.feature_names,
                model_version=self.model_version,
            )

            if not isinstance(result, dict):
                raise TypeError(
                    "Inference pipeline did not return a dictionary."
                )

            predicted_priority = result.get(
                "predicted_priority"
            )

            if not predicted_priority:
                raise ValueError(
                    "Predicted priority is missing from ML result."
                )

            return {
                "ticket_id": ticket_id,
                "predicted_priority": predicted_priority,
                "confidence": result.get(
                    "prediction_confidence"
                ),
                "probabilities": result.get(
                    "probabilities",
                    {}
                ),
                "model_version": result.get(
                    "model_version",
                    self.model_version
                ),
                "prediction_timestamp": result.get(
                    "prediction_timestamp"
                ),
                "prediction_source": "machine_learning",
            }

        except Exception as error:

            raise MLModelIntegrationError(
                f"ML prediction failed for ticket "
                f"{ticket_id}: {error}"
            ) from error


# ------------------------------------------------------------
# SINGLETON SERVICE
# ------------------------------------------------------------

@lru_cache(maxsize=1)
def get_ml_service() -> PriorityMLService:

    return PriorityMLService()


# ------------------------------------------------------------
# TEST / INITIALIZE SERVICE
# ------------------------------------------------------------

def initialize_ml_service():

    service = get_ml_service()
    service.load()

    return service


if __name__ == "__main__":

    print("\nTesting Module 32 ML integration...")

    service = initialize_ml_service()

    test_result = service.predict_priority(
        ticket_id="M32-TEST-001",
        ticket_text=(
            "The application is experiencing a serious error "
            "and users cannot access the system."
        ),
        customer_type="Premium",
        ticket_channel="Email",
    )

    print("\nML PREDICTION RESULT")
    print("-" * 70)

    for key, value in test_result.items():
        print(f"{key}: {value}")

    print("\nMODULE 32 ML SERVICE TEST COMPLETED")