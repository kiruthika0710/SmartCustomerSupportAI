"""
MODULE 29
HUMAN-IN-THE-LOOP FEEDBACK & CORRECTIVE LEARNING SYSTEM

Features:
1. Load predicted support tickets
2. Simulate human ticket reviews
3. Approve predictions
4. Correct predicted priorities
5. Reject predictions
6. Store feedback records
7. Generate approved training data
8. Analyze feedback and correction rates
9. Generate CSV and TXT reports

NOTE:
This module currently uses simulated human feedback.
It is a demonstration module, not a production feedback interface.
"""

from pathlib import Path
from datetime import datetime
import uuid

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_DIR = PROJECT_ROOT / "data" / "samples"

FEEDBACK_DIR = PROJECT_ROOT / "data" / "feedback"

REPORT_DIR = PROJECT_ROOT / "reports" / "human_feedback"

INPUT_FILE = SAMPLE_DIR / "feedback_tickets.csv"

FEEDBACK_FILE = FEEDBACK_DIR / "feedback_records.csv"

TRAINING_DATA_FILE = (
    FEEDBACK_DIR / "approved_feedback_training_data.csv"
)

ANALYSIS_FILE = (
    REPORT_DIR / "feedback_analysis.csv"
)

SUMMARY_FILE = (
    REPORT_DIR / "feedback_summary.txt"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

VALID_PRIORITIES = [
    "Low",
    "Medium",
    "High",
    "Urgent",
]

VALID_REVIEW_STATUSES = [
    "Approved",
    "Corrected",
    "Rejected",
]


# ============================================================
# 3. SAMPLE TICKET DATA
# ============================================================

SAMPLE_TICKETS = [
    {
        "ticket_id": "FB-4001",
        "ticket_text": "Server is completely down for all customers",
        "predicted_priority": "High",
        "predicted_team": "Technical Support",
        "prediction_confidence": 0.87,
    },
    {
        "ticket_id": "FB-4002",
        "ticket_text": "Payment failed but money was deducted",
        "predicted_priority": "Medium",
        "predicted_team": "Billing & Payments",
        "prediction_confidence": 0.72,
    },
    {
        "ticket_id": "FB-4003",
        "ticket_text": "Cannot reset password and login",
        "predicted_priority": "Low",
        "predicted_team": "Account & Access",
        "prediction_confidence": 0.91,
    },
    {
        "ticket_id": "FB-4004",
        "ticket_text": "Dashboard analytics are incorrect",
        "predicted_priority": "Medium",
        "predicted_team": "Data & Reporting",
        "prediction_confidence": 0.68,
    },
    {
        "ticket_id": "FB-4005",
        "ticket_text": "Request for subscription information",
        "predicted_priority": "Low",
        "predicted_team": "General Support",
        "prediction_confidence": 0.95,
    },
    {
        "ticket_id": "FB-4006",
        "ticket_text": "Security breach affecting enterprise customers",
        "predicted_priority": "High",
        "predicted_team": "Technical Support",
        "prediction_confidence": 0.81,
    },
    {
        "ticket_id": "FB-4007",
        "ticket_text": "Refund has not arrived",
        "predicted_priority": "Medium",
        "predicted_team": "Billing & Payments",
        "prediction_confidence": 0.76,
    },
    {
        "ticket_id": "FB-4008",
        "ticket_text": "Application crashes after update",
        "predicted_priority": "High",
        "predicted_team": "Technical Support",
        "prediction_confidence": 0.89,
    },
]


# ============================================================
# 4. HUMAN FEEDBACK ENGINE
# ============================================================

class HumanFeedbackEngine:

    def __init__(self):

        print("=" * 75)
        print("MODULE 29 - HUMAN-IN-THE-LOOP FEEDBACK SYSTEM")
        print("=" * 75)

        self.feedback_records = []

        self.feedback_dir = FEEDBACK_DIR

        self.report_dir = REPORT_DIR

        # Create required directories
        self.feedback_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.report_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.sample_dir = SAMPLE_DIR

        self.sample_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # ========================================================
    # 5. LOAD TICKETS
    # ========================================================

    def load_tickets(self):

        print("\nLOADING TICKETS")
        print("-" * 75)

        if INPUT_FILE.exists():

            dataframe = pd.read_csv(
                INPUT_FILE
            )

            print(
                f"Existing ticket dataset loaded: "
                f"{INPUT_FILE}"
            )

        else:

            dataframe = pd.DataFrame(
                SAMPLE_TICKETS
            )

            dataframe.to_csv(
                INPUT_FILE,
                index=False
            )

            print(
                f"Sample ticket dataset created: "
                f"{INPUT_FILE}"
            )

        required_columns = [
            "ticket_id",
            "ticket_text",
            "predicted_priority",
            "predicted_team",
            "prediction_confidence",
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in dataframe.columns
        ]

        if missing_columns:

            raise ValueError(
                "Missing required columns in ticket dataset: "
                + ", ".join(missing_columns)
            )

        # Remove rows with missing ticket IDs
        dataframe = dataframe.dropna(
            subset=["ticket_id"]
        )

        dataframe["ticket_id"] = (
            dataframe["ticket_id"]
            .astype(str)
        )

        print(
            f"Tickets loaded: {len(dataframe)}"
        )

        return dataframe

    # ========================================================
    # 6. PRIORITY NORMALIZATION
    # ========================================================

    @staticmethod
    def normalize_priority(priority):

        if pd.isna(priority):

            return None

        priority = (
            str(priority)
            .strip()
            .title()
        )

        if priority in VALID_PRIORITIES:

            return priority

        return None

    # ========================================================
    # 7. REVIEW A TICKET
    # ========================================================

    def review_ticket(
        self,
        ticket,
        reviewer,
        review_status,
        corrected_priority=None,
        comments=""
    ):

        review_status = (
            str(review_status)
            .strip()
            .title()
        )

        if review_status not in VALID_REVIEW_STATUSES:

            raise ValueError(
                f"Invalid review status: {review_status}"
            )

        predicted_priority = (
            self.normalize_priority(
                ticket.get(
                    "predicted_priority"
                )
            )
        )

        if predicted_priority is None:

            raise ValueError(
                f"Invalid predicted priority for ticket "
                f"{ticket.get('ticket_id')}"
            )

        corrected_priority = (
            self.normalize_priority(
                corrected_priority
            )
        )

        # ----------------------------------------------------
        # APPROVED
        # ----------------------------------------------------

        if review_status == "Approved":

            # Human accepts the original prediction
            corrected_priority = (
                predicted_priority
            )

        # ----------------------------------------------------
        # CORRECTED
        # ----------------------------------------------------

        elif review_status == "Corrected":

            if corrected_priority is None:

                raise ValueError(
                    "Corrected status requires a valid "
                    "corrected priority."
                )

        # ----------------------------------------------------
        # REJECTED
        # ----------------------------------------------------

        elif review_status == "Rejected":

            # Rejected feedback cannot be used as training data
            corrected_priority = None

        # ----------------------------------------------------
        # DETERMINE CORRECTION
        # ----------------------------------------------------

        is_corrected = (
            corrected_priority is not None
            and corrected_priority
            != predicted_priority
        )

        # ----------------------------------------------------
        # CREATE FEEDBACK RECORD
        # ----------------------------------------------------

        feedback = {

            "feedback_id": str(
                uuid.uuid4()
            ),

            "ticket_id": ticket.get(
                "ticket_id",
                "UNKNOWN"
            ),

            "ticket_text": ticket.get(
                "ticket_text",
                ""
            ),

            "predicted_priority": (
                predicted_priority
            ),

            "corrected_priority": (
                corrected_priority
            ),

            "predicted_team": ticket.get(
                "predicted_team",
                "Unknown"
            ),

            "prediction_confidence": ticket.get(
                "prediction_confidence"
            ),

            "review_status": (
                review_status
            ),

            "is_corrected": (
                is_corrected
            ),

            "reviewer": reviewer,

            "review_comments": comments,

            "reviewed_at": datetime.now().isoformat(),

            "training_eligible": (
                review_status
                in [
                    "Approved",
                    "Corrected",
                ]
            ),
        }

        self.feedback_records.append(
            feedback
        )

        return feedback

    # ========================================================
    # 8. SIMULATE HUMAN REVIEWS
    # ========================================================

    def simulate_reviews(
        self,
        dataframe
    ):

        print("\nSIMULATING HUMAN REVIEWS")
        print("-" * 75)

        reviewers = [
            "Agent_001",
            "Agent_002",
            "Supervisor_001",
        ]

        # Demo reviewer decisions
        corrections = {

            "FB-4001": {
                "status": "Corrected",
                "priority": "Urgent",
                "comment": (
                    "Complete production outage. "
                    "Escalate immediately."
                ),
            },

            "FB-4002": {
                "status": "Corrected",
                "priority": "High",
                "comment": (
                    "Payment deducted despite transaction failure."
                ),
            },

            "FB-4003": {
                "status": "Approved",
                "priority": None,
                "comment": (
                    "Prediction is appropriate."
                ),
            },

            "FB-4004": {
                "status": "Approved",
                "priority": None,
                "comment": (
                    "Classification accepted."
                ),
            },

            "FB-4005": {
                "status": "Approved",
                "priority": None,
                "comment": (
                    "Low-priority informational request."
                ),
            },

            "FB-4006": {
                "status": "Corrected",
                "priority": "Urgent",
                "comment": (
                    "Security incident requires immediate attention."
                ),
            },

            "FB-4007": {
                "status": "Corrected",
                "priority": "High",
                "comment": (
                    "Delayed refund is impacting the customer."
                ),
            },

            "FB-4008": {
                "status": "Approved",
                "priority": None,
                "comment": (
                    "High priority is appropriate."
                ),
            },
        }

        for index, (_, ticket) in enumerate(
            dataframe.iterrows()
        ):

            ticket_dict = (
                ticket.to_dict()
            )

            ticket_id = str(
                ticket_dict["ticket_id"]
            )

            # Find simulated review decision
            correction = (
                corrections.get(
                    ticket_id,
                    {
                        "status": "Approved",
                        "priority": None,
                        "comment": (
                            "Approved by reviewer."
                        ),
                    }
                )
            )

            reviewer = (
                reviewers[
                    index
                    % len(reviewers)
                ]
            )

            self.review_ticket(
                ticket=ticket_dict,
                reviewer=reviewer,
                review_status=correction[
                    "status"
                ],
                corrected_priority=correction[
                    "priority"
                ],
                comments=correction[
                    "comment"
                ],
            )

            print(
                f"Reviewed {ticket_id}: "
                f"{correction['status']}"
            )

        print(
            f"\nReviews completed: "
            f"{len(self.feedback_records)}"
        )

    # ========================================================
    # 9. SAVE FEEDBACK RECORDS
    # ========================================================

    def save_feedback(self):

        feedback_df = pd.DataFrame(
            self.feedback_records
        )

        # ----------------------------------------------------
        # DEMO MODE:
        # Overwrite feedback file to prevent duplicate records
        # when the script is rerun.
        # ----------------------------------------------------

        feedback_df.to_csv(
            FEEDBACK_FILE,
            index=False
        )

        print(
            f"\nFeedback saved: {FEEDBACK_FILE}"
        )

        print(
            f"Feedback records saved: "
            f"{len(feedback_df)}"
        )

        return feedback_df

    # ========================================================
    # 10. BUILD APPROVED TRAINING DATA
    # ========================================================

    @staticmethod
    def build_training_data(
        feedback_df
    ):

        if feedback_df.empty:

            return pd.DataFrame(
                columns=[
                    "ticket_id",
                    "ticket_text",
                    "priority",
                ]
            )

        # Select only training-eligible records
        training_df = (
            feedback_df[
                feedback_df[
                    "training_eligible"
                ] == True
            ]
            .copy()
        )

        # Remove invalid or missing values
        training_df = (
            training_df.dropna(
                subset=[
                    "ticket_text",
                    "corrected_priority",
                ]
            )
        )

        # Select training columns
        training_df = training_df[
            [
                "ticket_id",
                "ticket_text",
                "corrected_priority",
            ]
        ]

        # Rename target column
        training_df = (
            training_df.rename(
                columns={
                    "corrected_priority": "priority"
                }
            )
        )

        # Remove duplicate ticket IDs
        training_df = (
            training_df.drop_duplicates(
                subset=["ticket_id"],
                keep="last"
            )
        )

        training_df = (
            training_df.reset_index(
                drop=True
            )
        )

        return training_df

    # ========================================================
    # 11. FEEDBACK ANALYSIS
    # ========================================================

    @staticmethod
    def generate_analysis(
        feedback_df
    ):

        if feedback_df.empty:

            return pd.DataFrame(
                columns=[
                    "metric",
                    "value",
                ]
            )

        total = len(
            feedback_df
        )

        status_distribution = (
            feedback_df[
                "review_status"
            ]
            .value_counts()
        )

        correction_count = int(
            feedback_df[
                "is_corrected"
            ]
            .sum()
        )

        correction_rate = (
            correction_count
            / max(total, 1)
            * 100
        )

        average_confidence = (
            pd.to_numeric(
                feedback_df[
                    "prediction_confidence"
                ],
                errors="coerce"
            )
            .mean()
        )

        training_eligible_count = int(
            feedback_df[
                "training_eligible"
            ]
            .sum()
        )

        analysis = pd.DataFrame(
            [
                {
                    "metric": "Total reviewed tickets",
                    "value": total,
                },

                {
                    "metric": "Corrected predictions",
                    "value": correction_count,
                },

                {
                    "metric": "Correction rate percentage",
                    "value": round(
                        correction_rate,
                        2
                    ),
                },

                {
                    "metric": "Average prediction confidence",
                    "value": round(
                        float(average_confidence),
                        4
                    )
                    if pd.notna(average_confidence)
                    else 0,
                },

                {
                    "metric": "Approved tickets",
                    "value": int(
                        status_distribution.get(
                            "Approved",
                            0
                        )
                    ),
                },

                {
                    "metric": "Corrected tickets",
                    "value": int(
                        status_distribution.get(
                            "Corrected",
                            0
                        )
                    ),
                },

                {
                    "metric": "Rejected tickets",
                    "value": int(
                        status_distribution.get(
                            "Rejected",
                            0
                        )
                    ),
                },

                {
                    "metric": "Training eligible records",
                    "value": training_eligible_count,
                },
            ]
        )

        return analysis

    # ========================================================
    # 12. SAVE REPORTS
    # ========================================================

    def save_reports(
        self,
        feedback_df,
        training_df,
        analysis
    ):

        self.report_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # ----------------------------------------------------
        # SAVE ANALYSIS CSV
        # ----------------------------------------------------

        analysis.to_csv(
            ANALYSIS_FILE,
            index=False
        )

        # ----------------------------------------------------
        # SAVE TRAINING DATA
        # ----------------------------------------------------

        training_df.to_csv(
            TRAINING_DATA_FILE,
            index=False
        )

        # ----------------------------------------------------
        # SAVE SUMMARY REPORT
        # ----------------------------------------------------

        with open(
            SUMMARY_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                "HUMAN-IN-THE-LOOP FEEDBACK REPORT\n"
            )

            file.write(
                "=" * 75
                + "\n\n"
            )

            file.write(
                f"Generated at: {datetime.now()}\n"
            )

            file.write(
                f"Total feedback records: "
                f"{len(feedback_df)}\n"
            )

            file.write(
                f"Training eligible records: "
                f"{len(training_df)}\n\n"
            )

            # Review status
            file.write(
                "FEEDBACK STATUS DISTRIBUTION\n"
            )

            file.write(
                "-" * 75
                + "\n"
            )

            if not feedback_df.empty:

                status_counts = (
                    feedback_df[
                        "review_status"
                    ]
                    .value_counts()
                )

                for status, count in (
                    status_counts.items()
                ):

                    file.write(
                        f"{status}: {count}\n"
                    )

            file.write(
                "\n"
            )

            # Analysis statistics
            file.write(
                "FEEDBACK ANALYSIS\n"
            )

            file.write(
                "-" * 75
                + "\n"
            )

            for _, row in (
                analysis.iterrows()
            ):

                file.write(
                    f"{row['metric']}: "
                    f"{row['value']}\n"
                )

            file.write(
                "\n"
            )

            # Training data details
            file.write(
                "TRAINING DATA INFORMATION\n"
            )

            file.write(
                "-" * 75
                + "\n"
            )

            file.write(
                f"Training dataset records: "
                f"{len(training_df)}\n"
            )

            if not training_df.empty:

                file.write(
                    "Priority distribution:\n"
                )

                priority_counts = (
                    training_df[
                        "priority"
                    ]
                    .value_counts()
                )

                for priority, count in (
                    priority_counts.items()
                ):

                    file.write(
                        f"  {priority}: {count}\n"
                    )

            file.write(
                "\n"
            )

            file.write(
                "NOTE: Reviewer decisions are simulated for "
                "demonstration. Production deployment requires "
                "authenticated reviewers, validation, "
                "permissions, and secure audit logging.\n"
            )

        print(
            "\nREPORTS SAVED"
        )

        print(
            "-" * 75
        )

        print(
            f"Feedback records: {FEEDBACK_FILE}"
        )

        print(
            f"Training dataset: {TRAINING_DATA_FILE}"
        )

        print(
            f"Analysis report: {ANALYSIS_FILE}"
        )

        print(
            f"Summary report: {SUMMARY_FILE}"
        )

    # ========================================================
    # 13. DISPLAY FEEDBACK
    # ========================================================

    @staticmethod
    def display_feedback(
        feedback_df
    ):

        print(
            "\nFEEDBACK RECORDS"
        )

        print(
            "=" * 75
        )

        if feedback_df.empty:

            print(
                "No feedback records found."
            )

            return

        display_columns = [
            "ticket_id",
            "predicted_priority",
            "corrected_priority",
            "review_status",
            "is_corrected",
            "reviewer",
        ]

        print(
            feedback_df[
                display_columns
            ].to_string(
                index=False
            )
        )

    # ========================================================
    # 14. DISPLAY ANALYSIS
    # ========================================================

    @staticmethod
    def display_analysis(
        analysis
    ):

        print(
            "\nFEEDBACK ANALYSIS"
        )

        print(
            "=" * 75
        )

        if analysis.empty:

            print(
                "No analysis data available."
            )

            return

        print(
            analysis.to_string(
                index=False
            )
        )

    # ========================================================
    # 15. MAIN EXECUTION
    # ========================================================

    def run(self):

        # Load sample tickets
        dataframe = (
            self.load_tickets()
        )

        # Simulate human reviews
        self.simulate_reviews(
            dataframe
        )

        # Save feedback
        feedback_df = (
            self.save_feedback()
        )

        # Build corrected training dataset
        training_df = (
            self.build_training_data(
                feedback_df
            )
        )

        # Analyze feedback
        analysis = (
            self.generate_analysis(
                feedback_df
            )
        )

        # Display feedback
        self.display_feedback(
            feedback_df
        )

        # Display analysis
        self.display_analysis(
            analysis
        )

        # Save output files
        self.save_reports(
            feedback_df,
            training_df,
            analysis
        )

        # ----------------------------------------------------
        # FINAL STATUS
        # ----------------------------------------------------

        print("\n")

        print(
            "=" * 75
        )

        print(
            "MODULE 29 FINISHED SUCCESSFULLY"
        )

        print(
            "=" * 75
        )

        print(
            f"Tickets reviewed: "
            f"{len(feedback_df)}"
        )

        print(
            f"Corrected predictions: "
            f"{int(feedback_df['is_corrected'].sum())}"
        )

        print(
            f"Training records generated: "
            f"{len(training_df)}"
        )

        print(
            f"Feedback records saved to: "
            f"{FEEDBACK_FILE}"
        )

        print(
            f"Training dataset saved to: "
            f"{TRAINING_DATA_FILE}"
        )


# ============================================================
# 16. MAIN ENTRY POINT
# ============================================================

def main():

    engine = HumanFeedbackEngine()

    engine.run()


if __name__ == "__main__":

    main()