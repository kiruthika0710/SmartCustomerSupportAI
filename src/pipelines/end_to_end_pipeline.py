"""
MODULE 26
END-TO-END SMART CUSTOMER SUPPORT PREDICTION PIPELINE

Integrates:
1. Priority prediction
2. SLA risk analysis
3. Team routing
4. Confidence scoring
5. Unified reports

Priority prediction uses the registered ML model.
SLA risk and team routing are rule-based components.
"""

from pathlib import Path
from datetime import datetime
import sys
import traceback
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_DIR = PROJECT_ROOT / "data" / "samples"
PREDICTION_DIR = PROJECT_ROOT / "data" / "predictions"
REPORT_DIR = PROJECT_ROOT / "reports" / "end_to_end"

INPUT_FILE = SAMPLE_DIR / "end_to_end_tickets.csv"

OUTPUT_FILE = (
    PREDICTION_DIR / "end_to_end_predictions.csv"
)

SUMMARY_FILE = (
    REPORT_DIR / "end_to_end_summary.txt"
)

DETAIL_FILE = (
    REPORT_DIR / "end_to_end_analysis.csv"
)

# Earlier project module paths
INFERENCE_MODULE = (
    PROJECT_ROOT
    / "src"
    / "models"
    / "inference_pipeline.py"
)

SLA_MODULE = (
    PROJECT_ROOT
    / "src"
    / "models"
    / "sla_risk_engine.py"
)

ROUTING_MODULE = (
    PROJECT_ROOT
    / "src"
    / "models"
    / "team_routing_engine.py"
)


# ============================================================
# SAMPLE INPUT DATA
# ============================================================

SAMPLE_TICKETS = [
    {
        "ticket_id": "E2E-3001",
        "ticket_text": (
            "Production API server crashed. "
            "All customers cannot access the application."
        ),
        "priority": "Urgent",
        "customer_type": "Enterprise",
        "sla_target_hours": 4,
        "elapsed_hours": 3.7,
        "paused_hours": 0,
        "team_workload": 95,
        "reopen_count": 2,
        "issue_complexity_score": 9,
        "sla_risk_level": "Critical",
    },
    {
        "ticket_id": "E2E-3002",
        "ticket_text": (
            "Payment failed and the transaction amount "
            "was deducted from my account."
        ),
        "priority": "High",
        "customer_type": "Premium",
        "sla_target_hours": 12,
        "elapsed_hours": 7,
        "paused_hours": 0,
        "team_workload": 70,
        "reopen_count": 1,
        "issue_complexity_score": 6,
        "sla_risk_level": "High",
    },
    {
        "ticket_id": "E2E-3003",
        "ticket_text": (
            "Unable to login because my account "
            "password is locked."
        ),
        "priority": "Medium",
        "customer_type": "Standard",
        "sla_target_hours": 24,
        "elapsed_hours": 5,
        "paused_hours": 0,
        "team_workload": 35,
        "reopen_count": 0,
        "issue_complexity_score": 3,
        "sla_risk_level": "Low",
    },
    {
        "ticket_id": "E2E-3004",
        "ticket_text": (
            "Dashboard report is displaying incorrect "
            "data and analytics."
        ),
        "priority": "High",
        "customer_type": "Standard",
        "sla_target_hours": 12,
        "elapsed_hours": 8,
        "paused_hours": 0,
        "team_workload": 65,
        "reopen_count": 1,
        "issue_complexity_score": 7,
        "sla_risk_level": "High",
    },
    {
        "ticket_id": "E2E-3005",
        "ticket_text": (
            "I need information about subscription "
            "plans and available features."
        ),
        "priority": "Low",
        "customer_type": "Standard",
        "sla_target_hours": 72,
        "elapsed_hours": 10,
        "paused_hours": 0,
        "team_workload": 20,
        "reopen_count": 0,
        "issue_complexity_score": 2,
        "sla_risk_level": "Low",
    },
    {
        "ticket_id": "E2E-3006",
        "ticket_text": (
            "Security vulnerability and unauthorized "
            "access to enterprise account."
        ),
        "priority": "Urgent",
        "customer_type": "Enterprise",
        "sla_target_hours": 4,
        "elapsed_hours": 3.2,
        "paused_hours": 0,
        "team_workload": 90,
        "reopen_count": 3,
        "issue_complexity_score": 10,
        "sla_risk_level": "Critical",
    },
    {
        "ticket_id": "E2E-3007",
        "ticket_text": (
            "Application connection to database "
            "is failing with timeout errors."
        ),
        "priority": "Medium",
        "customer_type": "Standard",
        "sla_target_hours": 24,
        "elapsed_hours": 9,
        "paused_hours": 1,
        "team_workload": 45,
        "reopen_count": 0,
        "issue_complexity_score": 5,
        "sla_risk_level": "Medium",
    },
    {
        "ticket_id": "E2E-3008",
        "ticket_text": (
            "My refund has not been processed "
            "after the purchase."
        ),
        "priority": "High",
        "customer_type": "Premium",
        "sla_target_hours": 12,
        "elapsed_hours": 8.5,
        "paused_hours": 0,
        "team_workload": 80,
        "reopen_count": 2,
        "issue_complexity_score": 8,
        "sla_risk_level": "High",
    },
    {
        "ticket_id": "E2E-3009",
        "ticket_text": (
            "Please help me understand how "
            "to use the support application."
        ),
        "priority": "Low",
        "customer_type": "Standard",
        "sla_target_hours": 72,
        "elapsed_hours": 8,
        "paused_hours": 0,
        "team_workload": 25,
        "reopen_count": 0,
        "issue_complexity_score": 2,
        "sla_risk_level": "Low",
    },
    {
        "ticket_id": "E2E-3010",
        "ticket_text": (
            "Unable to export analytics data "
            "to CSV report."
        ),
        "priority": "Medium",
        "customer_type": "Standard",
        "sla_target_hours": 24,
        "elapsed_hours": 7,
        "paused_hours": 0,
        "team_workload": 40,
        "reopen_count": 0,
        "issue_complexity_score": 4,
        "sla_risk_level": "Low",
    },
]


# ============================================================
# END-TO-END PIPELINE
# ============================================================

class EndToEndPipeline:

    def __init__(self):

        print("=" * 75)
        print("END-TO-END PREDICTION PIPELINE")
        print("=" * 75)

        self.priority_engine = None
        self.sla_engine = None
        self.routing_engine = None

        self.component_status = {}

        self.load_components()

    # --------------------------------------------------------
    # LOAD MODULES
    # --------------------------------------------------------

    def load_components(self):

        print("\nLOADING PIPELINE COMPONENTS")

        # ----------------------------------------------------
        # Priority inference module
        # ----------------------------------------------------

        try:

            if not INFERENCE_MODULE.exists():

                raise FileNotFoundError(
                    f"Inference module not found: {INFERENCE_MODULE}"
                )

            sys.path.insert(
                0,
                str(INFERENCE_MODULE.parent)
            )

            import inference_pipeline

            self.priority_engine = (
                inference_pipeline.InferencePipeline()
            )

            self.component_status[
                "priority_prediction"
            ] = "Loaded"

            print(
                "[SUCCESS] Priority inference engine loaded"
            )

        except Exception as error:

            self.component_status[
                "priority_prediction"
            ] = f"Unavailable: {error}"

            print(
                "[WARNING] Priority inference unavailable"
            )

            print(error)

        # ----------------------------------------------------
        # SLA engine
        # ----------------------------------------------------

        try:

            if not SLA_MODULE.exists():

                raise FileNotFoundError(
                    f"SLA module not found: {SLA_MODULE}"
                )

            sys.path.insert(
                0,
                str(SLA_MODULE.parent)
            )

            import sla_risk_engine

            self.sla_engine = (
                sla_risk_engine.SLARiskEngine()
            )

            self.component_status[
                "sla_risk"
            ] = "Loaded"

            print(
                "[SUCCESS] SLA risk engine loaded"
            )

        except Exception as error:

            self.component_status[
                "sla_risk"
            ] = f"Unavailable: {error}"

            print(
                "[WARNING] SLA risk engine unavailable"
            )

            print(error)

        # ----------------------------------------------------
        # Routing engine
        # ----------------------------------------------------

        try:

            if not ROUTING_MODULE.exists():

                raise FileNotFoundError(
                    f"Routing module not found: {ROUTING_MODULE}"
                )

            sys.path.insert(
                0,
                str(ROUTING_MODULE.parent)
            )

            import team_routing_engine

            self.routing_engine = (
                team_routing_engine.TeamRoutingEngine()
            )

            self.component_status[
                "team_routing"
            ] = "Loaded"

            print(
                "[SUCCESS] Team routing engine loaded"
            )

        except Exception as error:

            self.component_status[
                "team_routing"
            ] = f"Unavailable: {error}"

            print(
                "[WARNING] Team routing engine unavailable"
            )

            print(error)

    # --------------------------------------------------------
    # PRIORITY PREDICTION
    # --------------------------------------------------------

    def predict_priority(self, ticket):

        if self.priority_engine is None:

            return {
                "predicted_priority": ticket.get(
                    "priority",
                    "Medium"
                ),

                "prediction_confidence": None,

                "prediction_source": (
                    "Fallback input priority"
                ),
            }

        try:

            # The inference module may use its own
            # CSV interface. We call the engine here
            # only if a supported method is present.

            if hasattr(
                self.priority_engine,
                "predict_ticket"
            ):

                prediction = (
                    self.priority_engine.predict_ticket(
                        ticket
                    )
                )

                return {
                    "predicted_priority": prediction.get(
                        "predicted_priority",
                        prediction.get(
                            "priority",
                            "Medium"
                        )
                    ),

                    "prediction_confidence": prediction.get(
                        "confidence"
                    ),

                    "prediction_source": "ML Model",
                }

            elif hasattr(
                self.priority_engine,
                "predict"
            ):

                prediction = (
                    self.priority_engine.predict(
                        ticket
                    )
                )

                return {
                    "predicted_priority": prediction,

                    "prediction_confidence": None,

                    "prediction_source": "ML Model",
                }

            else:

                return {
                    "predicted_priority": ticket.get(
                        "priority",
                        "Medium"
                    ),

                    "prediction_confidence": None,

                    "prediction_source": (
                        "Fallback input priority"
                    ),
                }

        except Exception as error:

            return {
                "predicted_priority": ticket.get(
                    "priority",
                    "Medium"
                ),

                "prediction_confidence": None,

                "prediction_source": (
                    f"Fallback after inference error: {error}"
                ),
            }

    # --------------------------------------------------------
    # SLA RISK
    # --------------------------------------------------------

    def calculate_sla_risk(self, ticket):

        if self.sla_engine is None:

            return {
                "sla_risk_score": None,

                "sla_risk_level": ticket.get(
                    "sla_risk_level",
                    "Unknown"
                ),

                "sla_risk_source": (
                    "Fallback input risk"
                ),
            }

        try:

            if hasattr(
                self.sla_engine,
                "calculate_risk"
            ):

                risk = (
                    self.sla_engine.calculate_risk(
                        ticket
                    )
                )

                return {
                    "sla_risk_score": risk.get(
                        "risk_score"
                    ),

                    "sla_risk_level": risk.get(
                        "risk_level",
                        "Unknown"
                    ),

                    "sla_risk_source": "SLA Risk Engine",
                }

            else:

                return {
                    "sla_risk_score": None,

                    "sla_risk_level": ticket.get(
                        "sla_risk_level",
                        "Unknown"
                    ),

                    "sla_risk_source": (
                        "Fallback input risk"
                    ),
                }

        except Exception as error:

            return {
                "sla_risk_score": None,

                "sla_risk_level": ticket.get(
                    "sla_risk_level",
                    "Unknown"
                ),

                "sla_risk_source": (
                    f"Fallback after SLA error: {error}"
                ),
            }

    # --------------------------------------------------------
    # TEAM ROUTING
    # --------------------------------------------------------

    def route_ticket(
        self,
        ticket,
        predicted_priority,
        sla_risk_level
    ):

        if self.routing_engine is None:

            return {
                "recommended_team": "General Support",

                "routing_confidence": None,

                "routing_source": "Fallback routing",
            }

        try:

            routing_ticket = ticket.copy()

            routing_ticket["priority"] = (
                predicted_priority
            )

            routing_ticket["sla_risk_level"] = (
                sla_risk_level
            )

            result = (
                self.routing_engine.recommend_team(
                    routing_ticket
                )
            )

            return {
                "recommended_team": result.get(
                    "recommended_team",
                    "General Support"
                ),

                "routing_confidence": result.get(
                    "routing_confidence"
                ),

                "routing_source": "Routing Engine",

                "routing_explanation": result.get(
                    "routing_explanation",
                    ""
                ),

                "escalation_required": result.get(
                    "escalation_required",
                    False
                ),

                "recommended_action": result.get(
                    "recommended_action",
                    ""
                ),
            }

        except Exception as error:

            return {
                "recommended_team": "General Support",

                "routing_confidence": None,

                "routing_source": (
                    f"Fallback after routing error: {error}"
                ),
            }

    # --------------------------------------------------------
    # PROCESS ONE TICKET
    # --------------------------------------------------------

    def process_ticket(self, ticket):

        # Step 1: Priority
        priority_result = self.predict_priority(
            ticket
        )

        predicted_priority = (
            priority_result["predicted_priority"]
        )

        # Step 2: SLA risk
        sla_result = self.calculate_sla_risk(
            ticket
        )

        sla_risk_level = (
            sla_result["sla_risk_level"]
        )

        # Step 3: Team routing
        routing_result = self.route_ticket(
            ticket,
            predicted_priority,
            sla_risk_level
        )

        # Step 4: Unified result
        final_result = {
            "ticket_id": ticket.get(
                "ticket_id",
                "UNKNOWN"
            ),

            "ticket_text": ticket.get(
                "ticket_text",
                ""
            ),

            "input_priority": ticket.get(
                "priority",
                "Unknown"
            ),

            "predicted_priority": predicted_priority,

            "prediction_confidence": (
                priority_result[
                    "prediction_confidence"
                ]
            ),

            "prediction_source": (
                priority_result[
                    "prediction_source"
                ]
            ),

            "sla_target_hours": ticket.get(
                "sla_target_hours"
            ),

            "elapsed_hours": ticket.get(
                "elapsed_hours"
            ),

            "sla_risk_score": (
                sla_result["sla_risk_score"]
            ),

            "sla_risk_level": sla_risk_level,

            "sla_risk_source": (
                sla_result["sla_risk_source"]
            ),

            "customer_type": ticket.get(
                "customer_type",
                "Unknown"
            ),

            "recommended_team": (
                routing_result["recommended_team"]
            ),

            "routing_confidence": (
                routing_result["routing_confidence"]
            ),

            "routing_source": (
                routing_result["routing_source"]
            ),

            "routing_explanation": (
                routing_result.get(
                    "routing_explanation",
                    ""
                )
            ),

            "escalation_required": (
                routing_result.get(
                    "escalation_required",
                    False
                )
            ),

            "recommended_action": (
                routing_result.get(
                    "recommended_action",
                    ""
                )
            ),

            "processed_at": datetime.now().isoformat(),
        }

        return final_result

    # --------------------------------------------------------
    # PROCESS DATASET
    # --------------------------------------------------------

    def process_dataset(self, dataframe):

        results = []

        total = len(dataframe)

        print(
            f"\nProcessing {total} tickets..."
        )

        for index, row in dataframe.iterrows():

            result = self.process_ticket(
                row.to_dict()
            )

            results.append(result)

            print(
                f"Processed ticket "
                f"{index + 1}/{total}: "
                f"{result['ticket_id']}"
            )

        return pd.DataFrame(
            results
        )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    @staticmethod
    def generate_summary(result_df):

        total = len(result_df)

        if total == 0:

            return {
                "total_tickets": 0
            }

        return {
            "total_tickets": total,

            "priority_distribution": (
                result_df[
                    "predicted_priority"
                ]
                .value_counts()
                .to_dict()
            ),

            "sla_risk_distribution": (
                result_df[
                    "sla_risk_level"
                ]
                .value_counts()
                .to_dict()
            ),

            "team_distribution": (
                result_df[
                    "recommended_team"
                ]
                .value_counts()
                .to_dict()
            ),

            "escalation_count": int(
                result_df[
                    "escalation_required"
                ]
                .sum()
            ),
        }

    # --------------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------------

    def save_results(self, result_df):

        PREDICTION_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        result_df.to_csv(
            OUTPUT_FILE,
            index=False
        )

        result_df.to_csv(
            DETAIL_FILE,
            index=False
        )

        summary = self.generate_summary(
            result_df
        )

        with open(
            SUMMARY_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                "END-TO-END SMART CUSTOMER SUPPORT REPORT\n"
            )

            file.write("=" * 75 + "\n")

            file.write(
                f"Generated: {datetime.now()}\n"
            )

            file.write(
                f"Tickets processed: "
                f"{summary['total_tickets']}\n\n"
            )

            file.write(
                "PRIORITY DISTRIBUTION\n"
            )

            for priority, count in (
                summary[
                    "priority_distribution"
                ].items()
            ):

                file.write(
                    f"{priority}: {count}\n"
                )

            file.write("\nSLA RISK DISTRIBUTION\n")

            for risk, count in (
                summary[
                    "sla_risk_distribution"
                ].items()
            ):

                file.write(
                    f"{risk}: {count}\n"
                )

            file.write("\nTEAM DISTRIBUTION\n")

            for team, count in (
                summary[
                    "team_distribution"
                ].items()
            ):

                file.write(
                    f"{team}: {count}\n"
                )

            file.write("\n")

            file.write(
                f"Escalation tickets: "
                f"{summary['escalation_count']}\n"
            )

            file.write("\nCOMPONENT STATUS\n")

            for component, status in (
                self.component_status.items()
            ):

                file.write(
                    f"{component}: {status}\n"
                )

        print("\nOUTPUT FILES")

        print(f"Predictions: {OUTPUT_FILE}")

        print(f"Detailed report: {DETAIL_FILE}")

        print(f"Summary report: {SUMMARY_FILE}")


# ============================================================
# CREATE SAMPLE INPUT
# ============================================================

def create_sample_input():

    SAMPLE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataframe = pd.DataFrame(
        SAMPLE_TICKETS
    )

    dataframe.to_csv(
        INPUT_FILE,
        index=False
    )

    print(
        f"Sample dataset created: {INPUT_FILE}"
    )

    return dataframe


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")

    print("=" * 75)

    print(
        "MODULE 26 - END-TO-END PIPELINE INTEGRATION"
    )

    print("=" * 75)

    # --------------------------------------------------------
    # INPUT
    # --------------------------------------------------------

    if INPUT_FILE.exists():

        print(
            f"\nLoading input: {INPUT_FILE}"
        )

        dataframe = pd.read_csv(
            INPUT_FILE
        )

    else:

        dataframe = create_sample_input()

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    required_columns = [
        "ticket_id",
        "ticket_text",
        "priority",
    ]

    for column in required_columns:

        if column not in dataframe.columns:

            raise ValueError(
                f"Required column missing: {column}"
            )

    # --------------------------------------------------------
    # RUN PIPELINE
    # --------------------------------------------------------

    pipeline = EndToEndPipeline()

    result_df = pipeline.process_dataset(
        dataframe
    )

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    print("\nFINAL PREDICTIONS")

    print("=" * 100)

    display_columns = [
        "ticket_id",
        "predicted_priority",
        "sla_risk_level",
        "recommended_team",
        "escalation_required",
        "prediction_source",
        "routing_source",
    ]

    print(
        result_df[
            display_columns
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    pipeline.save_results(
        result_df
    )

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\n")

    print("=" * 75)

    print(
        "MODULE 26 FINISHED SUCCESSFULLY"
    )

    print("=" * 75)

    print(
        f"Tickets processed: {len(result_df)}"
    )

    print(
        f"Output: {OUTPUT_FILE}"
    )

    print(
        f"Report: {SUMMARY_FILE}"
    )


if __name__ == "__main__":

    main()