"""
MODULE 25
INTELLIGENT TEAM ROUTING & ASSIGNMENT RECOMMENDATION ENGINE

Features:
1. Ticket keyword analysis
2. Issue category detection
3. Priority-based escalation
4. SLA risk-aware routing
5. Team workload analysis
6. Explainable routing decisions
7. Assignment recommendation
8. CSV output
9. Routing summary report

Note:
This is a transparent rule-based routing engine.
It is not a trained ML routing model.
"""

from pathlib import Path
from datetime import datetime
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_DIR = PROJECT_ROOT / "data" / "samples"
PREDICTION_DIR = PROJECT_ROOT / "data" / "predictions"
REPORT_DIR = PROJECT_ROOT / "reports" / "team_routing"

INPUT_FILE = SAMPLE_DIR / "routing_tickets.csv"

OUTPUT_FILE = (
    PREDICTION_DIR / "routing_recommendations.csv"
)

REPORT_FILE = (
    REPORT_DIR / "team_routing_summary.txt"
)

DETAIL_REPORT = (
    REPORT_DIR / "team_routing_analysis.csv"
)


# ============================================================
# TEAM CONFIGURATION
# ============================================================

TEAM_CONFIG = {
    "Technical Support": {
        "capacity": 80,
        "keywords": [
            "bug",
            "error",
            "technical",
            "server",
            "crash",
            "system",
            "software",
            "application",
            "api",
            "performance",
            "database",
            "connection",
            "timeout",
            "integration",
            "network",
        ],
    },

    "Billing & Payments": {
        "capacity": 70,
        "keywords": [
            "billing",
            "invoice",
            "payment",
            "refund",
            "charge",
            "transaction",
            "subscription",
            "credit card",
            "pricing",
            "fee",
            "money",
            "purchase",
        ],
    },

    "Account & Access": {
        "capacity": 65,
        "keywords": [
            "login",
            "log in",
            "password",
            "account",
            "access",
            "authentication",
            "unauthorized",
            "permission",
            "locked",
            "sign in",
            "signin",
            "security",
            "reset password",
        ],
    },

    "Data & Reporting": {
        "capacity": 60,
        "keywords": [
            "report",
            "analytics",
            "dashboard",
            "data",
            "export",
            "csv",
            "statistics",
            "chart",
            "metrics",
            "visualization",
            "query",
        ],
    },

    "General Support": {
        "capacity": 75,
        "keywords": [
            "help",
            "question",
            "information",
            "support",
            "guidance",
            "request",
            "inquiry",
        ],
    },

    "Escalation Team": {
        "capacity": 40,
        "keywords": [],
    },
}


# ============================================================
# PRIORITY CONFIGURATION
# ============================================================

PRIORITY_SCORE = {
    "urgent": 4,
    "highest": 4,
    "critical": 4,
    "blocker": 4,
    "high": 3,
    "medium": 2,
    "normal": 2,
    "low": 1,
}


# ============================================================
# WORKLOAD CONFIGURATION
# ============================================================

TEAM_WORKLOAD = {
    "Technical Support": 72,
    "Billing & Payments": 48,
    "Account & Access": 63,
    "Data & Reporting": 35,
    "General Support": 25,
    "Escalation Team": 55,
}


# ============================================================
# ROUTING ENGINE
# ============================================================

class TeamRoutingEngine:

    def __init__(self):

        self.team_config = TEAM_CONFIG

        self.team_workload = TEAM_WORKLOAD

        self.priority_score = PRIORITY_SCORE

        print("=" * 75)
        print("INTELLIGENT TEAM ROUTING ENGINE")
        print("=" * 75)

        print(f"Configured teams: {len(self.team_config)}")

        for team in self.team_config:
            print(f"  - {team}")

    # --------------------------------------------------------
    # TEXT NORMALIZATION
    # --------------------------------------------------------

    @staticmethod
    def normalize_text(text):

        if pd.isna(text):
            return ""

        return str(text).lower().strip()

    # --------------------------------------------------------
    # PRIORITY NORMALIZATION
    # --------------------------------------------------------

    def normalize_priority(self, priority):

        if pd.isna(priority):
            return "Medium"

        priority = str(priority).strip().lower()

        mapping = {
            "urgent": "Urgent",
            "critical": "Urgent",
            "highest": "Urgent",
            "blocker": "Urgent",
            "high": "High",
            "medium": "Medium",
            "normal": "Medium",
            "low": "Low",
        }

        return mapping.get(priority, "Medium")

    # --------------------------------------------------------
    # PRIORITY SCORING
    # --------------------------------------------------------

    def get_priority_score(self, priority):

        normalized = self.normalize_priority(priority)

        return self.priority_score.get(
            normalized.lower(),
            2
        )

    # --------------------------------------------------------
    # KEYWORD DETECTION
    # --------------------------------------------------------

    def detect_team_from_keywords(self, ticket_text):

        text = self.normalize_text(ticket_text)

        team_scores = {}

        for team, config in self.team_config.items():

            if team == "Escalation Team":
                continue

            score = 0
            matched_keywords = []

            for keyword in config["keywords"]:

                if keyword in text:

                    score += 1

                    matched_keywords.append(keyword)

            team_scores[team] = {
                "score": score,
                "matched_keywords": matched_keywords,
            }

        if not team_scores:

            return (
                "General Support",
                [],
                team_scores
            )

        best_team = max(
            team_scores,
            key=lambda team: team_scores[team]["score"]
        )

        best_score = team_scores[best_team]["score"]

        # If no useful keywords found, fallback to General Support
        if best_score == 0:

            return (
                "General Support",
                [],
                team_scores
            )

        matched = team_scores[best_team]["matched_keywords"]

        return best_team, matched, team_scores

    # --------------------------------------------------------
    # SLA RISK NORMALIZATION
    # --------------------------------------------------------

    def normalize_sla_risk(self, risk):

        if pd.isna(risk):
            return "Unknown"

        risk = str(risk).strip().lower()

        mapping = {
            "critical": "Critical",
            "high": "High",
            "medium": "Medium",
            "low": "Low",
        }

        return mapping.get(risk, "Unknown")

    # --------------------------------------------------------
    # CUSTOMER TYPE
    # --------------------------------------------------------

    def normalize_customer_type(self, customer_type):

        if pd.isna(customer_type):
            return "Unknown"

        return str(customer_type).strip().title()

    # --------------------------------------------------------
    # ROUTING DECISION
    # --------------------------------------------------------

    def recommend_team(self, ticket):

        ticket_text = ticket.get(
            "ticket_text",
            ""
        )

        priority = ticket.get(
            "priority",
            "Medium"
        )

        sla_risk = ticket.get(
            "sla_risk_level",
            "Unknown"
        )

        customer_type = ticket.get(
            "customer_type",
            "Unknown"
        )

        ticket_text = self.normalize_text(ticket_text)

        priority = self.normalize_priority(priority)

        sla_risk = self.normalize_sla_risk(sla_risk)

        customer_type = self.normalize_customer_type(
            customer_type
        )

        # ----------------------------------------------------
        # DETECT DOMAIN TEAM
        # ----------------------------------------------------

        detected_team, matched_keywords, team_scores = (
            self.detect_team_from_keywords(ticket_text)
        )

        reasons = []

        # ----------------------------------------------------
        # INITIAL ROUTING
        # ----------------------------------------------------

        recommended_team = detected_team

        reasons.append(
            f"Ticket content matched the {detected_team} domain"
        )

        if matched_keywords:

            reasons.append(
                "Matched keywords: "
                + ", ".join(matched_keywords)
            )

        # ----------------------------------------------------
        # ESCALATION CONDITIONS
        # ----------------------------------------------------

        priority_value = self.get_priority_score(priority)

        escalation_required = False

        if priority == "Urgent":

            escalation_required = True

            reasons.append(
                "Urgent priority requires escalation review"
            )

        elif sla_risk == "Critical":

            escalation_required = True

            reasons.append(
                "Critical SLA risk requires escalation review"
            )

        elif sla_risk == "High" and priority == "High":

            escalation_required = True

            reasons.append(
                "High priority ticket with high SLA risk"
            )

        # ----------------------------------------------------
        # CUSTOMER TYPE RULE
        # ----------------------------------------------------

        if customer_type in [
            "Enterprise",
            "Premium",
            "Vip",
        ]:

            reasons.append(
                f"{customer_type} customer identified"
            )

        # ----------------------------------------------------
        # TEAM ROUTING
        # ----------------------------------------------------

        if escalation_required:

            recommended_team = "Escalation Team"

        # ----------------------------------------------------
        # WORKLOAD CHECK
        # ----------------------------------------------------

        workload = self.team_workload.get(
            recommended_team,
            50
        )

        capacity = self.team_config[
            recommended_team
        ]["capacity"]

        workload_status = self.get_workload_status(
            workload,
            capacity
        )

        # ----------------------------------------------------
        # ALTERNATIVE TEAM CHECK
        # ----------------------------------------------------

        alternative_team = None

        if workload_status == "Overloaded":

            alternative_team = self.find_alternative_team(
                recommended_team,
                ticket_text
            )

            if alternative_team:

                reasons.append(
                    f"{recommended_team} workload is high; "
                    f"alternative team {alternative_team} identified"
                )

        # ----------------------------------------------------
        # ROUTING CONFIDENCE
        # ----------------------------------------------------

        routing_confidence = self.calculate_confidence(
            matched_keywords,
            detected_team,
            escalation_required
        )

        # ----------------------------------------------------
        # RECOMMENDED ACTION
        # ----------------------------------------------------

        if recommended_team == "Escalation Team":

            action = (
                "Immediate escalation review and priority handling"
            )

        elif priority == "Urgent":

            action = (
                "Immediate assignment and response"
            )

        elif workload_status == "Overloaded":

            action = (
                "Assign after workload review or use alternative team"
            )

        else:

            action = (
                "Assign to recommended team"
            )

        # ----------------------------------------------------
        # RETURN RESULT
        # ----------------------------------------------------

        return {
            "ticket_id": ticket.get(
                "ticket_id",
                "UNKNOWN"
            ),

            "priority": priority,

            "sla_risk_level": sla_risk,

            "customer_type": customer_type,

            "detected_domain_team": detected_team,

            "recommended_team": recommended_team,

            "matched_keywords": ", ".join(
                matched_keywords
            ),

            "team_workload_percent": workload,

            "team_capacity_percent": capacity,

            "workload_status": workload_status,

            "alternative_team": alternative_team,

            "routing_confidence": routing_confidence,

            "escalation_required": escalation_required,

            "recommended_action": action,

            "routing_explanation": " | ".join(
                reasons
            ),
        }

    # --------------------------------------------------------
    # WORKLOAD STATUS
    # --------------------------------------------------------

    @staticmethod
    def get_workload_status(workload, capacity):

        if workload >= 90:

            return "Overloaded"

        elif workload >= capacity:

            return "Near Capacity"

        else:

            return "Available"

    # --------------------------------------------------------
    # ALTERNATIVE TEAM
    # --------------------------------------------------------

    def find_alternative_team(
        self,
        original_team,
        ticket_text
    ):

        best_team = None

        lowest_workload = float("inf")

        for team in self.team_config:

            if team in [
                original_team,
                "Escalation Team",
            ]:

                continue

            workload = self.team_workload.get(
                team,
                50
            )

            capacity = self.team_config[
                team
            ]["capacity"]

            if workload < capacity:

                if workload < lowest_workload:

                    lowest_workload = workload

                    best_team = team

        return best_team

    # --------------------------------------------------------
    # CONFIDENCE SCORE
    # --------------------------------------------------------

    @staticmethod
    def calculate_confidence(
        matched_keywords,
        detected_team,
        escalation_required
    ):

        if escalation_required:

            return 95.0

        if detected_team == "General Support":

            return 55.0

        keyword_count = len(
            matched_keywords
        )

        if keyword_count >= 3:

            return 95.0

        elif keyword_count == 2:

            return 85.0

        elif keyword_count == 1:

            return 75.0

        return 55.0

    # --------------------------------------------------------
    # ROUTING ALL TICKETS
    # --------------------------------------------------------

    def route_tickets(self, dataframe):

        print("\nRouting tickets...")

        results = []

        total = len(dataframe)

        for index, row in dataframe.iterrows():

            result = self.recommend_team(
                row.to_dict()
            )

            results.append(result)

            if (
                (index + 1) % 10000 == 0
                or index + 1 == total
            ):

                print(
                    f"Processed {index + 1:,} "
                    f"/ {total:,} tickets"
                )

        result_df = pd.DataFrame(results)

        print("\nRouting completed.")

        return result_df

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    def generate_summary(self, result_df):

        total = len(result_df)

        if total == 0:

            return {
                "total_tickets": 0
            }

        team_distribution = (
            result_df["recommended_team"]
            .value_counts()
        )

        priority_distribution = (
            result_df["priority"]
            .value_counts()
        )

        escalation_count = (
            result_df["escalation_required"]
            .sum()
        )

        average_confidence = (
            result_df["routing_confidence"]
            .mean()
        )

        overloaded_count = (
            result_df["workload_status"]
            == "Overloaded"
        ).sum()

        summary = {
            "total_tickets": total,

            "team_distribution": team_distribution,

            "priority_distribution": priority_distribution,

            "escalation_count": int(
                escalation_count
            ),

            "average_routing_confidence": round(
                average_confidence,
                2
            ),

            "overloaded_team_tickets": int(
                overloaded_count
            ),
        }

        return summary

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    def save_reports(self, result_df):

        PREDICTION_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save predictions
        result_df.to_csv(
            OUTPUT_FILE,
            index=False
        )

        # Detailed CSV
        result_df.to_csv(
            DETAIL_REPORT,
            index=False
        )

        summary = self.generate_summary(
            result_df
        )

        # Summary report
        with open(
            REPORT_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                "INTELLIGENT TEAM ROUTING REPORT\n"
            )

            file.write("=" * 70 + "\n\n")

            file.write(
                f"Generated: "
                f"{datetime.now()}\n"
            )

            file.write(
                f"Total Tickets: "
                f"{summary['total_tickets']}\n\n"
            )

            file.write(
                "TEAM DISTRIBUTION\n"
            )

            file.write("-" * 70 + "\n")

            for team, count in (
                summary["team_distribution"].items()
            ):

                file.write(
                    f"{team}: {count}\n"
                )

            file.write("\n")

            file.write(
                "PRIORITY DISTRIBUTION\n"
            )

            file.write("-" * 70 + "\n")

            for priority, count in (
                summary["priority_distribution"].items()
            ):

                file.write(
                    f"{priority}: {count}\n"
                )

            file.write("\n")

            file.write(
                f"Escalation Tickets: "
                f"{summary['escalation_count']}\n"
            )

            file.write(
                f"Average Routing Confidence: "
                f"{summary['average_routing_confidence']}%\n"
            )

            file.write(
                f"Overloaded Team Tickets: "
                f"{summary['overloaded_team_tickets']}\n"
            )

            file.write("\n")

            file.write(
                "NOTE: Routing confidence is a rule-based "
                "score, not a calibrated probability.\n"
            )

        print("\nReports saved:")

        print(f"Predictions: {OUTPUT_FILE}")

        print(f"Detailed report: {DETAIL_REPORT}")

        print(f"Summary report: {REPORT_FILE}")


# ============================================================
# SAMPLE DATA
# ============================================================

def create_sample_data():

    SAMPLE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sample_data = [

        {
            "ticket_id": "ROUTE-1001",
            "priority": "Urgent",
            "sla_risk_level": "Critical",
            "customer_type": "Enterprise",
            "ticket_text": (
                "Production server crashed and the API "
                "is unavailable for all users"
            ),
        },

        {
            "ticket_id": "ROUTE-1002",
            "priority": "High",
            "sla_risk_level": "High",
            "customer_type": "Premium",
            "ticket_text": (
                "Payment transaction failed but money "
                "was deducted from my credit card"
            ),
        },

        {
            "ticket_id": "ROUTE-1003",
            "priority": "Medium",
            "sla_risk_level": "Low",
            "customer_type": "Standard",
            "ticket_text": (
                "I cannot login to my account "
                "because my password is locked"
            ),
        },

        {
            "ticket_id": "ROUTE-1004",
            "priority": "High",
            "sla_risk_level": "Medium",
            "customer_type": "Standard",
            "ticket_text": (
                "Dashboard report is showing "
                "incorrect analytics and data"
            ),
        },

        {
            "ticket_id": "ROUTE-1005",
            "priority": "Low",
            "sla_risk_level": "Low",
            "customer_type": "Standard",
            "ticket_text": (
                "Can you provide information "
                "about your subscription plans?"
            ),
        },

        {
            "ticket_id": "ROUTE-1006",
            "priority": "Urgent",
            "sla_risk_level": "High",
            "customer_type": "Enterprise",
            "ticket_text": (
                "Critical security issue and "
                "unauthorized account access"
            ),
        },

        {
            "ticket_id": "ROUTE-1007",
            "priority": "Medium",
            "sla_risk_level": "Medium",
            "customer_type": "Standard",
            "ticket_text": (
                "Application has a timeout "
                "when connecting to database"
            ),
        },

        {
            "ticket_id": "ROUTE-1008",
            "priority": "High",
            "sla_risk_level": "High",
            "customer_type": "Premium",
            "ticket_text": (
                "Refund has not been processed "
                "after my purchase"
            ),
        },

        {
            "ticket_id": "ROUTE-1009",
            "priority": "Low",
            "sla_risk_level": "Low",
            "customer_type": "Standard",
            "ticket_text": (
                "I need help understanding "
                "how to use this service"
            ),
        },

        {
            "ticket_id": "ROUTE-1010",
            "priority": "Medium",
            "sla_risk_level": "Low",
            "customer_type": "Standard",
            "ticket_text": (
                "Please help me export the "
                "data report into CSV format"
            ),
        },

    ]

    df = pd.DataFrame(
        sample_data
    )

    df.to_csv(
        INPUT_FILE,
        index=False
    )

    print(
        f"\nSample dataset created: {INPUT_FILE}"
    )

    return df


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 75)
    print("MODULE 25 - INTELLIGENT TEAM ROUTING")
    print("=" * 75)

    # --------------------------------------------------------
    # LOAD INPUT DATA
    # --------------------------------------------------------

    if INPUT_FILE.exists():

        print(
            f"\nLoading input dataset: {INPUT_FILE}"
        )

        dataframe = pd.read_csv(
            INPUT_FILE
        )

    else:

        print(
            "\nInput file not found."
        )

        dataframe = create_sample_data()

    # --------------------------------------------------------
    # VALIDATE INPUT
    # --------------------------------------------------------

    required_columns = [
        "ticket_id",
        "priority",
        "ticket_text",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:

        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    # Add optional columns
    optional_columns = {
        "sla_risk_level": "Unknown",
        "customer_type": "Unknown",
    }

    for column, default_value in (
        optional_columns.items()
    ):

        if column not in dataframe.columns:

            dataframe[column] = default_value

    # --------------------------------------------------------
    # ROUTING
    # --------------------------------------------------------

    engine = TeamRoutingEngine()

    results = engine.route_tickets(
        dataframe
    )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    display_columns = [
        "ticket_id",
        "priority",
        "detected_domain_team",
        "recommended_team",
        "sla_risk_level",
        "routing_confidence",
        "escalation_required",
        "recommended_action",
    ]

    print("\nROUTING RESULTS")

    print("=" * 100)

    print(
        results[display_columns].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    engine.save_reports(
        results
    )

    # --------------------------------------------------------
    # FINAL
    # --------------------------------------------------------

    print("\n")

    print("=" * 75)

    print(
        "MODULE 25 FINISHED SUCCESSFULLY"
    )

    print("=" * 75)

    print(
        f"Tickets processed: {len(results)}"
    )

    print(
        f"Teams configured: {len(TEAM_CONFIG)}"
    )

    print(
        f"Output file: {OUTPUT_FILE}"
    )

    print(
        f"Report file: {REPORT_FILE}"
    )


if __name__ == "__main__":

    main()