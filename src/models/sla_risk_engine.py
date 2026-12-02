
"""
MODULE 24 - SLA BREACH RISK PREDICTION & SEVERITY ANALYSIS

Project:
    Smart Customer Support Ticket Prioritization,
    SLA Risk Prediction & Intelligent Routing System

Purpose:
    - Estimate SLA breach risk for support tickets
    - Calculate SLA time consumption
    - Evaluate ticket workload, complexity and reopening
    - Assign Low / Medium / High / Critical risk
    - Generate recommended actions
    - Save risk assessment reports

IMPORTANT:
    This is a rule-based heuristic risk engine.
    risk_score is NOT a statistically calibrated probability.
    It must not be presented as a real probability of SLA breach.
"""

from pathlib import Path
from datetime import datetime
import time

import numpy as np
import pandas as pd


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "samples"
    / "sla_risk_tickets.csv"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "predictions"
)

REPORT_ROOT = (
    PROJECT_ROOT
    / "reports"
    / "sla_risk"
)

OUTPUT_PATH = (
    OUTPUT_ROOT
    / "sla_risk_predictions.csv"
)

SUMMARY_PATH = (
    REPORT_ROOT
    / "sla_risk_summary.txt"
)

DETAIL_REPORT_PATH = (
    REPORT_ROOT
    / "sla_risk_analysis.csv"
)


# ============================================================
# RISK THRESHOLDS
# ============================================================

LOW_THRESHOLD = 25

MEDIUM_THRESHOLD = 50

HIGH_THRESHOLD = 75


# ============================================================
# RISK SCORING WEIGHTS
# ============================================================

TIME_PROGRESS_WEIGHT = 0.60

WORKLOAD_WEIGHT = 0.20

REOPEN_WEIGHT = 0.10

COMPLEXITY_WEIGHT = 0.10


# ============================================================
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

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )


def safe_float(
    value,
    default=0.0
):

    try:

        if pd.isna(value):

            return default

        return float(value)

    except (
        ValueError,
        TypeError
    ):

        return default


def normalize_priority(priority):

    if priority is None:

        return "Medium"

    priority = str(
        priority
    ).strip().lower()

    mapping = {

        "urgent": "Urgent",

        "critical": "Urgent",

        "highest": "Urgent",

        "blocker": "Urgent",

        "high": "High",

        "medium": "Medium",

        "normal": "Medium",

        "low": "Low",

        "lowest": "Low"
    }

    return mapping.get(
        priority,
        "Medium"
    )


# ============================================================
# LOAD DATA
# ============================================================

def load_input_tickets():

    section(
        "LOADING SLA RISK INPUT DATA"
    )

    if INPUT_PATH.exists():

        tickets_df = pd.read_csv(
            INPUT_PATH
        )

        print(
            f"[SUCCESS] Input CSV loaded."
        )

        print(
            f"[INFO] Records: {len(tickets_df):,}"
        )

        print(
            f"[INFO] Columns: {len(tickets_df.columns)}"
        )

        return tickets_df

    print(
        "[WARNING] Input CSV not found."
    )

    print(
        "[INFO] Using built-in sample tickets."
    )

    sample_data = [

        {
            "ticket_id": "SLA-1001",
            "priority": "Urgent",
            "sla_target_hours": 4,
            "elapsed_hours": 3.7,
            "team_workload": 95,
            "reopen_count": 2,
            "issue_complexity_score": 9,
            "ticket_text": (
                "Critical account access failure "
                "affecting the customer."
            )
        },

        {
            "ticket_id": "SLA-1002",
            "priority": "High",
            "sla_target_hours": 12,
            "elapsed_hours": 7,
            "team_workload": 70,
            "reopen_count": 1,
            "issue_complexity_score": 6,
            "ticket_text": (
                "Payment transaction is failing."
            )
        },

        {
            "ticket_id": "SLA-1003",
            "priority": "Medium",
            "sla_target_hours": 24,
            "elapsed_hours": 5,
            "team_workload": 35,
            "reopen_count": 0,
            "issue_complexity_score": 3,
            "ticket_text": (
                "Question about invoice details."
            )
        },

        {
            "ticket_id": "SLA-1004",
            "priority": "Low",
            "sla_target_hours": 72,
            "elapsed_hours": 10,
            "team_workload": 20,
            "reopen_count": 0,
            "issue_complexity_score": 2,
            "ticket_text": (
                "Request for product information."
            )
        },

        {
            "ticket_id": "SLA-1005",
            "priority": "High",
            "sla_target_hours": 8,
            "elapsed_hours": 8.5,
            "team_workload": 85,
            "reopen_count": 3,
            "issue_complexity_score": 8,
            "ticket_text": (
                "Technical issue has not been resolved."
            )
        }
    ]

    tickets_df = pd.DataFrame(
        sample_data
    )

    print(
        f"[INFO] Sample records: {len(tickets_df)}"
    )

    return tickets_df


# ============================================================
# SLA TIME ANALYSIS
# ============================================================

def calculate_sla_time_metrics(
    ticket
):

    target_hours = safe_float(
        ticket.get(
            "sla_target_hours",
            0
        )
    )

    elapsed_hours = safe_float(
        ticket.get(
            "elapsed_hours",
            0
        )
    )

    paused_hours = safe_float(
        ticket.get(
            "paused_hours",
            0
        )
    )

    effective_elapsed = max(
        elapsed_hours - paused_hours,
        0
    )

    if target_hours <= 0:

        time_progress = 100.0

        remaining_hours = 0.0

    else:

        time_progress = (
            effective_elapsed
            / target_hours
        ) * 100

        remaining_hours = (
            target_hours
            - effective_elapsed
        )

    breach_already_occurred = int(
        effective_elapsed >= target_hours
        and target_hours > 0
    )

    if target_hours <= 0:

        breach_already_occurred = 1

    metrics = {

        "sla_target_hours": (
            target_hours
        ),

        "elapsed_hours": (
            elapsed_hours
        ),

        "paused_hours": (
            paused_hours
        ),

        "effective_elapsed_hours": (
            effective_elapsed
        ),

        "remaining_sla_hours": (
            remaining_hours
        ),

        "sla_time_progress_percentage": (
            round(
                time_progress,
                2
            )
        ),

        "sla_breached": (
            breach_already_occurred
        )
    }

    return metrics


# ============================================================
# WORKLOAD SCORE
# ============================================================

def calculate_workload_score(
    workload
):

    workload = safe_float(
        workload,
        default=0
    )

    workload = np.clip(
        workload,
        0,
        100
    )

    return float(
        workload
    )


# ============================================================
# REOPEN SCORE
# ============================================================

def calculate_reopen_score(
    reopen_count
):

    reopen_count = safe_float(
        reopen_count,
        default=0
    )

    reopen_count = max(
        reopen_count,
        0
    )

    # Three or more reopen events
    # receive the maximum score.
    reopen_score = min(
        (reopen_count / 3) * 100,
        100
    )

    return float(
        reopen_score
    )


# ============================================================
# COMPLEXITY SCORE
# ============================================================

def calculate_complexity_score(
    complexity
):

    complexity = safe_float(
        complexity,
        default=0
    )

    # Expected complexity range: 0 to 10
    complexity = np.clip(
        complexity,
        0,
        10
    )

    complexity_percentage = (
        complexity / 10
    ) * 100

    return float(
        complexity_percentage
    )


# ============================================================
# PRIORITY RISK BOOST
# ============================================================

def calculate_priority_adjustment(
    priority
):

    priority = normalize_priority(
        priority
    )

    adjustments = {

        "Urgent": 15,

        "High": 10,

        "Medium": 5,

        "Low": 0
    }

    return adjustments.get(
        priority,
        5
    )


# ============================================================
# CALCULATE SLA RISK SCORE
# ============================================================

def calculate_risk_score(
    ticket,
    time_metrics
):

    time_progress = np.clip(
        time_metrics[
            "sla_time_progress_percentage"
        ],
        0,
        100
    )

    workload_score = (
        calculate_workload_score(
            ticket.get(
                "team_workload",
                0
            )
        )
    )

    reopen_score = (
        calculate_reopen_score(
            ticket.get(
                "reopen_count",
                0
            )
        )
    )

    complexity_score = (
        calculate_complexity_score(
            ticket.get(
                "issue_complexity_score",
                0
            )
        )
    )

    priority_adjustment = (
        calculate_priority_adjustment(
            ticket.get(
                "priority",
                "Medium"
            )
        )
    )

    weighted_score = (

        time_progress
        * TIME_PROGRESS_WEIGHT

        + workload_score
        * WORKLOAD_WEIGHT

        + reopen_score
        * REOPEN_WEIGHT

        + complexity_score
        * COMPLEXITY_WEIGHT

        + priority_adjustment
    )

    risk_score = np.clip(
        weighted_score,
        0,
        100
    )

    component_scores = {

        "time_progress_component": (
            round(
                time_progress
                * TIME_PROGRESS_WEIGHT,
                2
            )
        ),

        "workload_component": (
            round(
                workload_score
                * WORKLOAD_WEIGHT,
                2
            )
        ),

        "reopen_component": (
            round(
                reopen_score
                * REOPEN_WEIGHT,
                2
            )
        ),

        "complexity_component": (
            round(
                complexity_score
                * COMPLEXITY_WEIGHT,
                2
            )
        ),

        "priority_adjustment": (
            priority_adjustment
        )
    }

    return (
        round(
            float(risk_score),
            2
        ),
        component_scores
    )


# ============================================================
# RISK LEVEL CLASSIFICATION
# ============================================================

def classify_risk(
    risk_score
):

    if risk_score >= HIGH_THRESHOLD:

        return "Critical"

    elif risk_score >= MEDIUM_THRESHOLD:

        return "High"

    elif risk_score >= LOW_THRESHOLD:

        return "Medium"

    else:

        return "Low"


# ============================================================
# ACTION RECOMMENDATION
# ============================================================

def generate_recommended_action(
    risk_level,
    sla_breached,
    priority
):

    priority = normalize_priority(
        priority
    )

    if sla_breached:

        return (
            "SLA BREACHED - Immediate escalation "
            "and incident review required"
        )

    if risk_level == "Critical":

        return (
            "Immediate intervention - Assign "
            "additional resources and escalate "
            "to team lead"
        )

    elif risk_level == "High":

        return (
            "Escalate to team lead - Prioritize "
            "resolution and monitor closely"
        )

    elif risk_level == "Medium":

        return (
            "Monitor SLA progress - Review "
            "workload and resolution status"
        )

    else:

        if priority == "Urgent":

            return (
                "Maintain priority handling "
                "despite currently low SLA risk"
            )

        return (
            "Continue normal queue processing"
        )


# ============================================================
# RISK EXPLANATION
# ============================================================

def generate_risk_explanation(
    ticket,
    time_metrics,
    risk_level
):

    reasons = []

    progress = (
        time_metrics[
            "sla_time_progress_percentage"
        ]
    )

    workload = safe_float(
        ticket.get(
            "team_workload",
            0
        )
    )

    reopen_count = safe_float(
        ticket.get(
            "reopen_count",
            0
        )
    )

    complexity = safe_float(
        ticket.get(
            "issue_complexity_score",
            0
        )
    )

    remaining = (
        time_metrics[
            "remaining_sla_hours"
        ]
    )

    if progress >= 90:

        reasons.append(
            "More than 90% of SLA time consumed"
        )

    elif progress >= 75:

        reasons.append(
            "Most of the SLA time has been consumed"
        )

    elif progress >= 50:

        reasons.append(
            "More than half of SLA time consumed"
        )

    if workload >= 80:

        reasons.append(
            "Team workload is very high"
        )

    elif workload >= 60:

        reasons.append(
            "Team workload is elevated"
        )

    if reopen_count >= 2:

        reasons.append(
            "Ticket has been reopened multiple times"
        )

    elif reopen_count == 1:

        reasons.append(
            "Ticket has been reopened"
        )

    if complexity >= 8:

        reasons.append(
            "Issue complexity is very high"
        )

    elif complexity >= 6:

        reasons.append(
            "Issue complexity is elevated"
        )

    if remaining <= 0:

        reasons.append(
            "SLA deadline has passed"
        )

    if not reasons:

        reasons.append(
            "No major risk factors detected "
            "by the current rule engine"
        )

    explanation = (
        "; ".join(
            reasons
        )
    )

    return explanation


# ============================================================
# ANALYZE A SINGLE TICKET
# ============================================================

def analyze_ticket(
    ticket
):

    ticket_id = ticket.get(
        "ticket_id",
        "UNKNOWN"
    )

    priority = normalize_priority(
        ticket.get(
            "priority",
            "Medium"
        )
    )

    # 1. Calculate SLA time metrics
    time_metrics = (
        calculate_sla_time_metrics(
            ticket
        )
    )

    # 2. Calculate risk score
    (
        risk_score,
        component_scores
    ) = calculate_risk_score(
        ticket,
        time_metrics
    )

    # 3. Classify risk
    risk_level = (
        classify_risk(
            risk_score
        )
    )

    # 4. Recommend action
    recommended_action = (
        generate_recommended_action(
            risk_level,
            time_metrics[
                "sla_breached"
            ],
            priority
        )
    )

    # 5. Generate explanation
    explanation = (
        generate_risk_explanation(
            ticket,
            time_metrics,
            risk_level
        )
    )

    # 6. Build output
    result = {

        "ticket_id": (
            ticket_id
        ),

        "priority": (
            priority
        ),

        "sla_target_hours": (
            time_metrics[
                "sla_target_hours"
            ]
        ),

        "elapsed_hours": (
            time_metrics[
                "elapsed_hours"
            ]
        ),

        "paused_hours": (
            time_metrics[
                "paused_hours"
            ]
        ),

        "effective_elapsed_hours": (
            time_metrics[
                "effective_elapsed_hours"
            ]
        ),

        "remaining_sla_hours": (
            round(
                time_metrics[
                    "remaining_sla_hours"
                ],
                2
            )
        ),

        "sla_time_progress_percentage": (
            time_metrics[
                "sla_time_progress_percentage"
            ]
        ),

        "sla_breached": (
            time_metrics[
                "sla_breached"
            ]
        ),

        "sla_risk_score": (
            risk_score
        ),

        "sla_risk_level": (
            risk_level
        ),

        "recommended_action": (
            recommended_action
        ),

        "risk_explanation": (
            explanation
        ),

        "time_progress_component": (
            component_scores[
                "time_progress_component"
            ]
        ),

        "workload_component": (
            component_scores[
                "workload_component"
            ]
        ),

        "reopen_component": (
            component_scores[
                "reopen_component"
            ]
        ),

        "complexity_component": (
            component_scores[
                "complexity_component"
            ]
        ),

        "priority_adjustment": (
            component_scores[
                "priority_adjustment"
            ]
        ),

        "assessment_timestamp": (
            datetime.now().isoformat(
                timespec="seconds"
            )
        )
    }

    return result


# ============================================================
# PROCESS ALL TICKETS
# ============================================================

def process_tickets(
    tickets_df
):

    section(
        "PROCESSING SLA RISK ASSESSMENTS"
    )

    results = []

    total_records = (
        len(tickets_df)
    )

    for index, row in (
        tickets_df.iterrows()
    ):

        ticket = (
            row.to_dict()
        )

        result = (
            analyze_ticket(
                ticket
            )
        )

        results.append(
            result
        )

        print(
            f"[{len(results)}/{total_records}] "
            f"Ticket: {result['ticket_id']} | "
            f"Risk Score: {result['sla_risk_score']} | "
            f"Risk Level: {result['sla_risk_level']} | "
            f"Priority: {result['priority']}"
        )

    results_df = pd.DataFrame(
        results
    )

    print(
        "\n[SUCCESS] SLA risk assessments completed."
    )

    print(
        f"[INFO] Tickets analyzed: "
        f"{len(results_df):,}"
    )

    return results_df


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    results_df
):

    section(
        "SAVING SLA RISK RESULTS"
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    results_df.to_csv(
        DETAIL_REPORT_PATH,
        index=False
    )

    print(
        "[SUCCESS] SLA predictions saved."
    )

    print(
        f"[INFO] Prediction CSV: "
        f"{OUTPUT_PATH}"
    )

    print(
        f"[INFO] Analysis report: "
        f"{DETAIL_REPORT_PATH}"
    )


# ============================================================
# GENERATE SUMMARY REPORT
# ============================================================

def generate_summary(
    results_df,
    execution_time
):

    section(
        "GENERATING SLA RISK SUMMARY"
    )

    risk_distribution = (
        results_df[
            "sla_risk_level"
        ]
        .value_counts()
    )

    breach_count = int(
        results_df[
            "sla_breached"
        ].sum()
    )

    total_records = (
        len(results_df)
    )

    if total_records:

        breach_percentage = (
            breach_count
            / total_records
        ) * 100

    else:

        breach_percentage = 0

    summary_lines = [

        "=" * 75,

        "MODULE 24 - SLA RISK SUMMARY",

        "=" * 75,

        "",

        "IMPORTANT:",

        "Risk score is a rule-based heuristic.",

        "It is not a calibrated breach probability.",

        "",

        f"Total Tickets: {total_records}",

        f"Already Breached: {breach_count}",

        f"Already Breached Percentage: "
        f"{breach_percentage:.2f}%",

        f"Execution Time: "
        f"{execution_time:.2f} seconds",

        "",

        "RISK LEVEL DISTRIBUTION",

        "-" * 75
    ]

    for risk_level in [
        "Low",
        "Medium",
        "High",
        "Critical"
    ]:

        count = int(
            risk_distribution.get(
                risk_level,
                0
            )
        )

        percentage = (
            count
            / total_records
            * 100
            if total_records
            else 0
        )

        summary_lines.append(
            f"{risk_level}: {count} "
            f"({percentage:.2f}%)"
        )

    summary_lines.extend([

        "",

        "RISK ASSESSMENT RESULTS",

        "-" * 75
    ])

    for _, row in (
        results_df.iterrows()
    ):

        summary_lines.append(
            f"Ticket ID: {row['ticket_id']}"
        )

        summary_lines.append(
            f"Priority: {row['priority']}"
        )

        summary_lines.append(
            f"Risk Score: {row['sla_risk_score']}"
        )

        summary_lines.append(
            f"Risk Level: {row['sla_risk_level']}"
        )

        summary_lines.append(
            f"Remaining SLA Hours: "
            f"{row['remaining_sla_hours']}"
        )

        summary_lines.append(
            f"Action: {row['recommended_action']}"
        )

        summary_lines.append(
            f"Explanation: "
            f"{row['risk_explanation']}"
        )

        summary_lines.append(
            ""
        )

    summary_lines.extend([

        "=" * 75,

        "MODULE 24 SUMMARY COMPLETED",

        "=" * 75
    ])

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(
                summary_lines
            )
        )

    print(
        "[SUCCESS] SLA risk summary generated."
    )

    print(
        f"[INFO] Summary path: "
        f"{SUMMARY_PATH}"
    )

    print(
        "\n[RISK DISTRIBUTION]"
    )

    for risk_level in [
        "Low",
        "Medium",
        "High",
        "Critical"
    ]:

        count = int(
            risk_distribution.get(
                risk_level,
                0
            )
        )

        print(
            f"{risk_level}: {count}"
        )

    print(
        f"\n[INFO] Already breached: "
        f"{breach_count}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.time()

    section(
        "MODULE 24 - SLA BREACH RISK ENGINE"
    )

    print(
        f"[INFO] Project root: "
        f"{PROJECT_ROOT}"
    )

    print(
        "[INFO] Risk calculation: "
        "Rule-based weighted scoring"
    )

    print(
        "[INFO] This is NOT a calibrated probability model."
    )

    create_directories()

    # 1. Load tickets
    tickets_df = (
        load_input_tickets()
    )

    # 2. Process SLA risks
    results_df = (
        process_tickets(
            tickets_df
        )
    )

    # 3. Save results
    save_results(
        results_df
    )

    execution_time = (
        time.time() - start_time
    )

    # 4. Generate summary
    generate_summary(
        results_df,
        execution_time
    )

    # 5. Completion
    section(
        "MODULE 24 COMPLETED SUCCESSFULLY"
    )

    print(
        "[SUCCESS] SLA time metrics calculated."
    )

    print(
        "[SUCCESS] Risk scores generated."
    )

    print(
        "[SUCCESS] Risk categories assigned."
    )

    print(
        "[SUCCESS] Recommended actions generated."
    )

    print(
        "[SUCCESS] Risk explanations generated."
    )

    print(
        f"[SUCCESS] Tickets analyzed: "
        f"{len(results_df)}"
    )

    print(
        f"[SUCCESS] Execution time: "
        f"{execution_time:.2f} seconds"
    )

    print(
        f"[SUCCESS] Output: {OUTPUT_PATH}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        section(
            "MODULE 24 FAILED"
        )

        print(
            f"[ERROR] {error}"
        )

        raise
