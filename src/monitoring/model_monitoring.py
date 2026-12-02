"""
MODULE 27
AUTOMATED MODEL QUALITY MONITORING & DATA DRIFT DETECTION

Checks:
- Data quality
- Missing values
- Duplicate ticket IDs
- Numeric data drift
- Categorical data drift
- Prediction distribution drift
- Model confidence monitoring
- Alert generation

This module uses a simple PSI-based drift score.
PSI is a monitoring heuristic and not a proof of model degradation.
"""

from pathlib import Path
from datetime import datetime
import json
import warnings

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_DIR = PROJECT_ROOT / "data" / "samples"
MONITORING_DIR = PROJECT_ROOT / "data" / "monitoring"
REPORT_DIR = PROJECT_ROOT / "reports" / "model_monitoring"

REFERENCE_FILE = SAMPLE_DIR / "monitoring_reference.csv"
CURRENT_FILE = SAMPLE_DIR / "monitoring_current.csv"

DRIFT_REPORT = REPORT_DIR / "feature_drift_report.csv"
QUALITY_REPORT = REPORT_DIR / "data_quality_report.csv"
PREDICTION_REPORT = REPORT_DIR / "prediction_drift_report.csv"
ALERT_REPORT = REPORT_DIR / "monitoring_alerts.csv"

SUMMARY_FILE = REPORT_DIR / "monitoring_summary.txt"
JSON_REPORT = REPORT_DIR / "monitoring_report.json"


# ============================================================
# CONFIGURATION
# ============================================================

PSI_WARNING_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.25

MISSING_WARNING_THRESHOLD = 0.05

CONFIDENCE_WARNING_THRESHOLD = 0.60

MINIMUM_SAMPLE_SIZE = 30


# ============================================================
# SAMPLE DATA
# ============================================================

REFERENCE_SAMPLE = [
    {
        "ticket_id": f"REF-{i:04d}",
        "priority": np.random.choice(
            ["Low", "Medium", "High", "Urgent"],
            p=[0.28, 0.34, 0.26, 0.12],
        ),
        "ticket_channel": np.random.choice(
            ["Email", "Web", "Chat", "Phone"],
            p=[0.35, 0.30, 0.25, 0.10],
        ),
        "customer_type": np.random.choice(
            ["Standard", "Premium", "Enterprise"],
            p=[0.60, 0.25, 0.15],
        ),
        "text_length": np.random.randint(20, 500),
        "urgent_keyword_count": np.random.randint(0, 4),
        "team_workload": np.random.randint(20, 90),
        "predicted_priority": np.random.choice(
            ["Low", "Medium", "High", "Urgent"],
            p=[0.28, 0.34, 0.26, 0.12],
        ),
        "confidence": np.random.uniform(0.65, 0.98),
    }
    for i in range(1000)
]

CURRENT_SAMPLE = [
    {
        "ticket_id": f"CUR-{i:04d}",
        "priority": np.random.choice(
            ["Low", "Medium", "High", "Urgent"],
            p=[0.15, 0.30, 0.35, 0.20],
        ),
        "ticket_channel": np.random.choice(
            ["Email", "Web", "Chat", "Phone"],
            p=[0.20, 0.25, 0.40, 0.15],
        ),
        "customer_type": np.random.choice(
            ["Standard", "Premium", "Enterprise"],
            p=[0.45, 0.30, 0.25],
        ),
        "text_length": np.random.randint(50, 900),
        "urgent_keyword_count": np.random.randint(0, 8),
        "team_workload": np.random.randint(40, 100),
        "predicted_priority": np.random.choice(
            ["Low", "Medium", "High", "Urgent"],
            p=[0.15, 0.30, 0.35, 0.20],
        ),
        "confidence": np.random.uniform(0.40, 0.95),
    }
    for i in range(500)
]


# ============================================================
# MONITORING ENGINE
# ============================================================

class ModelMonitoringEngine:

    def __init__(self):

        print("=" * 75)
        print("MODEL MONITORING ENGINE")
        print("=" * 75)

        self.alerts = []

    # --------------------------------------------------------
    # DATA LOADING
    # --------------------------------------------------------

    def load_data(self):

        if REFERENCE_FILE.exists():

            reference = pd.read_csv(
                REFERENCE_FILE
            )

        else:

            reference = pd.DataFrame(
                REFERENCE_SAMPLE
            )

            SAMPLE_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            reference.to_csv(
                REFERENCE_FILE,
                index=False
            )

            print(
                f"Reference sample created: {REFERENCE_FILE}"
            )

        if CURRENT_FILE.exists():

            current = pd.read_csv(
                CURRENT_FILE
            )

        else:

            current = pd.DataFrame(
                CURRENT_SAMPLE
            )

            SAMPLE_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            current.to_csv(
                CURRENT_FILE,
                index=False
            )

            print(
                f"Current sample created: {CURRENT_FILE}"
            )

        print(
            f"Reference records: {len(reference):,}"
        )

        print(
            f"Current records: {len(current):,}"
        )

        return reference, current

    # --------------------------------------------------------
    # PSI
    # --------------------------------------------------------

    @staticmethod
    def calculate_psi(
        reference,
        current,
        bins=10
    ):

        reference = pd.Series(
            reference
        ).dropna()

        current = pd.Series(
            current
        ).dropna()

        if len(reference) == 0 or len(current) == 0:

            return None

        # Reference-derived numeric bin edges
        quantiles = np.linspace(
            0,
            1,
            bins + 1
        )

        edges = np.unique(
            reference.quantile(
                quantiles
            ).to_numpy()
        )

        if len(edges) < 3:

            minimum = reference.min()

            maximum = reference.max()

            if minimum == maximum:

                edges = np.array([
                    minimum - 0.5,
                    maximum + 0.5
                ])

            else:

                edges = np.linspace(
                    minimum,
                    maximum,
                    bins + 1
                )

        # Extend the outer edges to include current extremes
        edges[0] = -np.inf

        edges[-1] = np.inf

        reference_counts = np.histogram(
            reference,
            bins=edges
        )[0]

        current_counts = np.histogram(
            current,
            bins=edges
        )[0]

        epsilon = 1e-6

        reference_percent = (
            reference_counts
            / max(
                reference_counts.sum(),
                1
            )
        )

        current_percent = (
            current_counts
            / max(
                current_counts.sum(),
                1
            )
        )

        reference_percent = np.clip(
            reference_percent,
            epsilon,
            None
        )

        current_percent = np.clip(
            current_percent,
            epsilon,
            None
        )

        psi = np.sum(
            (
                current_percent
                - reference_percent
            )
            * np.log(
                current_percent
                / reference_percent
            )
        )

        return float(psi)

    # --------------------------------------------------------
    # CATEGORICAL DRIFT
    # --------------------------------------------------------

    @staticmethod
    def calculate_categorical_drift(
        reference,
        current
    ):

        reference = (
            reference.fillna(
                "__MISSING__"
            )
            .astype(str)
        )

        current = (
            current.fillna(
                "__MISSING__"
            )
            .astype(str)
        )

        categories = set(
            reference.unique()
        ).union(
            set(current.unique())
        )

        if not categories:

            return None

        reference_distribution = (
            reference.value_counts(
                normalize=True
            )
        )

        current_distribution = (
            current.value_counts(
                normalize=True
            )
        )

        score = 0.0

        epsilon = 1e-6

        for category in categories:

            ref_value = max(
                reference_distribution.get(
                    category,
                    0
                ),
                epsilon
            )

            current_value = max(
                current_distribution.get(
                    category,
                    0
                ),
                epsilon
            )

            score += (
                current_value
                - ref_value
            ) * np.log(
                current_value
                / ref_value
            )

        return float(
            score
        )

    # --------------------------------------------------------
    # DATA QUALITY
    # --------------------------------------------------------

    def check_data_quality(
        self,
        current
    ):

        records = []

        for column in current.columns:

            missing_count = int(
                current[column].isna().sum()
            )

            missing_percentage = (
                missing_count
                / max(
                    len(current),
                    1
                )
            )

            records.append({
                "column": column,
                "total_records": len(current),
                "missing_count": missing_count,
                "missing_percentage": round(
                    missing_percentage * 100,
                    2
                ),
            })

            if (
                missing_percentage
                >= MISSING_WARNING_THRESHOLD
            ):

                self.alerts.append({
                    "alert_type": "DATA_QUALITY",
                    "feature": column,
                    "severity": "WARNING",
                    "value": round(
                        missing_percentage * 100,
                        2
                    ),
                    "message": (
                        f"Missing data in {column} "
                        f"exceeds threshold"
                    ),
                })

        # Duplicate IDs
        if "ticket_id" in current.columns:

            duplicate_count = int(
                current[
                    "ticket_id"
                ].duplicated().sum()
            )

            records.append({
                "column": "ticket_id_duplicates",
                "total_records": len(current),
                "missing_count": duplicate_count,
                "missing_percentage": round(
                    duplicate_count
                    / max(
                        len(current),
                        1
                    )
                    * 100,
                    2
                ),
            })

            if duplicate_count > 0:

                self.alerts.append({
                    "alert_type": "DATA_QUALITY",
                    "feature": "ticket_id",
                    "severity": "WARNING",
                    "value": duplicate_count,
                    "message": (
                        "Duplicate ticket IDs detected"
                    ),
                })

        return pd.DataFrame(
            records
        )

    # --------------------------------------------------------
    # FEATURE DRIFT
    # --------------------------------------------------------

    def monitor_feature_drift(
        self,
        reference,
        current
    ):

        records = []

        common_columns = (
            set(reference.columns)
            .intersection(
                set(current.columns)
            )
        )

        excluded = {
            "ticket_id",
            "confidence",
        }

        for column in sorted(
            common_columns
        ):

            if column in excluded:

                continue

            if (
                pd.api.types.is_numeric_dtype(
                    reference[column]
                )
                and pd.api.types.is_numeric_dtype(
                    current[column]
                )
            ):

                score = self.calculate_psi(
                    reference[column],
                    current[column]
                )

                method = "PSI"

            else:

                score = (
                    self.calculate_categorical_drift(
                        reference[column],
                        current[column]
                    )
                )

                method = "Categorical PSI-like"

            if score is None:

                severity = "UNKNOWN"

            elif score >= PSI_CRITICAL_THRESHOLD:

                severity = "CRITICAL"

            elif score >= PSI_WARNING_THRESHOLD:

                severity = "WARNING"

            else:

                severity = "NORMAL"

            records.append({
                "feature": column,
                "method": method,
                "drift_score": round(
                    score,
                    6
                ) if score is not None else None,
                "severity": severity,
            })

            if severity in [
                "WARNING",
                "CRITICAL",
            ]:

                self.alerts.append({
                    "alert_type": "DATA_DRIFT",
                    "feature": column,
                    "severity": severity,
                    "value": score,
                    "message": (
                        f"Drift detected in feature {column}"
                    ),
                })

        return pd.DataFrame(
            records
        )

    # --------------------------------------------------------
    # PREDICTION DRIFT
    # --------------------------------------------------------

    def monitor_predictions(
        self,
        reference,
        current
    ):

        if (
            "predicted_priority"
            not in reference.columns
            or "predicted_priority"
            not in current.columns
        ):

            return pd.DataFrame()

        ref_distribution = (
            reference[
                "predicted_priority"
            ]
            .value_counts(
                normalize=True
            )
        )

        current_distribution = (
            current[
                "predicted_priority"
            ]
            .value_counts(
                normalize=True
            )
        )

        classes = sorted(
            set(
                ref_distribution.index
            ).union(
                set(
                    current_distribution.index
                )
            )
        )

        records = []

        for priority in classes:

            reference_percentage = (
                ref_distribution.get(
                    priority,
                    0
                )
                * 100
            )

            current_percentage = (
                current_distribution.get(
                    priority,
                    0
                )
                * 100
            )

            change = (
                current_percentage
                - reference_percentage
            )

            records.append({
                "priority": priority,
                "reference_percentage": round(
                    reference_percentage,
                    2
                ),
                "current_percentage": round(
                    current_percentage,
                    2
                ),
                "change_percentage_points": round(
                    change,
                    2
                ),
            })

        return pd.DataFrame(
            records
        )

    # --------------------------------------------------------
    # CONFIDENCE MONITORING
    # --------------------------------------------------------

    def monitor_confidence(
        self,
        current
    ):

        if "confidence" not in current.columns:

            return None

        confidence = (
            pd.to_numeric(
                current[
                    "confidence"
                ],
                errors="coerce"
            )
            .dropna()
        )

        if len(confidence) == 0:

            return None

        average_confidence = (
            confidence.mean()
        )

        if (
            average_confidence
            < CONFIDENCE_WARNING_THRESHOLD
        ):

            self.alerts.append({
                "alert_type": "LOW_CONFIDENCE",
                "feature": "confidence",
                "severity": "WARNING",
                "value": average_confidence,
                "message": (
                    "Average prediction confidence "
                    "below threshold"
                ),
            })

        return {
            "average_confidence": round(
                float(
                    average_confidence
                ),
                4
            ),

            "minimum_confidence": round(
                float(
                    confidence.min()
                ),
                4
            ),

            "maximum_confidence": round(
                float(
                    confidence.max()
                ),
                4
            ),

            "low_confidence_count": int(
                (
                    confidence
                    < CONFIDENCE_WARNING_THRESHOLD
                ).sum()
            ),
        }

    # --------------------------------------------------------
    # RUN MONITORING
    # --------------------------------------------------------

    def run_monitoring(
        self,
        reference,
        current
    ):

        print("\nRUNNING DATA QUALITY CHECKS")

        quality = (
            self.check_data_quality(
                current
            )
        )

        print(
            "Data quality checks completed"
        )

        print("\nRUNNING FEATURE DRIFT CHECKS")

        drift = (
            self.monitor_feature_drift(
                reference,
                current
            )
        )

        print(
            "Feature drift analysis completed"
        )

        print("\nMONITORING PREDICTION DISTRIBUTION")

        prediction_drift = (
            self.monitor_predictions(
                reference,
                current
            )
        )

        print(
            "Prediction distribution monitoring completed"
        )

        print("\nMONITORING MODEL CONFIDENCE")

        confidence = (
            self.monitor_confidence(
                current
            )
        )

        print(
            "Confidence monitoring completed"
        )

        alerts = pd.DataFrame(
            self.alerts
        )

        return {
            "quality": quality,
            "drift": drift,
            "prediction_drift": prediction_drift,
            "confidence": confidence,
            "alerts": alerts,
        }

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    def save_reports(
        self,
        results,
        reference,
        current
    ):

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        results["quality"].to_csv(
            QUALITY_REPORT,
            index=False
        )

        results["drift"].to_csv(
            DRIFT_REPORT,
            index=False
        )

        results[
            "prediction_drift"
        ].to_csv(
            PREDICTION_REPORT,
            index=False
        )

        results[
            "alerts"
        ].to_csv(
            ALERT_REPORT,
            index=False
        )

        report = {
            "generated_at": datetime.now().isoformat(),

            "reference_records": len(
                reference
            ),

            "current_records": len(
                current
            ),

            "feature_drift": (
                results[
                    "drift"
                ].to_dict(
                    orient="records"
                )
            ),

            "data_quality": (
                results[
                    "quality"
                ].to_dict(
                    orient="records"
                )
            ),

            "prediction_drift": (
                results[
                    "prediction_drift"
                ].to_dict(
                    orient="records"
                )
            ),

            "confidence": results[
                "confidence"
            ],

            "alerts": (
                results[
                    "alerts"
                ].to_dict(
                    orient="records"
                )
            ),
        }

        with open(
            JSON_REPORT,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                default=str
            )

        # Summary
        with open(
            SUMMARY_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                "MODEL MONITORING SUMMARY\n"
            )

            file.write("=" * 75 + "\n\n")

            file.write(
                f"Generated: "
                f"{datetime.now()}\n"
            )

            file.write(
                f"Reference records: "
                f"{len(reference)}\n"
            )

            file.write(
                f"Current records: "
                f"{len(current)}\n\n"
            )

            file.write(
                "FEATURE DRIFT SUMMARY\n"
            )

            file.write("-" * 75 + "\n")

            for _, row in (
                results[
                    "drift"
                ].iterrows()
            ):

                file.write(
                    f"{row['feature']}: "
                    f"{row['drift_score']} "
                    f"({row['severity']})\n"
                )

            file.write("\n")

            file.write(
                f"Total alerts: "
                f"{len(results['alerts'])}\n"
            )

            if results["confidence"]:

                file.write(
                    f"Average confidence: "
                    f"{results['confidence']['average_confidence']}\n"
                )

            file.write("\nALERTS\n")

            for _, alert in (
                results[
                    "alerts"
                ].iterrows()
            ):

                file.write(
                    f"[{alert['severity']}] "
                    f"{alert['alert_type']} - "
                    f"{alert['feature']}: "
                    f"{alert['message']}\n"
                )

            file.write("\n")

            file.write(
                "IMPORTANT: Data drift does not necessarily "
                "mean model performance has degraded. "
                "Actual performance should be monitored "
                "using labeled outcomes when available.\n"
            )

        print("\nREPORTS SAVED")

        print(f"Drift report: {DRIFT_REPORT}")

        print(f"Quality report: {QUALITY_REPORT}")

        print(f"Prediction report: {PREDICTION_REPORT}")

        print(f"Alert report: {ALERT_REPORT}")

        print(f"JSON report: {JSON_REPORT}")

        print(f"Summary: {SUMMARY_FILE}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")

    print("=" * 75)

    print(
        "MODULE 27 - MODEL QUALITY MONITORING"
    )

    print("=" * 75)

    engine = ModelMonitoringEngine()

    reference, current = (
        engine.load_data()
    )

    # Small sample check
    if (
        len(reference) < MINIMUM_SAMPLE_SIZE
        or len(current) < MINIMUM_SAMPLE_SIZE
    ):

        warnings.warn(
            "Monitoring sample is small. "
            "Drift results may not be statistically reliable."
        )

    results = (
        engine.run_monitoring(
            reference,
            current
        )
    )

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    print("\nFEATURE DRIFT RESULTS")

    print("=" * 100)

    if not results["drift"].empty:

        print(
            results[
                "drift"
            ].to_string(
                index=False
            )
        )

    print("\nDATA QUALITY RESULTS")

    print("=" * 100)

    print(
        results[
            "quality"
        ].to_string(
            index=False
        )
    )

    print("\nPREDICTION DISTRIBUTION")

    print("=" * 100)

    if not results[
        "prediction_drift"
    ].empty:

        print(
            results[
                "prediction_drift"
            ].to_string(
                index=False
            )
        )

    print("\nMONITORING ALERTS")

    print("=" * 100)

    if results[
        "alerts"
    ].empty:

        print(
            "No alerts generated."
        )

    else:

        print(
            results[
                "alerts"
            ].to_string(
                index=False
            )
        )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    engine.save_reports(
        results,
        reference,
        current
    )

    # --------------------------------------------------------
    # COMPLETE
    # --------------------------------------------------------

    print("\n")

    print("=" * 75)

    print(
        "MODULE 27 FINISHED SUCCESSFULLY"
    )

    print("=" * 75)

    print(
        f"Reference records: {len(reference)}"
    )

    print(
        f"Current records: {len(current)}"
    )

    print(
        f"Alerts generated: {len(results['alerts'])}"
    )


if __name__ == "__main__":

    main()