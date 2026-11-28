# PROJECT CHARTER

## Project Title

Smart Customer Support Ticket Prioritization,
SLA Risk Prediction & Intelligent Routing System

---

## 1. Project Overview

This project aims to develop an intelligent customer support
ticket management system using machine learning.

The system will analyze customer support ticket information
and predict ticket category, severity, priority, SLA breach
risk, and the most appropriate support team.

The solution will combine data analysis, machine learning,
backend APIs, database management, and a dashboard to
support efficient ticket triage and management.

---

## 2. Business Problem

Customer support teams may receive hundreds or thousands
of tickets through different channels.

Manual ticket classification, prioritization, and routing
can result in:

- Delayed responses to critical tickets.
- Incorrect ticket assignment.
- Missed SLA deadlines.
- Uneven workload distribution.
- Increased manual triage effort.
- Reduced customer satisfaction.

The project addresses these challenges through automated
prediction and decision-support capabilities.

---

## 3. Project Goal

Develop an end-to-end intelligent support ticket system
that assists support teams in identifying urgent tickets,
predicting SLA breach risk, and recommending suitable teams.

---

## 4. Project Objectives

### Objective 1 – Ticket Classification

Automatically classify incoming support tickets
into appropriate issue categories.

### Objective 2 – Severity Prediction

Predict the severity of each support issue.

### Objective 3 – Priority Prediction

Assign a predicted priority level to tickets.

### Objective 4 – SLA Risk Prediction

Estimate the probability of a ticket breaching
its SLA target.

### Objective 5 – Intelligent Routing

Recommend the support team best suited
to handle the ticket.

### Objective 6 – Operational Dashboard

Provide a dashboard for ticket management,
analytics, predictions, and monitoring.

### Objective 7 – Human Review

Allow support staff to review and override
machine learning predictions.

---

## 5. Key Performance Indicators (KPIs)

Important note:

The baseline values will be measured from the dataset
and baseline models during the data and modelling phases.

The target values below are preliminary project targets.
They are not achieved results.

| KPI | Baseline | Target |
|---|---|---|
| Category Macro F1 | TBD | >= 0.70 |
| Severity Macro F1 | TBD | >= 0.70 |
| Priority Macro F1 | TBD | >= 0.70 |
| SLA Risk ROC-AUC | TBD | >= 0.75 |
| SLA Risk Recall | TBD | >= 0.70 |
| Routing Macro F1 | TBD | >= 0.70 |
| Inference Response Time | TBD | < 2 seconds |
| Data Quality | TBD | >= 95% valid records |
| Test Coverage | TBD | >= 70% for core code |
| Reproducibility | TBD | Pipeline repeatable |

Targets may be revised after dataset analysis,
baseline experiments, and feasibility assessment.

---

## 6. Machine Learning Evaluation Metrics

### Classification Tasks

Category, severity, priority, and routing models
will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Macro F1-score
- Confusion matrix

Macro F1-score will be a primary metric because
ticket classes may be imbalanced.

### SLA Risk Prediction

The SLA breach model will be evaluated using:

- ROC-AUC
- Precision
- Recall
- F1-score
- Precision-Recall AUC
- Confusion matrix
- Calibration where appropriate

SLA breach recall will be important because failing
to identify a risky ticket can be operationally costly.

### Engineering Metrics

- API response time.
- API reliability.
- Data validation success.
- Pipeline reproducibility.
- Test results.
- Dashboard usability.

---

## 7. Project Stakeholders

| Stakeholder | Responsibility |
|---|---|
| Project Developer | Develop the complete project |
| Customer Support Agent | Review tickets and predictions |
| Support Team Lead | Monitor workload and routing |
| Support Manager | Review performance and SLA metrics |
| System Administrator | Manage application access and configuration |
| Evaluator | Assess project deliverables |

---

## 8. Project Deliverables

1. Project charter.
2. Problem statement.
3. Project scope.
4. Dataset documentation.
5. Data quality report.
6. EDA report.
7. Feature engineering pipeline.
8. Machine learning models.
9. Model comparison report.
10. Model explainability.
11. FastAPI backend.
12. PostgreSQL database.
13. Streamlit dashboard.
14. Monitoring system.
15. Test suite.
16. Docker deployment.
17. README documentation.
18. Final project report.
19. Presentation slides.
20. Project demonstration.

---

## 9. Project Timeline

Duration: 30 days

### Week 1

Project foundation, planning, dataset acquisition,
validation, and initial cleaning.

### Week 2

EDA, data preparation, feature engineering,
and preprocessing pipeline.

### Week 3

Baseline models, ML model development,
comparison, and evaluation.

### Week 4

MLOps, backend, database, dashboard,
deployment, testing, and final deliverables.

---

## 10. Project Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Dataset quality problems | High | Validate and clean data |
| Data leakage | High | Leakage audit and proper splitting |
| Imbalanced labels | High | Macro metrics and class analysis |
| Weak model performance | High | Baselines and model comparison |
| Dataset does not support SLA prediction | High | Verify labels and required fields early |
| Development delays | Medium | Follow module schedule |
| API integration problems | Medium | Test endpoints incrementally |
| Docker issues | Medium | Test deployment early |
| Incorrect ML predictions | High | Human review and override |

---

## 11. Assumptions

- A suitable dataset will be selected.
- Dataset labels will support the required prediction tasks.
- The project will use Python-based ML technologies.
- The project will be developed incrementally.
- Predictions will be treated as recommendations.
- Dataset limitations will be documented honestly.
- Synthetic data, if used, will be clearly identified.

---

## 12. Success Criteria

The project is considered successful when:

1. The dataset is documented and validated.
2. Data preprocessing is reproducible.
3. All required ML tasks are implemented.
4. Models are evaluated against baselines.
5. Appropriate metrics are reported.
6. Data leakage is investigated.
7. API predictions function correctly.
8. Predictions can be saved in a database.
9. The dashboard displays ticket information and predictions.
10. Testing has been performed.
11. The application can be launched using documented instructions.
12. Report, presentation, and demo are complete.

---

## 13. Project Status

Status: In Progress

Current phase: Project Foundation

Current module: Module 2 – Project Charter