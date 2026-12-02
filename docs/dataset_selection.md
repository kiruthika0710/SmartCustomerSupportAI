# Dataset Selection Report

## 1. Project
Smart Customer Support Ticket Prioritization, SLA Risk Prediction & Intelligent Routing System

## 2. Selected Dataset
Support Ticket Dataset from Hugging Face.

## 3. Dataset Repository
https://huggingface.co/datasets/s2pidape/support-ticket-dataset

## 4. Dataset Identifier
s2pidape/support-ticket-dataset

## 5. Selected Configuration
humans_only

## 6. Dataset Characteristics
The selected dataset includes support ticket descriptions, ticket categories, priority levels, assigned teams, timestamps, SLA targets, SLA breach indicators, resolution information, and customer context.

The dataset repository documents 1.5 million rows for the humans_only configuration.

## 7. License
CC BY 4.0. Attribution to the original dataset author and source will be included in project documentation.

## 8. Reason for Selection
The dataset was selected because it provides several important target variables required for the project:

- Category classification
- Priority classification
- Support team routing
- SLA breach prediction
- Ticket text analysis
- Resolution-time analysis

This allows the project to develop and evaluate multiple machine learning tasks using a common dataset.

## 9. Dataset Limitation
The dataset is synthetic. It is suitable for learning, experimentation, software development, and demonstrating an ML workflow. It cannot establish that the trained models will perform equally well on real enterprise support data.

## 10. Data Leakage Prevention
Information generated after ticket creation must not be used as an input feature for predictions that are intended to be made at ticket intake.

Post-resolution notes, actual resolution times, final SLA outcomes, and other outcome-related information will be reviewed and excluded from inappropriate prediction tasks.

## 11. Real-Time Demonstration Plan
Historical dataset records will be used for model development and evaluation.

A separate live ticket demonstration using an external ticket-like API may be developed later. The live demonstration will be clearly distinguished from the historical training dataset and will not be presented as real enterprise customer-support data.

## 12. Dataset Storage
Raw dataset:

data/raw/support_tickets_humans_only.parquet

The original dataset will be preserved in the raw data folder. Data cleaning and feature engineering will create separate processed datasets.

## 13. Source and Attribution
Source: https://huggingface.co/datasets/s2pidape/support-ticket-dataset

License: CC BY 4.0

Dataset creator's documentation identifies the data as synthetic.

## 14. Download Verification
To be completed after local download and verification.
