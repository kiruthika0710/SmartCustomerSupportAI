# Raw Dataset Documentation

## Dataset Name
Support Ticket Dataset

## Source
Hugging Face

## Dataset Repository
https://huggingface.co/datasets/s2pidape/support-ticket-dataset

## Dataset ID
s2pidape/support-ticket-dataset

## Selected Configuration
humans_only

## Dataset Split
train

## Dataset Type
Synthetic customer support ticket dataset

## License
CC BY 4.0

## Dataset Storage
support_tickets_humans_only.parquet

## Local Storage Path
data/raw/support_tickets_humans_only.parquet

## Purpose
This dataset is used for machine learning experiments related to customer support ticket classification, prioritization, SLA breach risk prediction, and support team routing.

## Important Limitations
- The dataset is synthetic and not collected from real customer support operations.
- Model performance on synthetic data does not guarantee performance on real-world support tickets.
- Features must be selected based on information available at ticket creation.
- Post-resolution information must be excluded from prediction features to prevent data leakage.
- Data quality, class imbalance, missing values, and target leakage will be investigated during subsequent modules.

## Project Usage
The dataset will be used for:
- Exploratory Data Analysis
- Data cleaning and preprocessing
- Ticket category prediction
- Priority prediction
- Team routing prediction
- SLA breach risk prediction
- Model training and evaluation
- Model explainability

## Attribution
Dataset created and hosted by the dataset author on Hugging Face.

Source: https://huggingface.co/datasets/s2pidape/support-ticket-dataset

License: CC BY 4.0

## Download Date
Record the date on which the dataset is downloaded and verified.
