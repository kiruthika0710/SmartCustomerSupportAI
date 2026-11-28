# Technology Stack

## Project

Smart Customer Support Ticket Prioritization,
SLA Risk Prediction & Intelligent Routing System

## 1. Programming Language

Python 3.12

Python will be used for:

- Data processing
- Exploratory data analysis
- Feature engineering
- Machine learning
- Backend APIs
- Database integration
- Testing

## 2. Development Environment

- Visual Studio Code
- Python 3.12
- PowerShell
- Git
- GitHub

## 3. Data Processing

Libraries:

- Pandas
- NumPy

Purpose:

- Read datasets
- Inspect records
- Clean missing values
- Remove duplicates
- Validate data
- Prepare features

## 4. Data Visualization

Libraries:

- Matplotlib
- Seaborn

Purpose:

- Ticket distribution charts
- Priority analysis
- Category analysis
- SLA analysis
- Model evaluation plots

## 5. Machine Learning

Library:

- Scikit-learn

Models to investigate:

- Logistic Regression
- Decision Tree
- Random Forest
- Linear Support Vector Machine
- Gradient Boosting

Evaluation:

- Accuracy
- Precision
- Recall
- F1-score
- Macro F1-score
- ROC-AUC where appropriate
- Confusion matrix

## 6. Natural Language Processing

Approach:

- Text cleaning
- Tokenization where appropriate
- TF-IDF vectorization
- Text feature extraction

Library:

- Scikit-learn

## 7. Backend

Framework:

- FastAPI

Supporting technology:

- Pydantic
- Uvicorn

Purpose:

- Accept ticket data
- Validate API requests
- Run trained models
- Return predictions
- Store prediction results

## 8. Database

Database:

- PostgreSQL

ORM:

- SQLAlchemy

Purpose:

- Store tickets
- Store predictions
- Store SLA information
- Store feedback
- Store user information
- Store prediction history

## 9. Frontend

Framework:

- Streamlit

Purpose:

- Ticket submission form
- Prediction results
- Ticket queue
- Priority filtering
- SLA-risk monitoring
- Analytics

## 10. Testing

Framework:

- Pytest

Testing areas:

- Data validation
- Feature engineering
- Model predictions
- API endpoints
- Database operations
- Integration tests

## 11. Explainability

Tool:

- SHAP (optional)

Purpose:

- Explain important model features
- Support model transparency
- Analyze predictions

## 12. MLOps

Tools:

- MLflow
- DVC (optional)
- Evidently (optional)

Purpose:

- Experiment tracking
- Model version management
- Data versioning
- Data drift monitoring

## 13. Deployment

Tool:

- Docker
- Docker Compose

Purpose:

- Package backend
- Package dashboard
- Run PostgreSQL
- Simplify application startup

## 14. API Documentation

FastAPI Swagger UI.

Development endpoint:

http://127.0.0.1:8000/docs

## 15. Technology Selection Summary

Python is selected as the primary language because of
its data science and machine learning ecosystem.

Scikit-learn is selected for practical classification
and evaluation.

FastAPI is selected for the backend because it supports
typed API development and automatic API documentation.

PostgreSQL is selected for structured ticket storage.

Streamlit is selected for fast dashboard development.

Docker is selected for reproducible deployment.

## 16. Development Principle

The project will be implemented incrementally.

Core functionality will be developed and tested first.

Advanced MLOps and monitoring tools will be added
only after the main application is functional.