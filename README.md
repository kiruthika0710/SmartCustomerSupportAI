# Smart Customer Support AI

## Ticket Prioritization, SLA Risk Prediction & Intelligent Team Routing

---

## 1. Project Overview

Smart Customer Support AI is a machine-learning-enabled customer support platform designed to assist support teams with ticket prioritization, SLA risk assessment, and intelligent team routing.

The platform provides a REST API built with FastAPI and integrates machine learning inference, database persistence, API-key authentication, role-based authorization, monitoring endpoints, and Docker-based deployment.

The primary objective is to help customer support teams identify important tickets, assess potential SLA risks, and recommend appropriate support teams.

## 2. Project Objectives

- Automate support ticket priority prediction.
- Assess the risk of violating Service Level Agreements (SLAs).
- Recommend suitable support teams for incoming tickets.
- Provide a centralized API for ticket prediction operations.
- Maintain prediction history in a database.
- Support versioned machine learning model management.
- Secure API access using authentication and role-based authorization.
- Provide health monitoring and operational visibility.

## 3. Implemented Capabilities

| Feature | Description |
|---|---|
| Priority Prediction | Predicts ticket priority using a registered machine learning model. |
| SLA Risk Assessment | Evaluates SLA risk using ticket timing and workload information. |
| Team Recommendation | Recommends appropriate support teams. |
| Combined Prediction | Provides an integrated prediction operation. |
| Prediction History | Stores prediction records in the configured database. |
| Model Registry | Supports versioned model artifacts and a latest-version pointer. |
| API Authentication | Uses API keys through the `X-API-Key` header. |
| Role-Based Authorization | Supports ADMIN, SUPPORT_AGENT, and ANALYST roles. |
| Health Monitoring | Provides liveness, readiness, and diagnostic endpoints. |
| Prediction Monitoring | Exposes monitoring metrics and an administrative reset endpoint. |
| Automated Testing | Includes a pytest-based test suite. |

**Implementation note:** The current registered machine learning classifier is the priority prediction model. Separate category and severity classifiers and a fully implemented dashboard should not be assumed to be available in the current deployment.

## 4. Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.12 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Backend Framework | FastAPI |
| API Server | Uvicorn |
| Data Validation | Pydantic |
| Database | PostgreSQL |
| ORM | SQLAlchemy |
| Database Driver | Psycopg |
| Testing | Pytest, HTTPX |
| Containerization | Docker |
| Container Orchestration | Docker Compose |
| Version Control | Git and GitHub |

## 5. Project Structure

```text
SmartCustomerSupportAI/
│
├── src/
│   ├── api/
│   ├── core/
│   ├── data/
│   ├── database/
│   ├── features/
│   ├── feedback/
│   ├── models/
│   ├── monitoring/
│   └── pipelines/
│
├── data/
│   ├── raw/
│   └── processed/
│       └── model_ready/
│           └── feature_names.csv
│
├── models/
│   ├── registry/
│   │   └── priority_model/
│   │       ├── latest.json
│   │       ├── registry.csv
│   │       ├── v001/
│   │       └── v002/
│   │
│   └── preprocessing/
│       ├── preprocessor.joblib
│       └── priority_label_encoder.joblib
│
├── docs/
│   ├── dataset_selection.md
│   ├── problem_statement.md
│   ├── project_charter.md
│   ├── project_scope.md
│   ├── system_architecture.md
│   └── technology_stack.md
│
├── reports/
├── tests/
│
├── Dockerfile
├── docker-compose.yml
├── docker-entrypoint.sh
├── requirements.txt
├── requirements-docker.txt
├── .env.example
├── .gitignore
└── README.md
```

## 6. Prerequisites

Install the following software:

- Python 3.12
- PostgreSQL 18 or a compatible version
- Git
- PowerShell or another terminal
- Docker Desktop (optional, for container deployment)

## 7. Installation and Local Setup

### 7.1 Clone the repository

Replace the placeholder with your actual repository URL.

```powershell
git clone <YOUR_REPOSITORY_URL>
cd SmartCustomerSupportAI
```

### 7.2 Create a virtual environment

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 7.3 Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 7.4 Configure environment variables

Create a local environment file:

```powershell
Copy-Item .env.example .env
```

Configure the following variables in `.env`:

- `API_KEY_ADMIN`
- `API_KEY_AGENT`
- `API_KEY_ANALYST`
- `DATABASE_URL`

Use unique API keys and a secure database password. Never commit `.env` to Git or expose its secret values.

For a local PostgreSQL database, use this connection string format:

```text
postgresql+psycopg://postgres:YOUR_PASSWORD@localhost:5432/smart_customer_support
```

Replace `YOUR_PASSWORD` with your PostgreSQL password. URL-encode special characters when necessary.

### 7.5 Verify required model artifacts

The application requires the following model and preprocessing files:

```text
models/registry/priority_model/latest.json
models/registry/priority_model/v002/model.joblib
models/preprocessing/preprocessor.joblib
models/preprocessing/priority_label_encoder.joblib
data/processed/model_ready/feature_names.csv
```

**Important:** The current `.gitignore` rules exclude model artifacts and most processed data. A fresh Git clone may therefore not contain these required files.

Restore the correct artifacts before starting the application.

### 7.6 Initialize the database

```powershell
python -m src.database.database_setup
```

### 7.7 Start the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

### 7.8 Access the application

Once the server is running:

| Resource | URL |
|---|---|
| API Root | http://127.0.0.1:8000/ |
| API Documentation | http://127.0.0.1:8000/docs |
| ReDoc Documentation | http://127.0.0.1:8000/redoc |
| Health Check | http://127.0.0.1:8000/health |
| Liveness Check | http://127.0.0.1:8000/health/live |

## 8. Docker Deployment

The application supports containerized deployment using Docker Compose.

### 8.1 Configure environment variables

Ensure `.env` contains:

- `API_KEY_ADMIN`
- `API_KEY_AGENT`
- `API_KEY_ANALYST`
- `POSTGRES_PASSWORD`

Use secure values for all credentials.

### 8.2 Build and start containers

```powershell
docker compose up --build -d
```

### 8.3 Check container status

```powershell
docker compose ps
```

### 8.4 View API logs

```powershell
docker compose logs -f api
```

### 8.5 Access the Dockerized API

| Resource | URL |
|---|---|
| API | http://localhost:8001 |
| API Documentation | http://localhost:8001/docs |
| Health Check | http://localhost:8001/health/live |

### 8.6 Docker port configuration

| Service | Container Port | Host Port |
|---|---:|---:|
| FastAPI | 8000 | 8001 |
| PostgreSQL | 5432 | 5434 |

Docker Compose uses a PostgreSQL service hostname for internal container-to-container communication.

### 8.7 Stop containers

```powershell
docker compose down
```

**Database warning:** PostgreSQL data is stored in a named Docker volume. Running `docker compose down -v` removes that volume and deletes its stored database data. Use it only when you intentionally want to remove the database volume.

## 9. API Reference

The API provides endpoints for prediction, health monitoring, metadata, and operational monitoring.

### 9.1 Available endpoints

| Method | Endpoint | Access |
|---|---|---|
| GET | `/` | Public |
| GET | `/health` | Public |
| GET | `/health/live` | Public |
| GET | `/health/ready` | Public |
| GET | `/health/diagnostics` | ADMIN, ANALYST |
| GET | `/api/v1/info` | Public |
| POST | `/api/v1/predict/priority` | ADMIN, SUPPORT_AGENT, ANALYST |
| POST | `/api/v1/predict/sla-risk` | ADMIN, SUPPORT_AGENT, ANALYST |
| POST | `/api/v1/predict/team` | ADMIN, SUPPORT_AGENT, ANALYST |
| POST | `/api/v1/predict/all` | ADMIN, SUPPORT_AGENT, ANALYST |
| GET | `/api/v1/metadata` | Public |
| GET | `/api/v1/monitoring/metrics` | ADMIN, ANALYST |
| POST | `/api/v1/monitoring/reset` | ADMIN |

### 9.2 Authentication

Protected endpoints require an API key in the HTTP request header.

```text
X-API-Key: YOUR_API_KEY
```

Supported roles:

| Role | Description |
|---|---|
| ADMIN | Administrative and monitoring access |
| SUPPORT_AGENT | Support ticket prediction access |
| ANALYST | Prediction and monitoring access |

The application uses API-key validation and role-based authorization to control access.

### 9.3 Priority prediction request

Endpoint:

```text
POST /api/v1/predict/priority
```

Example PowerShell request:

```powershell
$headers = @{
    "X-API-Key" = "YOUR_API_KEY"
}

$body = @{
    ticket_id = "TICKET-001"
    ticket_text = "The customer cannot access the payment portal."
    customer_type = "Regular"
    channel = "Email"
    sla_target_hours = 24
    elapsed_hours = 4
    paused_hours = 0
    team_workload = 50
    reopen_count = 0
    issue_complexity_score = 5
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/api/v1/predict/priority" `
    -Method Post `
    -Headers $headers `
    -ContentType "application/json" `
    -Body $body
```

The API returns prediction information, including the predicted priority, confidence, prediction method, model version where available, probabilities, and explanation.

Response values depend on the supplied ticket and loaded model.

## 10. Machine Learning Model and Registry

The project uses a versioned model registry for managing priority prediction artifacts.

### 10.1 Current registered model

| Property | Value |
|---|---|
| Model Name | `smart_customer_support_priority_model` |
| Latest Version | `v002` |
| Algorithm | RandomForestClassifier |
| Feature Count | 30 |
| Artifact | `model.joblib` |
| Model Status | REGISTERED |
| Model Size | Approximately 76.82 MB |

### 10.2 Model registry structure

```text
models/
└── registry/
    └── priority_model/
        ├── latest.json
        ├── registry.csv
        ├── v001/
        │   ├── model.joblib
        │   └── manifest.json
        └── v002/
            ├── model.joblib
            └── manifest.json
```

The registry maintains version information and a latest-version reference.

### 10.3 Preprocessing artifacts

The application also requires:

- `preprocessor.joblib`
- `priority_label_encoder.joblib`
- `feature_names.csv`

These artifacts support consistent feature preparation and prediction.

## 11. Testing

The project includes automated tests covering application components and API behavior.

The test suite includes areas such as:

- API endpoint behavior
- Authentication and authorization
- Input validation
- Prediction operations
- Model loading and registry behavior
- Database interactions
- Monitoring
- Audit logging
- Application configuration

Run the test suite using:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

**Previously verified test result:** 205 tests passed with no warnings after the warning-cleanup work.

This is a recorded test result from the development environment, not a guarantee that all tests will pass on every fresh installation.

## 12. Model Evaluation

The project evaluates model performance using classification metrics.

### 12.1 Evaluation results

The recorded final evaluation for the baseline Random Forest priority model is:

| Metric | Test Result |
|---|---:|
| Accuracy | 0.368333 |
| Macro Precision | 0.358326 |
| Macro Recall | 0.377825 |
| Macro F1-score | 0.348572 |
| Weighted Precision | 0.388500 |
| Weighted Recall | 0.368333 |
| Weighted F1-score | 0.359803 |

Test dataset size: **225,000 records**.

### 12.2 Evaluation considerations

The evaluation results indicate that priority prediction remains a challenging classification task.

The metrics should be interpreted carefully, especially when considering class imbalance and differences in class-wise performance.

Further improvements should focus on:

- Improving minority-class prediction.
- Feature engineering.
- Hyperparameter optimization.
- Class imbalance handling.
- More representative training data.
- Model comparison and validation.
- Monitoring performance after deployment.

The recorded evaluation results should be treated as the reference results rather than relying on isolated or misleading metric outputs.

## 13. Data and Project Limitations

The project has the following limitations:

1. The available dataset contains synthetic support ticket data.
2. Model performance may not represent real-world customer support performance.
3. Priority classification performance requires further improvement.
4. Model artifacts must be restored separately when they are not included in the Git repository.
5. The current implementation should not be considered a fully validated production system.
6. Independent category and severity classifiers and a complete dashboard are not established as implemented features.

Real-world deployment would require validation using representative organizational support-ticket data, operational testing, and appropriate security review.

## 14. Security Considerations

The project includes several application security measures:

- API-key authentication.
- Role-based access control.
- Secret-based configuration.
- Constant-time API-key comparison.
- Authentication and authorization audit events.
- Input validation using Pydantic.
- Environment-based database configuration.

Security recommendations:

- Never commit `.env` files.
- Use unique API keys for each role.
- Store production credentials in a secure secrets manager.
- Use HTTPS in production.
- Restrict database network access.
- Rotate API keys periodically.
- Review audit logs.
- Avoid exposing sensitive ticket information in application logs.

## 15. Documentation

Additional project documentation is available in the `docs/` directory.

| Document | Description |
|---|---|
| `dataset_selection.md` | Dataset selection information |
| `problem_statement.md` | Problem definition |
| `project_charter.md` | Project charter |
| `project_scope.md` | Project scope |
| `system_architecture.md` | System architecture |
| `technology_stack.md` | Technology stack details |

## 16. Future Enhancements

Potential future improvements include:

- Improved priority classification performance.
- Independent ticket category and severity prediction.
- More advanced SLA breach prediction.
- Enhanced intelligent team-routing logic.
- Explainable machine learning predictions.
- Active learning and human-in-the-loop feedback.
- Model drift detection.
- Automated model retraining.
- A dedicated analytics dashboard.
- Improved production deployment and observability.
- Real-world dataset validation.

These are proposed enhancements and should not be interpreted as completed functionality.

## 17. Project Status

The project has an implemented FastAPI backend, machine learning priority inference, registered model artifacts, database integration, API security, monitoring endpoints, Docker configuration, and automated tests.

The recorded development test suite has passed 205 tests.

Model performance, real-world validation, artifact distribution, and further production-readiness improvements remain areas for continued work.

---

## Author

**Smart Customer Support AI**

Ticket Prioritization, SLA Risk Prediction & Intelligent Team Routing
