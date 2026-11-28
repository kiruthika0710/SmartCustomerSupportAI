# System Architecture

## 1. Overview

The application follows a modular architecture.

The system contains:

1. Data processing layer.
2. Machine learning layer.
3. Backend API layer.
4. Database layer.
5. Frontend dashboard.
6. Monitoring and evaluation layer.

## 2. Architecture Diagram

```mermaid
flowchart TD
    U[Support Agent / Manager]
    UI[Streamlit Dashboard]
    API[FastAPI Backend]
    VAL[Pydantic Validation]
    ML[Machine Learning Engine]
    CAT[Category Model]
    SEV[Severity Model]
    PRI[Priority Model]
    SLA[SLA Risk Model]
    ROUTE[Team Routing Model]
    DB[(PostgreSQL Database)]
    MON[Analytics and Monitoring]

    U --> UI
    UI --> API
    API --> VAL
    VAL --> ML

    ML --> CAT
    ML --> SEV
    ML --> PRI
    ML --> SLA
    ML --> ROUTE

    ML --> API
    API --> DB
    DB --> UI
    UI --> MON