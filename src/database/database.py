
"""
MODULE 38
DATABASE CONNECTION AND SESSION MANAGEMENT

Responsibilities:
- Configure SQLAlchemy database engine
- Support SQLite and other configured database URLs
- Create database sessions
- Provide dependency-compatible session management
- Initialize database tables
- Perform database health checks
"""

from pathlib import Path
from contextlib import contextmanager

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker, DeclarativeBase

from src.core.config import settings

# ============================================================
# 1. DATABASE CONFIGURATION
# ============================================================

DATABASE_URL = settings.database_url.get_secret_value()

database_url_object = make_url(DATABASE_URL)

# Create parent directory for SQLite databases.
if database_url_object.drivername.startswith("sqlite"):

    sqlite_database_path = database_url_object.database

    if (
        sqlite_database_path
        and sqlite_database_path != ":memory:"
    ):

        database_path = Path(sqlite_database_path)

        if not database_path.is_absolute():
            database_path = Path.cwd() / database_path

        database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )


# ============================================================
# 2. ENGINE CONFIGURATION
# ============================================================

engine_arguments = {
    "pool_pre_ping": True,
}

if database_url_object.drivername.startswith("sqlite"):

    engine_arguments["connect_args"] = {
        "check_same_thread": False,
    }

engine = create_engine(
    DATABASE_URL,
    **engine_arguments,
)


# ============================================================
# 3. DECLARATIVE BASE
# ============================================================

class Base(DeclarativeBase):
    """
    Base class for all SQLAlchemy database models.
    """
    pass


# ============================================================
# 4. SESSION FACTORY
# ============================================================

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


# ============================================================
# 5. DATABASE SESSION DEPENDENCY
# ============================================================

def get_db():
    """
    Provides a database session.

    Suitable for FastAPI dependency injection.
    """

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()


# ============================================================
# 6. CONTEXT-MANAGED SESSION
# ============================================================

@contextmanager
def get_database_session():
    """
    Context-managed database session.

    Automatically commits successful transactions
    and rolls back failed transactions.
    """

    db = SessionLocal()

    try:

        yield db

        db.commit()

    except Exception:

        db.rollback()

        raise

    finally:

        db.close()


# ============================================================
# 7. CREATE DATABASE TABLES
# ============================================================

def create_tables():
    """
    Creates database tables registered with Base.
    """

    # Import models so SQLAlchemy registers them.
    from src.database import models  # noqa: F401

    Base.metadata.create_all(
        bind=engine,
    )


# ============================================================
# 8. DATABASE HEALTH CHECK
# ============================================================

def database_health_check():
    """
    Checks whether the database is reachable.
    """

    try:

        with engine.connect() as connection:

            connection.execute(
                text("SELECT 1")
            )

        return {
            "status": "healthy",
            "database": database_url_object.drivername,
            "message": "Database connection successful.",
        }

    except Exception as error:

        return {
            "status": "unhealthy",
            "database": database_url_object.drivername,
            "message": str(error),
        }


# ============================================================
# 9. DATABASE INFORMATION
# ============================================================

def get_database_info():
    """
    Returns safe database information.
    """

    return {
        "database_type": database_url_object.drivername,
        "connected": (
            database_health_check()["status"]
            == "healthy"
        ),
    }
