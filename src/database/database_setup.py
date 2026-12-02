
"""
MODULE 38
DATABASE INITIALIZATION SCRIPT

Tasks:
1. Create database tables.
2. Verify database connection.
3. Display database information.
4. Display registered tables.
"""

from sqlalchemy import inspect

from src.database.database import (
    engine,
    create_tables,
    database_health_check,
    get_database_info,
)


# ============================================================
# 1. HEADER
# ============================================================

def print_header():

    print("=" * 75)
    print("MODULE 38 - DATABASE INTEGRATION & PERSISTENT STORAGE")
    print("=" * 75)


# ============================================================
# 2. INITIALIZE DATABASE
# ============================================================

def initialize_database():

    print("\n[STEP 1] Creating database tables...")

    create_tables()

    print("[SUCCESS] Database tables created.")


# ============================================================
# 3. CHECK CONNECTION
# ============================================================

def check_connection():

    print("\n[STEP 2] Checking database connection...")

    result = database_health_check()

    print(f"[INFO] Status: {result['status']}")
    print(f"[INFO] Database: {result['database']}")
    print(f"[INFO] Message: {result['message']}")

    if result["status"] != "healthy":

        raise RuntimeError(
            "Database connection check failed."
        )


# ============================================================
# 4. DISPLAY DATABASE INFORMATION
# ============================================================

def display_database_information():

    print("\n[STEP 3] Database information...")

    info = get_database_info()

    for key, value in info.items():

        print(
            f"[INFO] {key}: {value}"
        )


# ============================================================
# 5. DISPLAY TABLES
# ============================================================

def display_tables():

    print("\n[STEP 4] Inspecting database tables...")

    inspector = inspect(engine)

    tables = inspector.get_table_names()

    if not tables:

        print("[WARNING] No tables found.")

        return

    for table_name in tables:

        print(
            f"[TABLE] {table_name}"
        )


# ============================================================
# 6. MAIN
# ============================================================

def main():

    print_header()

    try:

        initialize_database()

        check_connection()

        display_database_information()

        display_tables()

        print("\n" + "=" * 75)
        print("MODULE 38 COMPLETED SUCCESSFULLY")
        print("=" * 75)

    except Exception as error:

        print("\n[ERROR] Database initialization failed.")

        print(
            f"[DETAIL] {error}"
        )

        raise


# ============================================================
# 7. EXECUTION
# ============================================================

if __name__ == "__main__":

    main()
