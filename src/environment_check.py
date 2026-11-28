import sys

import numpy as np
import pandas as pd
import sklearn
import fastapi
import streamlit


def main():
    print("=" * 60)
    print("SMART CUSTOMER SUPPORT AI")
    print("ENVIRONMENT VERIFICATION")
    print("=" * 60)

    print(f"Python version: {sys.version}")
    print(f"Python executable: {sys.executable}")

    print("\nLIBRARY VERSIONS")
    print("-" * 60)

    print(f"Pandas: {pd.__version__}")
    print(f"NumPy: {np.__version__}")
    print(f"Scikit-learn: {sklearn.__version__}")
    print(f"FastAPI: {fastapi.__version__}")
    print(f"Streamlit: {streamlit.__version__}")

    print("\nBASIC DATA TEST")
    print("-" * 60)

    data = {
        "ticket_id": [101, 102, 103],
        "priority": ["High", "Medium", "Low"],
        "category": ["Technical", "Billing", "Account"],
    }

    dataframe = pd.DataFrame(data)

    print(dataframe)

    print("\nNumPy test:")
    numbers = np.array([10, 20, 30])
    print(numbers)

    print("\nENVIRONMENT SETUP SUCCESSFUL!")


if __name__ == "__main__":
    main()