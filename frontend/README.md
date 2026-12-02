# Smart Customer Support AI - Streamlit Frontend

## Run locally (Windows PowerShell)

From the project root:
```powershell
cd C:\SmartCustomerSupportAI
.\.venv\Scripts\python.exe -m pip install -r frontend\requirements.txt
.\.venv\Scripts\python.exe -m streamlit run frontend\app.py
```

Open http://localhost:8501. Keep the existing Docker backend running at http://localhost:8001.

Enter the API key configured for your local backend in the sidebar. Use an ADMIN or SUPPORT_AGENT key to access integrated predictions and team routing. Do not commit API keys or put them in source code.

The app calls the existing FastAPI endpoints; it does not implement ML or routing logic itself.
