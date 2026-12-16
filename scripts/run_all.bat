@echo off
REM Run from the qroute folder with the virtual environment already created.
start "Q-Route backend" cmd /k ".venv\Scripts\activate && cd backend && uvicorn app.main:app --port 8000"
start "Q-Route dashboard" cmd /k ".venv\Scripts\activate && streamlit run frontend\streamlit_app.py"
