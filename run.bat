@echo off
cd /d "%~dp0"
echo === EduPredict AI: first run installs libraries (needs internet) ===
if not exist venv (
  python -m venv venv || py -m venv venv
)
call venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
pause
