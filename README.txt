EduPredict AI - Student Performance Prediction System
=====================================================
Python + Streamlit + scikit-learn + Plotly (3D). Free.

RUN DIRECTLY
  Windows : double-click run.bat
  Mac/Linux: open terminal here, run:  ./run.sh
  (Needs Python 3.10+ installed from python.org. First run installs libraries.)

The app opens in your browser at http://localhost:8501
Login:  username = teacher   password = 1234   (demo login)

RUN IN VS CODE
  File > Open Folder > this folder, open the terminal and run:
    pip install -r requirements.txt
    streamlit run app.py

YOUR OWN DATA
  Add / Import page -> upload CSV with columns:
  Name,Maths,Science,English,History,Computer,Present,TotalDays
  Data is saved automatically to students.csv.

FEATURES
  Attendance %, subject-wise analysis, High/Average/Low prediction (Random Forest),
  Pass/Fail prediction (Logistic Regression), weak subjects, graphs + 3D chart,
  ranking, AI suggestions, downloadable report, teacher dashboard.
