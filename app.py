"""EduPredict AI - Student Performance Prediction System (Streamlit + scikit-learn + Plotly)"""
import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="EduPredict AI", layout="wide")

SUBJ = ["Maths", "Science", "English", "History", "Computer"]
DATA = "students.csv"
LV = ["Low", "Average", "High"]


# ---------------- DATA ----------------
def sample_data():
    rng = np.random.default_rng(7)
    names = ["Aarav", "Diya", "Kabir", "Meera", "Rohan", "Sana",
             "Vikram", "Anika", "Isha", "Dev", "Neha", "Arjun"]
    rows = []
    for n in names:
        base = rng.uniform(35, 90)
        marks = np.clip(base + rng.normal(0, 12, 5), 15, 100).round()
        rows.append([n, *marks, int(rng.integers(55, 98)), 100])
    return pd.DataFrame(rows, columns=["Name", *SUBJ, "Present", "TotalDays"])


def save(df):
    df.to_csv(DATA, index=False)


# ---------------- AI MODELS (trained on synthetic data) ----------------
def features(avg, att, mn, mx):
    return np.c_[avg, att, mn, mx]


@st.cache_resource
def train_models():
    rng = np.random.default_rng(1)
    n = 2500
    ability = rng.uniform(25, 95, n)
    marks = np.clip(ability[:, None] + rng.normal(0, 10, (n, 5)), 0, 100)
    att = np.clip(0.4 * ability + rng.uniform(35, 70, n), 30, 100)
    X = features(marks.mean(1), att, marks.min(1), marks.max(1))
    score = 0.75 * marks.mean(1) + 0.25 * att + rng.normal(0, 3, n)
    level = np.where(score >= 72, 2, np.where(score >= 55, 1, 0))   # Low/Average/High
    passed = (score >= 45).astype(int)                               # Fail/Pass

    Xtr, Xte, ltr, lte, ptr, pte = train_test_split(X, level, passed, test_size=0.2, random_state=1)
    rf = RandomForestClassifier(n_estimators=150, random_state=1).fit(Xtr, ltr)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ptr)
    return rf, lr, rf.score(Xte, lte), lr.score(Xte, pte)


rf, lr, acc_level, acc_pass = train_models()


# ---------------- ANALYSIS ----------------
def analyse(df):
    d = df.copy()
    m = d[SUBJ]
    d["Total"] = m.sum(axis=1)
    d["Average"] = m.mean(axis=1)
    d["Attendance"] = d.Present / d.TotalDays * 100                       # 1) attendance %
    X = features(d.Average, d.Attendance, m.min(axis=1), m.max(axis=1))
    d["Level"] = [LV[i] for i in rf.predict(X)]                           # 3) High/Average/Low
    d["PassProb"] = lr.predict_proba(X)[:, 1] * 100                       # 4) pass probability
    d["Result"] = np.where(d.PassProb >= 50, "Pass", "Fail")
    d["Rank"] = d.Total.rank(ascending=False, method="min").astype(int)  # 7) ranking
    ca = m.mean()                                                         # 2) class average per subject
    d["Weak"] = [", ".join(s for s in SUBJ if r[s] < 50 or r[s] < ca[s] - 12)  # 5) weak subjects
                 for _, r in d.iterrows()]
    return d.sort_values("Rank").reset_index(drop=True), ca


def suggestions(r):                                                       # 8) AI suggestions
    out = []
    if r.Attendance < 75:
        out.append(f"Attendance is {r.Attendance:.1f}% (below 75%). Attend every class; it strongly affects results.")
    elif r.Attendance >= 90:
        out.append("Excellent attendance. Keep it up.")
    for s in [w for w in r.Weak.split(", ") if w]:
        out.append(f"{s} (score {int(r[s])}): practise 30-45 min daily, revise basics, solve previous papers, ask for doubt sessions.")
    if r.Result == "Fail":
        out.append("High risk of failing: arrange extra classes, a fixed study timetable and weekly tests.")
    if r.Level == "Low":
        out.append("Start with easy topics to build confidence and join a peer-study group.")
    elif r.Level == "Average":
        out.append("Close to High level: focus on the weakest subject and revise regularly.")
    else:
        out.append("Strong performer: try advanced problems, olympiads or mentor classmates.")
    return out


def report_html(r, ca, rank_total):                                       # 9) report
    rows = "".join(f"<tr><td>{s}</td><td>{int(r[s])}</td><td>{ca[s]:.1f}</td></tr>" for s in SUBJ)
    tips = "".join(f"<li>{t}</li>" for t in suggestions(r))
    return f"""<html><body style="font-family:Arial;max-width:700px;margin:auto">
<h2>Student Performance Report</h2><p><b>{r.Name}</b></p>
<table border="1" cellpadding="6" style="border-collapse:collapse;width:100%">
<tr><th>Subject</th><th>Marks</th><th>Class Avg</th></tr>{rows}</table>
<p>Total: <b>{int(r.Total)}</b> | Average: <b>{r.Average:.1f}%</b> | Rank: <b>{r.Rank}/{rank_total}</b></p>
<p>Attendance: <b>{r.Attendance:.1f}%</b></p>
<p>AI Level: <b>{r.Level}</b> | Result: <b>{r.Result}</b> ({r.PassProb:.0f}% pass probability)</p>
<p>Weak subjects: <b>{r.Weak or 'None'}</b></p><h3>AI Suggestions</h3><ul>{tips}</ul></body></html>"""


# ---------------- 3D CHART ----------------
def cube(cx, cy, h, color, name, w=0.35):
    return go.Mesh3d(
        x=[cx - w, cx - w, cx + w, cx + w] * 2, y=[cy - w, cy + w, cy + w, cy - w] * 2,
        z=[0] * 4 + [h] * 4, i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2],
        j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3], k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
        color=color, opacity=0.9, flatshading=True, hoverinfo="text", hovertext=f"{name}: {h:.0f}")


def chart3d(r, ca):                                                       # 6) 3D visualization
    col = lambda v: "#2ecc8f" if v >= 70 else "#f5b942" if v >= 50 else "#ff5d73"
    bars = [cube(j, 0, r[s], col(r[s]), s) for j, s in enumerate(SUBJ)]
    bars += [cube(j, 1.4, ca[s], "#8890c8", "Class avg " + s) for j, s in enumerate(SUBJ)]
    bars.append(cube(5.6, 0, r.Attendance, "#4aa8ff", "Attendance %"))
    fig = go.Figure(bars)
    fig.update_layout(template="plotly_dark", height=520, margin=dict(l=0, r=0, t=0, b=0), scene=dict(
        xaxis=dict(tickvals=list(range(5)) + [5.6], ticktext=SUBJ + ["Attend"], title=""),
        yaxis=dict(tickvals=[0, 1.4], ticktext=["Student", "Class"], title=""),
        zaxis=dict(range=[0, 100], title="Marks / %")))
    return fig


# ---------------- UI ----------------
if "login" not in st.session_state:
    st.session_state.login = False
if not st.session_state.login:                                            # teacher login (demo)
    st.title("Teacher Login")
    u = st.text_input("Username (teacher)")
    p = st.text_input("Password (1234)", type="password")
    if st.button("Login"):
        if u == "teacher" and p == "1234":
            st.session_state.login = True
            st.rerun()
        else:
            st.error("Wrong username or password")
    st.stop()

if "df" not in st.session_state:
    st.session_state.df = pd.read_csv(DATA) if os.path.exists(DATA) else sample_data()

page = st.sidebar.radio("Menu", ["Dashboard", "Students & Ranking", "Report & 3D", "Add / Import"])
st.sidebar.caption(f"AI accuracy - level: {acc_level:.1%}, pass/fail: {acc_pass:.1%}")
D, CA = analyse(st.session_state.df)

if page == "Dashboard":                                                   # 10) teacher dashboard
    st.title("Teacher Dashboard")
    c = st.columns(4)
    c[0].metric("Students", len(D))
    c[1].metric("Class average", f"{D.Average.mean():.1f}%")
    c[2].metric("Avg attendance", f"{D.Attendance.mean():.1f}%")
    c[3].metric("At risk (Fail)", int((D.Result == "Fail").sum()))
    fig = go.Figure([go.Bar(x=D.Name, y=D.Average, name="Average marks", marker_color="#7c5cff"),
                     go.Scatter(x=D.Name, y=D.Attendance, name="Attendance %", mode="lines+markers")])
    fig.update_layout(title="Marks & Attendance", yaxis=dict(range=[0, 100]))
    st.plotly_chart(fig, use_container_width=True)
    weak = pd.Series({s: int(D.Weak.str.contains(s).sum()) for s in SUBJ})
    st.plotly_chart(px.bar(weak, title="Students weak in each subject"), use_container_width=True)
    st.subheader("Top 5")
    st.dataframe(D[["Rank", "Name", "Total", "Level", "Result"]].head(5), hide_index=True)

elif page == "Students & Ranking":
    st.title("All Students")
    q = st.text_input("Search name")
    view = D[D.Name.str.contains(q, case=False)] if q else D
    st.dataframe(view[["Rank", "Name", *SUBJ, "Total", "Attendance", "Level", "Result", "PassProb", "Weak"]]
                 .round(1), hide_index=True, use_container_width=True)

elif page == "Report & 3D":
    name = st.selectbox("Select student", D.Name)
    r = D[D.Name == name].iloc[0]
    c = st.columns(5)
    c[0].metric("Total", int(r.Total))
    c[1].metric("Rank", f"{r.Rank}/{len(D)}")
    c[2].metric("Attendance", f"{r.Attendance:.1f}%")
    c[3].metric("AI Level", r.Level)
    c[4].metric("Pass chance", f"{r.PassProb:.0f}%")
    st.plotly_chart(chart3d(r, CA), use_container_width=True)
    st.write("**Weak subjects:**", r.Weak or "None")
    st.subheader("AI Suggestions")
    for t in suggestions(r):
        st.write("- " + t)
    st.download_button("Download report (HTML - print to PDF)", report_html(r, CA, len(D)),
                       file_name=f"{name}_report.html", mime="text/html")

else:
    st.title("Add / Import Students")
    with st.form("add"):
        n = st.text_input("Name")
        m = [st.number_input(s, 0, 100, 50) for s in SUBJ]
        pr = st.number_input("Days present", 0, 400, 80)
        tt = st.number_input("Total days", 1, 400, 100)
        if st.form_submit_button("Save student") and n:
            row = pd.DataFrame([[n, *m, pr, tt]], columns=st.session_state.df.columns)
            st.session_state.df = pd.concat([st.session_state.df, row], ignore_index=True)
            save(st.session_state.df)
            st.rerun()
    st.caption("CSV columns: Name, " + ", ".join(SUBJ) + ", Present, TotalDays")
    f = st.file_uploader("Import CSV", type="csv")
    if f is not None and st.button("Replace data with CSV"):
        st.session_state.df = pd.read_csv(f)
        save(st.session_state.df)
        st.rerun()
    if st.button("Reset sample data"):
        st.session_state.df = sample_data()
        save(st.session_state.df)
        st.rerun()
