import json
import os
import sqlite3
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.coach import get_reading_coach_nudge
from src.recommender import BookRecommender

DB_PATH = "data/reading_tracker.db"
MODELS_DIR = "models"
DENSE_GENRES = {"History", "Psychology", "Business", "Biography"}

st.set_page_config(
    page_title="AI Reading Tracker & Predictor",
    page_icon="📚",
    layout="wide",
)


# ---------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    clf = joblib.load(f"{MODELS_DIR}/classifier.joblib")
    reg = joblib.load(f"{MODELS_DIR}/regressor.joblib")
    with open(f"{MODELS_DIR}/metrics.json") as f:
        metrics = json.load(f)
    recommender = BookRecommender(DB_PATH)
    return clf, reg, metrics, recommender


def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def load_books() -> pd.DataFrame:
    conn = get_conn()
    df = pd.read_sql("SELECT * FROM books ORDER BY title", conn)
    conn.close()
    return df


def compute_consecutive_zeros(pages_list: list[int]) -> int:
    count = 0
    for p in reversed(pages_list):
        if p == 0:
            count += 1
        else:
            break
    return count


def predict_from_features(clf, reg, feature_cols: list[str], features: dict):
    X = pd.DataFrame([[features[c] for c in feature_cols]], columns=feature_cols)
    finish_prob = float(clf.predict_proba(X)[0, 1])
    days_rem = float(np.clip(reg.predict(X)[0], 0, 120))
    return finish_prob, days_rem


def get_or_create_demo_logs_table():
    conn = get_conn()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS live_checkins (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            book_id TEXT NOT NULL,
            log_date TEXT NOT NULL,
            pages_read INTEGER NOT NULL,
            status TEXT DEFAULT 'reading'
        )
        """
    )
    conn.commit()
    conn.close()


get_or_create_demo_logs_table()
clf_model, reg_model, metrics, recommender = load_artifacts()
FEATURE_COLS = metrics["feature_cols"]
books_df = load_books()

# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
st.sidebar.title("📚 Reading Tracker AI")
st.sidebar.caption("MCA Final-Year ML Project")

book_titles = books_df["title"].tolist()
selected_title = st.sidebar.selectbox("Active Book", book_titles, index=0)
book_row = books_df[books_df["title"] == selected_title].iloc[0]
book_id = str(book_row["book_id"])
page_count = int(book_row["page_count"])
genre = str(book_row["genre"])
avg_rating = float(book_row["avg_rating"])

st.sidebar.markdown(
    f"**Author:** {book_row['author']}  \n"
    f"**Genre:** {genre}  \n"
    f"**Pages:** {page_count} | **Rating:** {avg_rating:.2f}⭐"
)

# Optional live Groq API key input for viva demo
api_key_input = st.sidebar.text_input(
    "Groq API Key (optional)",
    value=os.getenv("GROQ_API_KEY", ""),
    type="password",
    help="Leave blank to use the built-in Local Rule Engine fallback.",
)

# Fetch live check-ins for the selected book
conn = get_conn()
live_df = pd.read_sql(
    "SELECT * FROM live_checkins WHERE book_id = ? ORDER BY log_date, id",
    conn,
    params=(book_id,),
)
conn.close()

# Compute current reading stats (defaults if user hasn't logged yet)
if not live_df.empty:
    live_df["log_date"] = pd.to_datetime(live_df["log_date"])
    # Sum multiple logs on the same day, then fill missing calendar days with 0
    daily_series = live_df.groupby("log_date")["pages_read"].sum()
    full_range = pd.date_range(start=daily_series.index.min(), end=daily_series.index.max(), freq="D")
    daily_series = daily_series.reindex(full_range, fill_value=0)

    pages_list = daily_series.tolist()
    total_read = min(int(sum(pages_list)), page_count)
    day_index = len(pages_list)
    avg_daily = float(np.mean(pages_list))
    recent_3d = float(np.mean(pages_list[-3:]))
    zero_ratio = float(sum(1 for p in pages_list if p == 0) / len(pages_list))
    consec_zeros = compute_consecutive_zeros(pages_list)
    # pages_list = live_df["pages_read"].tolist()
    # total_read = min(int(sum(pages_list)), page_count)
    # day_index = len(pages_list)
    # avg_daily = float(np.mean(pages_list))
    # recent_3d = float(np.mean(pages_list[-3:]))
    # zero_ratio = float(sum(1 for p in pages_list if p == 0) / len(pages_list))
    # consec_zeros = compute_consecutive_zeros(pages_list)
else:
    # Sensible starter defaults so the dashboard is immediately rich
    total_read = int(page_count * 0.30)
    day_index = 5
    avg_daily = max(12.0, round(total_read / day_index, 1))
    recent_3d = avg_daily
    zero_ratio = 0.20
    consec_zeros = 0

pages_remaining = max(0, page_count - total_read)
pct_complete = total_read / max(1, page_count)
pace_decay = min(recent_3d / (avg_daily + 1e-5), 5.0)

current_features = {
    "day_index": day_index,
    "page_count": page_count,
    "pages_remaining": pages_remaining,
    "pct_complete": pct_complete,
    "avg_rating": avg_rating,
    "is_dense_genre": 1 if genre in DENSE_GENRES else 0,
    "avg_daily_pages": avg_daily,
    "weekday_avg_pages": avg_daily * 0.9,
    "weekend_avg_pages": avg_daily * 1.25,
    "recent_3d_avg_pages": recent_3d,
    "pace_decay_ratio": pace_decay,
    "zero_day_ratio": zero_ratio,
    "consecutive_zero_days": consec_zeros,
}

finish_prob, pred_days_rem = predict_from_features(
    clf_model, reg_model, FEATURE_COLS, current_features
)
est_finish_date = date.today() + timedelta(days=int(round(pred_days_rem)))

# ---------------------------------------------------------
# Main Header & Tabs
# ---------------------------------------------------------
st.title("AI-Powered Reading Tracker & Completion Predictor")
st.caption(
    "Real Open Library metadata • Behavioral ML (XGBoost) • TF-IDF Recommender • Optional Groq Coach"
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📝 Daily Check-In",
        "📊 Prediction Dashboard",
        "🎛️ What-If Simulator",
        "✨ Next Book Picks",
    ]
)

# ---------------------------------------------------------
# TAB 1: Daily Check-In
# ---------------------------------------------------------
with tab1:
    st.subheader(f"Log Progress: {selected_title}")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Pages Read", f"{total_read} / {page_count}")
    col_b.metric("Completion", f"{pct_complete * 100:.1f}%")
    col_c.metric("Consecutive 0-Page Days", f"{consec_zeros}")

    st.progress(min(pct_complete, 1.0))

    with st.form("checkin_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        log_date = c1.date_input("Date", value=date.today())
        pages_today = c2.number_input("Pages Read Today", min_value=0, max_value=page_count, value=20, step=5)
        submitted = st.form_submit_button("Save Daily Check-In", type="primary")
        if submitted:
            status = "finished" if (total_read + pages_today >= page_count) else "reading"
            conn = get_conn()
            conn.execute(
                "INSERT INTO live_checkins (book_id, log_date, pages_read, status) VALUES (?, ?, ?, ?)",
                (book_id, log_date.isoformat(), int(pages_today), status),
            )
            conn.commit()
            conn.close()
            st.success(f"Logged {pages_today} pages for {log_date.isoformat()}!")
            st.rerun()

    if not live_df.empty:
        st.markdown("#### Your Logged Sessions")
        st.dataframe(live_df[["log_date", "pages_read", "status"]], use_container_width=True, hide_index=True)
        if st.button("Reset Logs for This Book"):
            conn = get_conn()
            conn.execute("DELETE FROM live_checkins WHERE book_id = ?", (book_id,))
            conn.commit()
            conn.close()
            st.rerun()
    else:
        st.info("No logs saved for this book yet—showing a 30% progress preview in the dashboard. Add your first check-in above!")

# ---------------------------------------------------------
# TAB 2: Prediction Dashboard
# ---------------------------------------------------------
with tab2:
    st.subheader("Live ML Completion Forecast")
    left, right = st.columns([1.2, 1])

    with left:
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(finish_prob * 100, 1),
                number={"suffix": "%"},
                title={"text": "Predicted Finish Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#1f77b4"},
                    "steps": [
                        {"range": [0, 45], "color": "#ffcccc"},
                        {"range": [45, 75], "color": "#fff3cd"},
                        {"range": [75, 100], "color": "#d4edda"},
                    ],
                },
            )
        )
        fig.update_layout(height=280, margin=dict(t=40, b=10, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)

    with right:
        m1, m2 = st.columns(2)
        m1.metric("DNF Risk", f"{(1 - finish_prob) * 100:.1f}%")
        m2.metric("Avg Daily Pace", f"{avg_daily:.1f} pages")
        m3, m4 = st.columns(2)
        m3.metric("Est. Days Left", f"{pred_days_rem:.1f} days")
        m4.metric("Target Finish Date", est_finish_date.strftime("%b %d, %Y"))

        nudge, src = get_reading_coach_nudge(
            book_title=selected_title,
            genre=genre,
            pct_complete=pct_complete,
            finish_prob=finish_prob,
            days_remaining=pred_days_rem,
            consecutive_zeros=consec_zeros,
            avg_daily_pages=avg_daily,
            api_key=api_key_input or None,
        )
        st.info(f"**🤖 Reading Coach** _({src})_\n\n{nudge}")

    st.divider()
    st.subheader("Model Benchmark Comparison (Viva Metrics)")
    col_clf, col_reg = st.columns(2)
    with col_clf:
        st.markdown(f"**Classification — Best: `{metrics['best_classifier']}`**")
        clf_df = pd.DataFrame(metrics["classification"]).T
        st.dataframe(clf_df, use_container_width=True)
    with col_reg:
        st.markdown(f"**Regression — Best: `{metrics['best_regressor']}`**")
        reg_df = pd.DataFrame(metrics["regression"]).T
        st.dataframe(reg_df, use_container_width=True)

# ---------------------------------------------------------
# TAB 3: Interactive What-If Pace Simulator
# ---------------------------------------------------------
with tab3:
    st.subheader("What-If Pace Simulator")
    st.write("Drag the sliders to see how changing your reading habit shifts your finish odds and date immediately.")

    s1, s2 = st.columns(2)
    sim_daily_pages = s1.slider("Simulated Daily Pages", min_value=0, max_value=100, value=int(round(avg_daily)))
    sim_consec_zeros = s2.slider("Simulated Consecutive Missed Days", min_value=0, max_value=12, value=int(consec_zeros))

    sim_zero_ratio = min(1.0, (sim_consec_zeros + 1) / max(1, day_index + sim_consec_zeros))
    sim_recent_3d = 0.0 if sim_consec_zeros >= 3 else float(sim_daily_pages)
    sim_decay = min(sim_recent_3d / (max(sim_daily_pages, 1.0)), 5.0)

    sim_features = dict(current_features)
    sim_features.update(
        {
            "avg_daily_pages": float(sim_daily_pages),
            "weekday_avg_pages": float(sim_daily_pages) * 0.9,
            "weekend_avg_pages": float(sim_daily_pages) * 1.25,
            "recent_3d_avg_pages": sim_recent_3d,
            "pace_decay_ratio": sim_decay,
            "zero_day_ratio": sim_zero_ratio,
            "consecutive_zero_days": sim_consec_zeros,
        }
    )

    sim_prob, sim_days = predict_from_features(clf_model, reg_model, FEATURE_COLS, sim_features)
    sim_date = date.today() + timedelta(days=int(round(sim_days)))

    r1, r2, r3 = st.columns(3)
    delta_prob = round((sim_prob - finish_prob) * 100, 1)
    r1.metric("Simulated Finish Odds", f"{sim_prob * 100:.1f}%", delta=f"{delta_prob:+.1f}%")
    r2.metric("Simulated Days Left", f"{sim_days:.1f} days", delta=f"{sim_days - pred_days_rem:+.1f} days", delta_color="inverse")
    r3.metric("Simulated Finish Date", sim_date.strftime("%b %d, %Y"))

# ---------------------------------------------------------
# TAB 4: Content-Based Book Recommender
# ---------------------------------------------------------
with tab4:
    st.subheader("Next Book Picks (TF-IDF + Cosine Similarity)")
    st.write("Select books you've **finished** to generate personalized recommendations (abandoned books are excluded).")

    default_finished = [book_titles[0]] if book_titles else []
    selected_finished_titles = st.multiselect(
        "Books You Finished",
        options=book_titles,
        default=default_finished,
    )
    top_n = st.slider("Number of Recommendations", min_value=3, max_value=8, value=5)

    finished_ids = books_df[books_df["title"].isin(selected_finished_titles)]["book_id"].tolist()
    recs = recommender.recommend(finished_book_ids=finished_ids, top_n=top_n)

    for _, row in recs.iterrows():
        with st.container(border=True):
            c_left, c_right = st.columns([4, 1])
            with c_left:
                st.markdown(f"**{row['title']}** — *{row['author']}*")
                st.caption(f"{row['genre']} • {row['page_count']} pages • {row['avg_rating']:.2f}⭐ | {row['reason']}")
            with c_right:
                st.metric("Match Score", f"{row['match_score']:.3f}")