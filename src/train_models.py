import json
import sqlite3
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)
from xgboost import XGBClassifier, XGBRegressor

DB_PATH = "data/reading_tracker.db"
MODELS_DIR = "models"

DENSE_GENRES = {"History", "Psychology", "Business", "Biography"}

FEATURE_COLS = [
    "day_index",
    "page_count",
    "pages_remaining",
    "pct_complete",
    "avg_rating",
    "is_dense_genre",
    "avg_daily_pages",
    "weekday_avg_pages",
    "weekend_avg_pages",
    "recent_3d_avg_pages",
    "pace_decay_ratio",
    "zero_day_ratio",
    "consecutive_zero_days",
]


def compute_consecutive_zeros(pages_list: list[int]) -> int:
    count = 0
    for p in reversed(pages_list):
        if p == 0:
            count += 1
        else:
            break
    return count


def build_snapshot_dataset(conn: sqlite3.Connection) -> pd.DataFrame:
    """Creates mid-book training snapshots from historical daily logs."""
    sessions = pd.read_sql(
        """
        SELECT s.session_id, s.finished, s.total_days_logged, s.days_to_finish,
               b.page_count, b.avg_rating, b.genre
        FROM sessions s
        JOIN books b ON s.book_id = b.book_id
        """,
        conn,
    )
    logs = pd.read_sql(
        """
        SELECT session_id, day_index, is_weekend, pages_read, cumulative_pages
        FROM daily_logs
        ORDER BY session_id, day_index
        """,
        conn,
    )

    logs_grouped = logs.groupby("session_id")
    rows = []

    for row in sessions.itertuples(index=False):
        if row.session_id not in logs_grouped.groups:
            continue
        df_s = logs_grouped.get_group(row.session_id)
        n = len(df_s)
        if n < 3:
            continue

        # Take up to 4 snapshots spaced through the reading session
        cutoffs = sorted(set([
            max(2, int(n * 0.25)),
            max(3, int(n * 0.50)),
            max(3, int(n * 0.75)),
            max(3, n - 1),
        ]))

        pages_all = df_s["pages_read"].tolist()
        weekend_all = df_s["is_weekend"].tolist()
        cum_all = df_s["cumulative_pages"].tolist()
        day_all = df_s["day_index"].tolist()

        for c in cutoffs:
            if c >= n:
                continue
            p_slice = pages_all[:c]
            w_slice = weekend_all[:c]
            cum_pages = cum_all[c - 1]
            day_idx = day_all[c - 1]

            pages_remaining = max(0, row.page_count - cum_pages)
            pct_complete = cum_pages / max(1, row.page_count)

            avg_daily = float(np.mean(p_slice))
            weekday_p = [p for p, w in zip(p_slice, w_slice) if w == 0]
            weekend_p = [p for p, w in zip(p_slice, w_slice) if w == 1]
            weekday_avg = float(np.mean(weekday_p)) if weekday_p else avg_daily
            weekend_avg = float(np.mean(weekend_p)) if weekend_p else avg_daily

            recent_3d = float(np.mean(p_slice[-3:]))
            pace_decay = recent_3d / (avg_daily + 1e-5)
            zero_ratio = float(sum(1 for p in p_slice if p == 0) / len(p_slice))
            consec_zeros = compute_consecutive_zeros(p_slice)

            days_remaining = (
                int(row.days_to_finish - day_idx) if row.finished == 1 else np.nan
            )

            rows.append(
                {
                    "day_index": day_idx,
                    "page_count": row.page_count,
                    "pages_remaining": pages_remaining,
                    "pct_complete": pct_complete,
                    "avg_rating": row.avg_rating,
                    "is_dense_genre": 1 if row.genre in DENSE_GENRES else 0,
                    "avg_daily_pages": avg_daily,
                    "weekday_avg_pages": weekday_avg,
                    "weekend_avg_pages": weekend_avg,
                    "recent_3d_avg_pages": recent_3d,
                    "pace_decay_ratio": min(pace_decay, 5.0),
                    "zero_day_ratio": zero_ratio,
                    "consecutive_zero_days": consec_zeros,
                    "finished": int(row.finished),
                    "days_remaining": days_remaining,
                }
            )

    return pd.DataFrame(rows)


def main():
    conn = sqlite3.connect(DB_PATH)
    df = build_snapshot_dataset(conn)
    conn.close()
    print(f"Built {len(df):,} mid-book training snapshots.")

    # ---------------------------------------------------------
    # TASK 1: Binary Classification (Will Finish vs. DNF Risk)
    # ---------------------------------------------------------
    X_clf = df[FEATURE_COLS]
    y_clf = df["finished"]

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )

    clf_models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.07,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    clf_results = {}
    best_clf_name, best_clf_auc, best_clf_model = None, -1.0, None

    print("\n=== Classification Results (Finish vs. DNF) ===")
    for name, model in clf_models.items():
        model.fit(X_train_c, y_train_c)
        preds = model.predict(X_test_c)
        probs = model.predict_proba(X_test_c)[:, 1]

        acc = round(float(accuracy_score(y_test_c, preds)), 4)
        f1 = round(float(f1_score(y_test_c, preds)), 4)
        auc = round(float(roc_auc_score(y_test_c, probs)), 4)

        clf_results[name] = {"accuracy": acc, "f1": f1, "roc_auc": auc}
        print(f"  {name:22s} | Accuracy: {acc:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")

        if auc > best_clf_auc:
            best_clf_auc = auc
            best_clf_name = name
            best_clf_model = model

    joblib.dump(best_clf_model, f"{MODELS_DIR}/classifier.joblib")
    print(f"  -> Saved best classifier: {best_clf_name} (ROC-AUC: {best_clf_auc:.4f})")

    # ---------------------------------------------------------
    # TASK 2: Regression (Predicted Days Remaining to Finish)
    # ---------------------------------------------------------
    df_reg = df[df["finished"] == 1].dropna(subset=["days_remaining"])
    X_reg = df_reg[FEATURE_COLS]
    y_reg = df_reg["days_remaining"]

    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )

    reg_models = {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.07,
            random_state=42,
        ),
    }

    reg_results = {}
    best_reg_name, best_reg_mae, best_reg_model = None, float("inf"), None

    print("\n=== Regression Results (Days Remaining) ===")
    for name, model in reg_models.items():
        model.fit(X_train_r, y_train_r)
        preds = np.clip(model.predict(X_test_r), 0, 120)

        mae = round(float(mean_absolute_error(y_test_r, preds)), 3)
        rmse = round(float(root_mean_squared_error(y_test_r, preds)), 3)
        r2 = round(float(r2_score(y_test_r, preds)), 4)

        reg_results[name] = {"mae": mae, "rmse": rmse, "r2": r2}
        print(f"  {name:22s} | MAE: {mae:.3f} days | RMSE: {rmse:.3f} | R2: {r2:.4f}")

        if mae < best_reg_mae:
            best_reg_mae = mae
            best_reg_name = name
            best_reg_model = model

    joblib.dump(best_reg_model, f"{MODELS_DIR}/regressor.joblib")
    print(f"  -> Saved best regressor: {best_reg_name} (MAE: {best_reg_mae:.3f} days)")

    # Save metrics & feature list for the Streamlit dashboard & viva report
    metrics_payload = {
        "feature_cols": FEATURE_COLS,
        "best_classifier": best_clf_name,
        "best_regressor": best_reg_name,
        "classification": clf_results,
        "regression": reg_results,
    }
    with open(f"{MODELS_DIR}/metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nAll models & metrics saved inside {MODELS_DIR}/")


if __name__ == "__main__":
    main()