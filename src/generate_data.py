import sqlite3
from datetime import date, timedelta
import numpy as np
import pandas as pd

DB_PATH = "data/reading_tracker.db"
BOOKS_CSV = "data/books.csv"

# Seed for reproducible results (great for academic/viva consistency)
RNG = np.random.default_rng(42)


def init_db(conn: sqlite3.Connection):
    cur = conn.cursor()
    cur.executescript(
        """
        DROP TABLE IF EXISTS daily_logs;
        DROP TABLE IF EXISTS sessions;
        DROP TABLE IF EXISTS books;

        CREATE TABLE books (
            book_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            author TEXT,
            genre TEXT,
            page_count INTEGER,
            avg_rating REAL,
            description TEXT
        );

        CREATE TABLE sessions (
            session_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            book_id TEXT NOT NULL,
            archetype TEXT NOT NULL,
            start_date TEXT NOT NULL,
            finished INTEGER NOT NULL,       -- 1 = Finished, 0 = Abandoned (DNF)
            total_days_logged INTEGER NOT NULL,
            days_to_finish INTEGER,          -- NULL if abandoned
            FOREIGN KEY (book_id) REFERENCES books(book_id)
        );

        CREATE TABLE daily_logs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            log_date TEXT NOT NULL,
            day_index INTEGER NOT NULL,      -- Day 1, 2, 3... of reading attempt
            is_weekend INTEGER NOT NULL,     -- 1 = Sat/Sun, 0 = Mon-Fri
            pages_read INTEGER NOT NULL,
            cumulative_pages INTEGER NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
        );
        """
    )
    conn.commit()


def simulate_session(page_count: int, genre: str, archetype: str, start_date: date):
    """Simulates a realistic day-by-day reading trajectory until finish or abandonment."""
    # Dense genres slightly slow down daily pace
    dense_penalty = 0.85 if genre in ("History", "Psychology", "Business", "Biography") else 1.0
    # Longer books carry slightly higher abandonment pressure
    length_risk = 0.015 if page_count > 450 else 0.0

    logs = []
    cum_pages = 0
    consecutive_zeros = 0
    max_days = 90
    finished = 0

    for day_idx in range(1, max_days + 1):
        current_date = start_date + timedelta(days=day_idx - 1)
        is_weekend = 1 if current_date.weekday() >= 5 else 0

        if archetype == "consistent":
            skip_prob = 0.10 + length_risk
            base_pages = RNG.normal(38, 10) * dense_penalty
        elif archetype == "weekend_warrior":
            if is_weekend:
                skip_prob = 0.08
                base_pages = RNG.normal(62, 16) * dense_penalty
            else:
                skip_prob = 0.55
                base_pages = RNG.normal(14, 7) * dense_penalty
        elif archetype == "slow_steady":
            skip_prob = 0.18 + length_risk
            base_pages = RNG.normal(16, 5) * dense_penalty
        else:  # "drifter" (starts strong, decays over time)
            decay = min(0.025 * day_idx, 0.72)
            skip_prob = 0.12 + decay + length_risk
            base_pages = RNG.normal(max(8, 30 - 0.6 * day_idx), 9) * dense_penalty

        # Determine pages read today
        if RNG.random() < skip_prob:
            pages = 0
            consecutive_zeros += 1
        else:
            pages = int(max(3, round(base_pages)))
            consecutive_zeros = 0

        # Cap at total book page count
        if cum_pages + pages >= page_count:
            pages = page_count - cum_pages
            cum_pages = page_count
            logs.append((current_date.isoformat(), day_idx, is_weekend, pages, cum_pages))
            finished = 1
            break

        cum_pages += pages
        logs.append((current_date.isoformat(), day_idx, is_weekend, pages, cum_pages))

        # Realistic abandonment rule: long streak of 0-page days
        if archetype == "drifter" and consecutive_zeros >= 7:
            break
        if consecutive_zeros >= 12:
            break

    total_days = len(logs)
    days_to_finish = total_days if finished == 1 else None
    return finished, total_days, days_to_finish, logs


def main():
    books_df = pd.read_csv(BOOKS_CSV)
    if books_df.empty:
        raise ValueError("data/books.csv is empty. Run Phase 1 fetch_books.py first.")

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)

    # Load real books into SQLite
    books_df.to_sql("books", conn, if_exists="append", index=False)

    archetypes = ["consistent", "weekend_warrior", "slow_steady", "drifter"]
    archetype_probs = [0.28, 0.22, 0.20, 0.30]

    num_sessions = 1200  # Plenty of clean trajectories for ML training
    base_start = date(2025, 1, 1)

    cur = conn.cursor()
    finished_count = 0

    for i in range(num_sessions):
        user_id = f"user_{RNG.integers(1, 121):03d}"
        book = books_df.iloc[RNG.integers(0, len(books_df))]
        archetype = RNG.choice(archetypes, p=archetype_probs)
        start_dt = base_start + timedelta(days=int(RNG.integers(0, 300)))

        finished, total_days, days_to_finish, logs = simulate_session(
            page_count=int(book["page_count"]),
            genre=str(book["genre"]),
            archetype=archetype,
            start_date=start_dt,
        )
        finished_count += finished

        cur.execute(
            """
            INSERT INTO sessions
                (user_id, book_id, archetype, start_date, finished, total_days_logged, days_to_finish)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, str(book["book_id"]), archetype, start_dt.isoformat(), finished, total_days, days_to_finish),
        )
        session_id = cur.lastrowid

        cur.executemany(
            """
            INSERT INTO daily_logs
                (session_id, log_date, day_index, is_weekend, pages_read, cumulative_pages)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [(session_id, *row) for row in logs],
        )

    conn.commit()

    # Quick sanity-check summary
    total_logs = cur.execute("SELECT COUNT(*) FROM daily_logs").fetchone()[0]
    conn.close()

    dnf_count = num_sessions - finished_count
    print(f"Database ready at {DB_PATH}")
    print(f"  Books loaded      : {len(books_df)}")
    print(f"  Reading sessions  : {num_sessions} (Finished: {finished_count}, Abandoned/DNF: {dnf_count})")
    print(f"  Daily log entries : {total_logs:,}")


if __name__ == "__main__":
    main()