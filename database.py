import sqlite3
from pathlib import Path
from datetime import datetime, timezone

DB_PATH = Path("predictions.db")


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message TEXT NOT NULL,
                prediction TEXT NOT NULL,
                spam_probability REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()


def save_prediction(message: str, prediction: str, spam_probability: float):
    timestamp = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cursor = conn.execute(
            """INSERT INTO predictions
               (message, prediction, spam_probability, created_at)
               VALUES (?, ?, ?, ?)""",
            (message, prediction, spam_probability, timestamp),
        )
        conn.commit()
        return cursor.lastrowid


def fetch_predictions(limit: int = 100):
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT id, message, prediction, spam_probability, created_at
               FROM predictions ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]


def count_predictions():
    with get_connection() as conn:
        row = conn.execute("SELECT COUNT(*) AS total FROM predictions").fetchone()
        return row["total"]
