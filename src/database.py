import sqlite3
from contextlib import contextmanager
from pathlib import Path
import pandas as pd

DB_PATH = Path(__file__).resolve().parents[1] / "outputs" / "fraud_system.db"

@contextmanager
def get_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tx_number INTEGER,
                timestamp TEXT,
                amount REAL,
                risk_percentage REAL,
                decision TEXT,
                actual_label TEXT,
                match TEXT,
                is_flagged INTEGER,
                features TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS instant_checks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                amount REAL,
                time_feature REAL,
                risk_percentage REAL,
                risk_tier TEXT,
                features TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()

def save_stream_event(event: dict):
    init_db()
    import json
    with get_db() as conn:
        conn.execute("""
            INSERT INTO transactions (tx_number, timestamp, amount, risk_percentage, decision, actual_label, match, is_flagged, features)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            event.get("Tx #"),
            event.get("Time (UTC)"),
            event.get("Amount ($)"),
            event.get("Risk (%)"),
            event.get("Decision"),
            event.get("Actual Label"),
            event.get("Match"),
            1 if event.get("flagged") else 0,
            json.dumps(event.get("features", {}))
        ))
        conn.commit()

def save_instant_check(amount: float, time_feat: float, risk_pct: float, risk_tier: str, features: dict):
    init_db()
    import json
    with get_db() as conn:
        conn.execute("""
            INSERT INTO instant_checks (timestamp, amount, time_feature, risk_percentage, risk_tier, features)
            VALUES (datetime('now', 'localtime'), ?, ?, ?, ?, ?)
        """, (amount, time_feat, risk_pct, risk_tier, json.dumps(features)))
        conn.commit()

def load_transaction_history(limit=500) -> pd.DataFrame:
    init_db()
    with get_db() as conn:
        df = pd.read_sql_query(f"SELECT * FROM transactions ORDER BY id DESC LIMIT {limit}", conn)
    return df

def load_instant_history(limit=200) -> pd.DataFrame:
    init_db()
    with get_db() as conn:
        df = pd.read_sql_query(f"SELECT * FROM instant_checks ORDER BY id DESC LIMIT {limit}", conn)
    return df
