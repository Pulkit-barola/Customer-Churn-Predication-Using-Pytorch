"""SQLite storage for logging and querying customer churn predictions."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator

from src.config import DB_PATH
from src.exceptions import DatabaseError
from src.logger import get_logger

logger = get_logger(__name__)


@contextmanager
def _get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a SQLite connection with row_factory enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception as exc:
        conn.rollback()
        raise DatabaseError(f"SQLite transaction failed: {exc}") from exc
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the predictions table if it does not already exist."""
    try:
        with _get_connection(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    customer_id TEXT,
                    model_name TEXT NOT NULL,
                    churn_probability REAL NOT NULL,
                    churn_prediction INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
        logger.info("Initialized SQLite database at %s", db_path)
    except DatabaseError:
        raise
    except Exception as exc:
        raise DatabaseError(f"Failed to initialize SQLite database: {exc}") from exc


def log_prediction(
    customer_id: str | None,
    model_name: str,
    churn_probability: float,
    churn_prediction: int,
    risk_level: str,
    payload: dict[str, Any],
    db_path: Path = DB_PATH,
) -> int:
    """Insert a single prediction record and return its row ID."""
    try:
        init_db(db_path)
        timestamp = datetime.now(timezone.utc).isoformat()
        with _get_connection(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    created_at, customer_id, model_name,
                    churn_probability, churn_prediction, risk_level, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    customer_id,
                    model_name,
                    float(churn_probability),
                    int(churn_prediction),
                    risk_level,
                    json.dumps(payload),
                ),
            )
            return int(cursor.lastrowid)
    except DatabaseError:
        raise
    except Exception as exc:
        raise DatabaseError(f"Failed to log prediction: {exc}") from exc


def get_recent_predictions(
    limit: int = 50,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch the most recent prediction logs."""
    try:
        init_db(db_path)
        with _get_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, customer_id, model_name,
                       churn_probability, churn_prediction, risk_level, payload_json
                FROM predictions
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
    except DatabaseError:
        raise
    except Exception as exc:
        raise DatabaseError(f"Failed to fetch recent predictions: {exc}") from exc


def get_prediction_stats(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Return aggregate statistics from logged predictions."""
    try:
        init_db(db_path)
        with _get_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_predictions,
                    COALESCE(AVG(churn_probability), 0.0) AS avg_probability,
                    COALESCE(SUM(churn_prediction), 0) AS predicted_churners
                FROM predictions
                """
            ).fetchone()
        return {
            "total_predictions": int(row["total_predictions"]),
            "avg_probability": round(float(row["avg_probability"]), 4),
            "predicted_churners": int(row["predicted_churners"]),
        }
    except DatabaseError:
        raise
    except Exception as exc:
        raise DatabaseError(f"Failed to compute prediction stats: {exc}") from exc
