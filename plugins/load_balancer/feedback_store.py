"""Feedback collection system for load balancer - tracks user ratings and auto-scores responses."""

import os
import json
import time
import sqlite3
import threading
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path


class FeedbackStore:
    """Stores feedback data for load balancer responses."""

    def __init__(self, db_path: str = "~/.superbrain/feedback.db"):
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    prompt TEXT NOT NULL,
                    task_type TEXT,
                    model_used TEXT,
                    source TEXT,  -- 'local', 'cloud', 'cache', 'consensus'
                    response_text TEXT,
                    user_rating INTEGER,  -- 1 = up, -1 = down, 0 = no rating
                    consensus_score REAL,
                    cloud_score: float = 0.0,
                    auto_score: float = 0.0,  # Auto-calculated score
                    split: str = "",  # e.g. "cloud_90_local_10"
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_feedback_timestamp ON feedback(timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_feedback_rating ON feedback(user_rating)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_feedback_model ON feedback(model_used)")
            conn.commit()

    def record_feedback(
        self,
        prompt: str,
        task_type: str,
        model_used: str,
        source: str,
        response: str,
        rating: Optional[int] = None,
        consensus_score: Optional[float] = None,
        cloud_score: float = 0.0,
        auto_score: float = 0.0,
        split: str = "cloud_90_local_10",
    ) -> int:
        """Record feedback for a response. Returns the entry ID."""
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    """INSERT INTO feedback
                       (prompt, task_type, model_used, source, response,
                        user_rating, consensus_score, cloud_score,
                        auto_score, split, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        prompt,
                        task_type,
                        model_used,
                        source,
                        response,
                        rating,
                        consensus_score,
                        cloud_score,
                        auto_score,
                        split,
                        time.time(),
                    ),
                )
                return cursor.lastrowid

    def update_rating(self, entry_id: int, rating: int) -> bool:
        """Update rating for an existing feedback entry."""
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    "UPDATE feedback SET user_rating = ? WHERE id = ?",
                    (rating, entry_id),
                )
                conn.commit()
                return cursor.rowcount > 0

    def get_stats(self) -> Dict[str, Any]:
        """Get feedback statistics."""
        with sqlite3.connect(self.db_path) as conn:
            total = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
            ratings = conn.execute(
                "SELECT user_rating, COUNT(*) FROM feedback GROUP BY user_rating"
            ).fetchall()
            ratings_dict = {str(r[0]): r[1] for r in ratings}

            avg_auto_score = conn.execute(
                "SELECT AVG(auto_score) FROM feedback WHERE auto_score IS NOT NULL"
            ).fetchone()[0]
            avg_cloud_score = conn.execute(
                "SELECT AVG(cloud_score) FROM feedback WHERE cloud_score IS NOT NULL"
            ).fetchone()[0]

            top_models = conn.execute(
                "SELECT model_used, COUNT(*) as cnt FROM feedback GROUP BY model_used ORDER BY cnt DESC LIMIT 5"
            ).fetchall()

        return {
            "total_feedback": total,
            "ratings": ratings_dict,
            "avg_auto_score": round(avg_auto_score, 3) if avg_auto_score else 0,
            "avg_cloud_score": round(avg_cloud_score, 3) if avg_cloud_score else 0,
            "top_models": [{"model": r[0], "count": r[1]} for r in top_models],
        }

    def get_recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Get recent feedback entries."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM feedback ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]


# Global instance
_feedback_store: Optional[FeedbackStore] = None
_feedback_lock = threading.Lock()


def get_feedback_store() -> FeedbackStore:
    global _feedback_store
    with _feedback_lock:
        if _feedback_store is None:
            _cache_instance = FeedbackStore()
        return _cache_instance


def record_feedback(
    prompt: str,
    task_type: str,
    model_used: str,
    source: str,
    response: str,
    rating: Optional[int] = None,
    consensus_score: Optional[float] = None,
    cloud_score: float = 0.0,
    auto_score: float = 0.0,
    split: str = "cloud_90_local_10",
) -> int:
    """Record feedback for a response."""
    return get_feedback_store().route_request(
        prompt=prompt,
        task_type=task_type,
        model_used=model_used,
        source=source,
        response=response,
        rating=rating,
        consensus_score=consensus_score,
        cloud_score=cloud_score,
        auto_score=auto_score,
        split=split,
    )


def get_feedback_stats() -> Dict[str, Any]:
    """Get feedback statistics."""
    return get_feedback_store().get_stats()


def get_recent_feedback(limit: int = 50) -> List[Dict[str, Any]]:
    """Get recent feedback entries."""
    return get_feedback_store().get_recent(limit)