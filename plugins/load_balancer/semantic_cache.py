"""
Semantic Cache for Load Balancer - Lightweight Implementation
Uses TF-IDF + n-gram Jaccard similarity for near-duplicate detection.
No heavy ML dependencies - uses sklearn (already in superbrain deps).
"""

import sqlite3
import hashlib
import json
import time
import threading
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import re
from collections import Counter
import math

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# Fallback: n-gram Jaccard similarity (no sklearn needed)
def ngrams(text: str, n: int = 3) -> set:
    """Generate n-grams from text (lowercase, alphanumeric only)."""
    text = re.sub(r'[^a-zA-Z0-9\\s]', '', text.lower())
    words = text.split()
    if len(words) < n:
        return {text.lower()}
    return {' '.join(words[i:i+n]) for i in range(len(words) - n + 1)}

def jaccard_similarity(text1: str, text2: str, n: int = 3) -> float:
    """Jaccard similarity between two texts using n-grams."""
    set1 = ngrams(text1, n)
    set2 = ngrams(text2, n)
    if not set1 and not set2:
        return 1.0
    if not set1 or not set2:
        return 0.0
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union if union > 0 else 0.0

def canonicalize_prompt(text: str) -> str:
    """Canonicalize prompt for better cache matching.
    Normalizes: whitespace, case, punctuation, common variations."""
    # Lowercase
    text = text.lower()
    # Normalize whitespace
    text = re.sub(r'\\s+', ' ', text)
    # Remove punctuation (keep alphanumeric and spaces)
    text = re.sub(r'[^a-z0-9\\s]', '', text)
    # Remove common filler words
    stopwords = {'the', 'a', 'an', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'how', 'what', 'why', 'when', 'where', 'who', 'is', 'are', 'can', 'could', 'would', 'should', 'do', 'does', 'did', 'please', 'help', 'me', 'tell', 'explain', 'show', 'write', 'create', 'make', 'build', 'code', 'function', 'script', 'program'}
    words = [w for w in text.split() if w not in stopwords]
    return ' '.join(words)


class SemanticCache:
    """
    Lightweight semantic cache for load balancer.
    Uses n-gram Jaccard similarity (no heavy ML deps).
    Stores: prompt_hash -> (response, model_used, timestamp, prompt_text)
    """
    
    def __init__(self, db_path: str = "~/.cache/semantic_cache.db", 
                 similarity_threshold: float = 0.80,  # Lowered from 0.85 for more cache hits
                 max_entries: int = 10000,
                 ttl_seconds: int = 86400 * 30):  # 30 days
        
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._lock = threading.RLock()
        self._init_db()
        self._vectorizer = None
        self._tfidf_matrix = None
        self._cached_texts = []
        self._cached_keys = []
    
    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    prompt_hash TEXT PRIMARY KEY,
                    prompt_text TEXT NOT NULL,
                    response TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    access_count INTEGER DEFAULT 1,
                    last_accessed REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_created_at ON cache(created_at)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_last_accessed ON cache(last_accessed)
            """)
            conn.commit()
    
    def _get_embedding(self, text: str):
        """Get TF-IDF vector for text (lazy init)."""
        if not HAS_SKLEARN:
            return None
        if self._vectorizer is None:
            self._vectorizer = TfidfVectorizer(
                ngram_range=(1, 3), 
                max_features=5000,
                stop_words='english'
            )
            # Fit on existing cached texts
            self._refresh_vectorizer()
        return self._vectorizer.transform([text])
    
    def _refresh_vectorizer(self):
        """Refresh TF-IDF vectorizer with current cache."""
        if not HAS_SKLEARN:
            return
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT prompt_text FROM cache ORDER BY created_at DESC LIMIT 5000").fetchall()
        self._cached_texts = [row[0] for row in rows]
        if self._cached_texts:
            self._tfidf_matrix = self._vectorizer.fit_transform(self._cached_texts)
            self._cached_keys = [row[0] for row in rows]  # prompt_hash
    
    def _find_similar(self, prompt: str, threshold: float = None) -> Optional[Dict]:
        """Find similar cached entry using TF-IDF + cosine or n-gram Jaccard."""
        threshold = threshold or self.similarity_threshold
        
        # Canonicalize prompt for better matching
        canonical_prompt = canonicalize_prompt(prompt)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT prompt_hash, prompt_text, response, model_used, created_at "
                "FROM cache WHERE created_at > ? "
                "ORDER BY access_count DESC, last_accessed DESC LIMIT 500",
                (time.time() - self.ttl_seconds,)
            ).fetchall()
        
        if not rows:
            return None
        
        best_match = None
        best_score = 0.0
        
        # Try TF-IDF + cosine similarity first (if sklearn available)
        if HAS_SKLEARN and self._tfidf_matrix is not None:
            try:
                query_vec = self._vectorizer.transform([canonical_prompt])
                sims = cosine_similarity(query_vec, self._tfidf_matrix).flatten()
                best_idx = sims.argmax()
                best_score = sims[best_idx]
                if best_score >= threshold:
                    row = rows[best_idx]
                    return dict(row)
            except Exception:
                pass
        
        # Fallback: n-gram Jaccard similarity on canonicalized prompts
        for row in rows:
            score = jaccard_similarity(canonical_prompt, canonicalize_prompt(row['prompt_text']), n=3)
            if score > best_score and score >= threshold:
                best_score = score
                best_match = dict(row)
        
        return best_match
    
    def get(self, prompt: str) -> Optional[Dict[str, Any]]:
        """Get cached response if similar prompt exists."""
        # Canonicalize prompt for better cache matching
        canonical_prompt = canonicalize_prompt(prompt)
        canonical_hash = hashlib.sha256(canonical_prompt.encode()).hexdigest()[:16]
        
        with self._lock:
            # First try exact canonical hash match
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT * FROM cache WHERE prompt_hash = ?", (canonical_hash,)
                ).fetchone()
                if row:
                    # Update access stats
                    conn.execute(
                        "UPDATE cache SET access_count = access_count + 1, last_accessed = ? WHERE prompt_hash = ?",
                        (time.time(), canonical_hash)
                    )
                    conn.commit()
                    return dict(row)
            
            # Try semantic similarity on canonicalized prompt
            match = self._find_similar(canonical_prompt)
            if match:
                # Update access stats
                with sqlite3.connect(self.db_path) as conn:
                    conn.execute(
                        "UPDATE cache SET access_count = access_count + 1, last_accessed = ? WHERE prompt_hash = ?",
                        (time.time(), match['prompt_hash'])
                    )
                    conn.commit()
                return match
        return None
    
    def put(self, prompt: str, response: str, model_used: str) -> None:
        """Store response in cache."""
        # Canonicalize prompt for better cache matching
        canonical_prompt = canonicalize_prompt(prompt)
        canonical_hash = hashlib.sha256(canonical_prompt.encode()).hexdigest()[:16]
        
        with self._lock:
            now = time.time()
            
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO cache "
                    "(prompt_hash, prompt_text, response, model_used, created_at, last_accessed, access_count) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (canonical_hash, prompt, response, model_used, time.time(), now, 1)
                )
                conn.commit()
            
            # Refresh vectorizer periodically
            if HAS_SKLEARN and self._vectorizer is not None:
                self._refresh_vectorizer()
            
            # Enforce max entries (LRU eviction)
            self._enforce_max_entries()
    
    def _enforce_max_entries(self):
        if self.max_entries <= 0:
            return
        with sqlite3.connect(self.db_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
            if count > self.max_entries:
                # Delete oldest least-accessed entries
                excess = count - self.max_entries
                conn.execute("""
                    DELETE FROM cache 
                    WHERE prompt_hash IN (
                        SELECT prompt_hash FROM cache 
                        ORDER BY access_count ASC, last_accessed ASC 
                        LIMIT ?
                    )
                """, (excess,))
                conn.commit()
    
    def stats(self) -> Dict[str, Any]:
        with sqlite3.connect(self.db_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
            hits = conn.execute("SELECT SUM(access_count - 1) FROM cache").fetchone()[0] or 0
        return {
            "entries": count,
            "hits": hits,
            "threshold": self.similarity_threshold,
            "ttl_days": self.ttl_seconds // 86400
        }
    
    def clear(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM cache")
            conn.commit()


# Global cache instance (lazy init)
_cache_instance: Optional[SemanticCache] = None
_cache_lock = threading.Lock()

def get_cache() -> SemanticCache:
    global _cache_instance
    with _cache_lock:
        if _cache_instance is None:
            _cache_instance = SemanticCache()
        return _cache_instance


def get_cached_response(prompt: str) -> Optional[Dict[str, Any]]:
    """Get cached response for prompt if similar exists."""
    return get_cache().get(prompt)


def cache_response(prompt: str, response: str, model_used: str) -> None:
    """Store response in cache."""
    get_cache().put(prompt, response, model_used)


def get_cache_stats() -> Dict[str, Any]:
    return get_cache().stats()


def clear_cache() -> None:
    get_cache().clear()


__all__ = [
    'SemanticCache',
    'get_cache',
    'get_cached_response', 
    'cache_response',
    'get_cache_stats',
    'clear_cache',
]

# Required imports at module level
import re
import sqlite3
import hashlib
import time
import threading
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import os