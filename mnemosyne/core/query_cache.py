"""
5-Tier Semantic Query Cache for Mnemosyne
==========================================
Caches recall results to avoid recomputing embeddings + FTS5 + scoring
for repeated or similar queries.

Architecture:
    Tier 1: Exact normalized match (hash map, O(1))
    Tier 2: High-confidence embedding (cosine ≥ 0.88)
    Tier 3: Composite match (cosine ≥ 0.78 + keyword Jaccard ≥ 0.15)
    Tier 4: Expanded query match (synonym-expanded version)
    Tier 5: Full search (compute + cache all tiers for next time)

Cache is invalidated on every remember() call via version counter.

Usage:
    from mnemosyne.core.query_cache import QueryCache
    
    cache = QueryCache(db_path=...)
    
    # Try cache before recall
    cached = cache.get(query)
    if cached:
        return cached
    
    # ... compute recall results ...
    
    # Store in cache
    cache.put(query, results, embedding)
"""

import json
import math
import re
import time
import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import sqlite3
from mnemosyne.core.journal import journal_mode


_OPAQUE_V2_KEY_RE = re.compile(r"v2:[0-9a-f]{64}")


def _is_opaque_v2_key(key: str) -> bool:
    """Return whether *key* is an enhanced-recall request digest."""
    return bool(_OPAQUE_V2_KEY_RE.fullmatch(key))


class QueryCache:
    """
    5-tier semantic query cache for recall results.
    Backed by SQLite for persistence.
    """
    
    def __init__(self, db_path: Path = None, max_size: int = 1000, ttl_seconds: int = 3600):
        """
        Args:
            db_path: Path to cache database (None = in-memory only)
            max_size: Maximum cache entries
            ttl_seconds: Time-to-live for cache entries
        """
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache_version = 0  # Incremented on invalidation
        
        # Tier 1: O(1) hash map for exact normalized match
        self._tier1: Dict[str, List[Dict]] = {}
        
        # Tier 2-3: Require embedding comparison
        self._tier2_3: Dict[str, tuple] = {}  # normalized_query -> (embedding, results, timestamp)
        
        # Tier 4: Expanded query cache
        self._tier4: Dict[str, List[Dict]] = {}

        # Opaque v2 request keys bypass every fuzzy tier.  They are used by
        # enhanced recall, whose full request digest is not a natural-language
        # query and must therefore be matched byte-for-byte.
        self._opaque: Dict[str, Tuple[Optional[int], List[Dict]]] = {}
        
        # Thread safety
        self._lock = threading.Lock()
        self._insert_times: Dict[str, float] = {}  # normalized -> insert time for TTL
        # Snapshot of the persisted generation owned by each in-memory entry.
        # Cleanup must not delete a replacement written by another instance.
        self._persisted_rows: Dict[str, tuple] = {}
        
        # Stats
        self.hits = 0
        self.misses = 0
        self.tier1_hits = 0
        self.tier2_hits = 0
        self.tier3_hits = 0
        self.tier4_hits = 0
        
        # Optional SQLite backing
        self._db_path = db_path
        if db_path:
            self._init_db()
        else:
            self._conn = None
    
    def _init_db(self):
        """Initialize SQLite cache database."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(f"PRAGMA journal_mode={journal_mode()}")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA secure_delete=ON")
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS query_cache (
                normalized TEXT PRIMARY KEY,
                embedding_json TEXT,
                results_json TEXT,
                hit_count INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_hit TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_cache_hits ON query_cache(hit_count DESC)")
        self._conn.commit()
        
        # Load existing cache entries from SQLite into memory.  Each entry
        # keeps its persisted insert time, so TTL and LRU order hold across
        # restarts. Legacy rows use whole-second UTC CURRENT_TIMESTAMP;
        # new writes retain the Python insertion clock's fractional seconds.
        try:
            cursor = self._conn.cursor()
            cursor.execute(
                "SELECT normalized, embedding_json, results_json, created_at, user_version "
                "FROM query_cache CROSS JOIN pragma_user_version ORDER BY created_at, query_cache.rowid"
            )
            undated = []
            for row in cursor.fetchall():
                key = row["normalized"]
                snapshot = (row["created_at"], row["embedding_json"], row["results_json"])
                try:
                    created = datetime.fromisoformat(str(row["created_at"]).replace("Z", "+00:00"))
                    if created.tzinfo is None:
                        created = created.replace(tzinfo=timezone.utc)
                    created_epoch = created.timestamp()
                except (ValueError, TypeError, OverflowError, OSError):
                    # No readable insert time: its age cannot be checked.
                    self._persisted_rows[key] = snapshot
                    undated.append(key)
                    continue
                try:
                    results = json.loads(row["results_json"])
                    if _is_opaque_v2_key(key):
                        self._opaque[key] = (row["user_version"], results)
                    else:
                        self._tier1[key] = results
                        self._tier4[key] = results
                    self._insert_times[key] = created_epoch
                    self._persisted_rows[key] = snapshot
                except Exception:
                    pass
            with self._lock:
                self._delete_persisted(undated)
                self._evict_if_needed()
        except Exception:
            pass
    
    def snapshot_generation(self) -> Tuple[int, Optional[int]]:
        """Capture (in-memory version, persisted DB generation) before recall."""
        with self._lock:
            db_gen: Optional[int] = None
            if self._conn:
                try:
                    row = self._conn.execute("PRAGMA user_version").fetchone()
                    if row is not None:
                        db_gen = int(row[0])
                except sqlite3.Error:
                    db_gen = None
            return (self._cache_version, db_gen)

    def is_generation_current(self, generation: Tuple[int, Optional[int]]) -> bool:
        """True when neither in-memory nor persisted generation has advanced."""
        expected_mem, expected_db = generation
        with self._lock:
            if self._cache_version != expected_mem:
                return False
            if self._conn:
                if expected_db is None:
                    return False
                try:
                    row = self._conn.execute("PRAGMA user_version").fetchone()
                    if row is None or int(row[0]) != expected_db:
                        return False
                except sqlite3.Error:
                    return False
            return True

    def invalidate(self):
        """Invalidate all cached queries. Call after any remember() operation."""
        with self._lock:
            self._cache_version += 1
            self._tier1.clear()
            self._tier2_3.clear()
            self._tier4.clear()
            self._opaque.clear()
            self._insert_times.clear()
            self._persisted_rows.clear()
            if self._conn:
                try:
                    if not self._conn.in_transaction:
                        self._conn.execute("BEGIN IMMEDIATE")
                    row = self._conn.execute("PRAGMA user_version").fetchone()
                    next_gen = ((int(row[0]) if row is not None else 0) + 1) & 0x7FFFFFFF
                    self._conn.execute(f"PRAGMA user_version = {next_gen}")
                    self._conn.execute("DELETE FROM query_cache")
                    self._conn.commit()
                except Exception:
                    try:
                        if self._conn.in_transaction:
                            self._conn.rollback()
                    except Exception:
                        pass
                    raise

    def checkpoint_wal(self) -> None:
        """Best-effort TRUNCATE checkpoint so deleted cache entries leave WAL."""
        with self._lock:
            if not self._conn or self._conn.in_transaction:
                return
            prev_timeout = None
            try:
                self._conn.execute("PRAGMA secure_delete=ON")
                row = self._conn.execute("PRAGMA busy_timeout").fetchone()
                prev_timeout = int(row[0]) if row is not None else None
                if prev_timeout is not None and prev_timeout > 25:
                    self._conn.execute("PRAGMA busy_timeout=25")
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            except sqlite3.Error:
                pass
            finally:
                if prev_timeout is not None and prev_timeout > 25:
                    try:
                        self._conn.execute(f"PRAGMA busy_timeout={prev_timeout}")
                    except sqlite3.Error:
                        pass
    
    def _normalize(self, query: str) -> str:
        """Normalize query for cache key (consistent hashing)."""
        # Simple normalization: lowercase, sort words, remove very short words
        words = sorted(w.lower() for w in query.split() if len(w) > 1)
        return " ".join(words)
    
    def _cosine_similarity(self, emb_a: List[float], emb_b: List[float]) -> float:
        """Compute cosine similarity between two embeddings."""
        if not emb_a or not emb_b:
            return 0.0
        if len(emb_a) != len(emb_b):
            # Pad shorter
            max_len = max(len(emb_a), len(emb_b))
            a = emb_a + [0.0] * (max_len - len(emb_a))
            b = emb_b + [0.0] * (max_len - len(emb_b))
        else:
            a, b = emb_a, emb_b
        
        dot = sum(x * y for x, y in zip(a, b))
        mag_a = math.sqrt(sum(x * x for x in a))
        mag_b = math.sqrt(sum(x * x for x in b))
        
        if mag_a == 0 or mag_b == 0:
            return 0.0
        return dot / (mag_a * mag_b)
    
    def _jaccard_words(self, query_a: str, query_b: str) -> float:
        """Word-level Jaccard similarity."""
        words_a = set(query_a.lower().split())
        words_b = set(query_b.lower().split())
        if not words_a or not words_b:
            return 0.0
        return len(words_a & words_b) / len(words_a | words_b)
    
    def get(self, query: str, embedding: List[float] = None) -> Optional[List[Dict]]:
        """Retrieve a semantic entry, or exact-match an enhanced request digest."""
        # Only complete SHA-256 request digests bypass the semantic tiers.
        if _is_opaque_v2_key(query):
            return self.get_opaque(query)
        normalized = self._normalize(query)
        
        with self._lock:
            # Enforce TTL
            now = time.time()
            if normalized in self._insert_times:
                age = now - self._insert_times[normalized]
                if age > self.ttl_seconds:
                    # Expired — remove from all tiers
                    self._tier1.pop(normalized, None)
                    self._tier2_3.pop(normalized, None)
                    self._tier4.pop(normalized, None)
                    self._insert_times.pop(normalized, None)
                    self._delete_persisted([normalized])
                    self.misses += 1
                    return None
            
            # Tier 1: Exact normalized match
            if normalized in self._tier1:
                self.hits += 1
                self.tier1_hits += 1
                return self._tier1[normalized]
            
            # Check Tier 2-3 if embedding is provided
            if embedding:
                best_score = 0.0
                best_key = None
                
                for cached_key, (cached_emb, cached_results, _) in list(self._tier2_3.items()):
                    # TTL check for tier 2-3 entries
                    if cached_key in self._insert_times:
                        if now - self._insert_times[cached_key] > self.ttl_seconds:
                            continue
                    
                    cosine = self._cosine_similarity(embedding, cached_emb)
                    
                    # Tier 2: High confidence embedding match
                    if cosine >= 0.88:
                        best_score = cosine
                        best_key = cached_key
                        break  # High enough, take it
                    
                    # Tier 3: Composite match
                    if cosine >= 0.78:
                        jaccard = self._jaccard_words(query, cached_key)
                        if jaccard >= 0.15 and cosine > best_score:
                            best_score = cosine
                            best_key = cached_key
                
                if best_key:
                    self.hits += 1
                    if best_score >= 0.88:
                        self.tier2_hits += 1
                    else:
                        self.tier3_hits += 1
                    return self._tier2_3[best_key][1]
            
            # Tier 4: Try synonym-expanded version (best-effort)
            query_words = set(normalized.split())
            for cached_key, results in list(self._tier4.items()):
                # TTL check
                if cached_key in self._insert_times:
                    if now - self._insert_times[cached_key] > self.ttl_seconds:
                        continue
                cached_words = set(cached_key.split())
                overlap = len(query_words & cached_words)
                if overlap >= len(query_words) * 0.7 and overlap >= 2:
                    self.hits += 1
                    self.tier4_hits += 1
                    return results
            
            self.misses += 1
            return None

    def get_opaque(self, key: str) -> Optional[List[Dict]]:
        """Retrieve an opaque v2 key without normalization or fuzzy matching."""
        if not _is_opaque_v2_key(key):
            return self.get(key)
        with self._lock:
            entry = self._opaque.get(key)
            if entry is None:
                self.misses += 1
                return None
            generation, results = entry
            if self._conn:
                try:
                    current = self._conn.execute("PRAGMA user_version").fetchone()
                except sqlite3.Error:
                    self.misses += 1
                    return None
                if current is None or generation != current[0]:
                    self._opaque.pop(key, None)
                    self._insert_times.pop(key, None)
                    self._persisted_rows.pop(key, None)
                    self.misses += 1
                    return None
            now = time.time()
            if key in self._insert_times and now - self._insert_times[key] > self.ttl_seconds:
                self._opaque.pop(key, None)
                self._insert_times.pop(key, None)
                self._delete_persisted([key])
                self.misses += 1
                return None
            self.hits += 1
            return results
    
    def put(self, query: str, results: List[Dict], embedding: List[float] = None):
        """Store a semantic entry, or an enhanced request digest as opaque."""
        if _is_opaque_v2_key(query):
            self.put_opaque(query, results)
            return
        normalized = self._normalize(query)
        
        with self._lock:
            # Tier 1
            self._tier1[normalized] = results
            self._insert_times[normalized] = time.time()
            
            # Tier 2-3
            if embedding:
                self._tier2_3[normalized] = (embedding, results, time.time())
            
            # Tier 4
            self._tier4[normalized] = results
            
            # SQLite backing
            if self._conn:
                try:
                    created_at = datetime.fromtimestamp(
                        self._insert_times[normalized], timezone.utc
                    ).replace(tzinfo=None).isoformat(sep=" ", timespec="microseconds")
                    embedding_json = json.dumps(embedding) if embedding else None
                    results_json = json.dumps(results)
                    self._conn.execute(
                        "INSERT OR REPLACE INTO query_cache "
                        "(normalized, embedding_json, results_json, created_at) VALUES (?, ?, ?, ?)",
                        (normalized, embedding_json, results_json, created_at)
                    )
                    self._conn.commit()
                    self._persisted_rows[normalized] = (created_at, embedding_json, results_json)
                except Exception:
                    try:
                        self._conn.rollback()
                    except Exception:
                        pass
            
            # Evict if over max_size
            self._evict_if_needed()

    def put_opaque(
        self,
        key: str,
        results: List[Dict],
        *,
        expected_generation: Optional[Tuple[int, Optional[int]]] = None,
    ):
        """Store an opaque v2 key without adding it to any fuzzy tier."""
        if not _is_opaque_v2_key(key):
            self.put(key, results)
            return
        with self._lock:
            if expected_generation is not None:
                expected_mem, expected_db = expected_generation
                if self._cache_version != expected_mem:
                    return
            else:
                expected_db = None

            now_ts = time.time()
            current_db = None
            if self._conn:
                try:
                    if not self._conn.in_transaction:
                        self._conn.execute("BEGIN IMMEDIATE")
                    row = self._conn.execute("PRAGMA user_version").fetchone()
                    current_db = int(row[0]) if row is not None else None
                    if current_db is None or (
                        expected_generation is not None and current_db != expected_db
                    ):
                        self._conn.rollback()
                        return
                    created_at = datetime.fromtimestamp(
                        now_ts, timezone.utc
                    ).replace(tzinfo=None).isoformat(sep=" ", timespec="microseconds")
                    results_json = json.dumps(results)
                    self._conn.execute(
                        "INSERT OR REPLACE INTO query_cache "
                        "(normalized, embedding_json, results_json, created_at) VALUES (?, ?, ?, ?)",
                        (key, None, results_json, created_at),
                    )
                    self._conn.commit()
                    self._persisted_rows[key] = (created_at, None, results_json)
                except Exception:
                    try:
                        self._conn.rollback()
                    except Exception:
                        pass
                    return
            self._opaque[key] = (current_db, results)
            self._insert_times[key] = now_ts
            self._evict_if_needed()
    
    def _evict_if_needed(self):
        """LRU eviction if cache exceeds max_size. Also cleans TTL-expired entries.

        Best-effort SQLite cleanup removes the persisted snapshots owned by
        these entries, retaining any replacements written by another instance.
        """
        # First, clean up any TTL-expired entries
        now = time.time()
        expired = [
            k for k, t in list(self._insert_times.items())
            if now - t > self.ttl_seconds
        ]
        for key in expired:
            self._tier1.pop(key, None)
            self._tier2_3.pop(key, None)
            self._tier4.pop(key, None)
            self._opaque.pop(key, None)
            self._insert_times.pop(key, None)
        
        # Then evict oldest if still over max_size
        to_remove = []
        total = len(self._tier1) + len(self._opaque)
        if total > self.max_size:
            sorted_keys = sorted(
                self._insert_times.keys(),
                key=lambda k: self._insert_times.get(k, 0)
            )
            to_remove = sorted_keys[:total - self.max_size]
            for key in to_remove:
                self._tier1.pop(key, None)
                self._tier2_3.pop(key, None)
                self._tier4.pop(key, None)
                self._opaque.pop(key, None)
                self._insert_times.pop(key, None)
        self._delete_persisted(expired + to_remove)

    def _delete_persisted(self, keys: List[str]):
        """Remove only the persisted generations dropped from this instance."""
        rows = []
        for key in keys:
            snapshot = self._persisted_rows.pop(key, None)
            if snapshot is not None:
                rows.append((key, *snapshot))
        if not self._conn or not rows:
            return
        try:
            self._conn.executemany(
                "DELETE FROM query_cache WHERE normalized = ? "
                "AND created_at IS ? AND embedding_json IS ? AND results_json IS ?",
                rows,
            )
            self._conn.commit()
        except Exception:
            try:
                self._conn.rollback()
            except Exception:
                pass
    
    def close(self):
        """Close the SQLite connection and release resources."""
        if self._conn:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
    
    def __del__(self):
        """Ensure connection is closed on garbage collection."""
        self.close()
    
    @property
    def hit_rate(self) -> float:
        """Cache hit rate (0.0 - 1.0)."""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0
    
    def stats(self) -> Dict:
        """Return cache statistics."""
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 3),
            "tier1_hits": self.tier1_hits,
            "tier2_hits": self.tier2_hits,
            "tier3_hits": self.tier3_hits,
            "tier4_hits": self.tier4_hits,
            "size": len(self._tier1) + len(self._opaque),
            "max_size": self.max_size,
            "version": self._cache_version,
        }
