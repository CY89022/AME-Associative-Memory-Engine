"""Durable request reservations and hash-keyed embedding cache for isolated evaluations."""

import hashlib
import json
import sqlite3
import time
from pathlib import Path

from ame.domain import ProviderError
from ame.providers import Provider


class RequestBudget:
    def __init__(self, path, run_id, limit):
        if limit < 1:
            raise ValueError("positive budget required")
        self.path, self.run_id, self.limit = str(path), run_id, limit
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.execute("CREATE TABLE IF NOT EXISTS budgets(run_id TEXT PRIMARY KEY,cap INTEGER,used INTEGER)")
            c.execute("INSERT OR IGNORE INTO budgets VALUES(?,?,0)", (run_id, limit))
            c.execute("""CREATE TABLE IF NOT EXISTS request_events(
              run_id TEXT, number INTEGER, route TEXT, model TEXT, status TEXT,
              elapsed_ms REAL, usage TEXT, PRIMARY KEY(run_id,number))""")
            if c.execute("SELECT cap FROM budgets WHERE run_id=?", (run_id,)).fetchone()[0] != limit:
                raise ValueError("existing budget cannot be silently resized")

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def reserve(self):
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            result = c.execute(
                "UPDATE budgets SET used=used+1 WHERE run_id=? AND used<cap RETURNING used", (self.run_id,)
            ).fetchone()
            if result is None:
                raise ProviderError("call_budget_exhausted")
            return result[0]

    def event(self, number, route, model, status, elapsed=0.0, usage=None):
        with self.connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO request_events VALUES(?,?,?,?,?,?,?)",
                (self.run_id, number, route, model, status, elapsed, json.dumps(usage or {})),
            )

    def events(self):
        with self.connect() as c:
            c.row_factory = sqlite3.Row
            rows = c.execute(
                "SELECT number,route,model,status,elapsed_ms,usage FROM request_events WHERE run_id=? ORDER BY number",
                (self.run_id,),
            ).fetchall()
            return [{**dict(row), "usage": json.loads(row["usage"])} for row in rows]

    @property
    def used(self):
        with self.connect() as c:
            return c.execute("SELECT used FROM budgets WHERE run_id=?", (self.run_id,)).fetchone()[0]


class EvaluationProvider(Provider):
    """Cache is opt-in, only for an isolated benchmark; no production cross-request cache."""

    def __init__(self, settings, cache_path, budget=None, *, cache_only=False):
        super().__init__(settings)
        self.budget = budget
        self.cache_only = cache_only
        self.cache_path = str(cache_path)
        if cache_only:
            if not Path(cache_path).is_file():
                raise ProviderError("embedding_cache_missing")
        else:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(self.cache_path) as c:
                c.execute("CREATE TABLE IF NOT EXISTS vectors(key TEXT PRIMARY KEY,value TEXT)")

    def cache_connection(self):
        if self.cache_only:
            return sqlite3.connect(Path(self.cache_path).resolve().as_uri() + "?mode=ro", uri=True)
        return sqlite3.connect(self.cache_path)

    def _post(self, *args):
        if self.cache_only:
            raise ProviderError("cache_only_no_requests")
        if self.budget is None:
            raise ProviderError("cloud_budget_required")
        number = self.budget.reserve()  # reservation survives a crash, timeout, or interrupted request
        route, model = args[2], args[3].get("model", "")
        self.budget.event(number, route, model, "STARTED")
        started = time.perf_counter()
        try:
            result = super()._post(*args)
        except ProviderError as error:
            self.budget.event(number, route, model, error.code, (time.perf_counter() - started) * 1000)
            raise
        self.budget.event(
            number, route, model, "SUCCEEDED", (time.perf_counter() - started) * 1000, result.get("usage", {})
        )
        return result

    def embed(self, texts):
        keys = [hashlib.sha256((self.settings.embedding_id + "\0" + t).encode()).hexdigest() for t in texts]
        values = {}
        with self.cache_connection() as c:
            for key in keys:
                row = c.execute("SELECT value FROM vectors WHERE key=?", (key,)).fetchone()
                if row:
                    values[key] = json.loads(row[0])
        missing = list(dict.fromkeys(key for key in keys if key not in values))
        by_key = dict(zip(keys, texts, strict=True))
        if missing:
            if self.cache_only:
                raise ProviderError("embedding_cache_miss")
            generated = super().embed([by_key[k] for k in missing])
            values.update(zip(missing, generated, strict=True))
            with sqlite3.connect(self.cache_path) as c:
                c.executemany(
                    "INSERT OR REPLACE INTO vectors VALUES(?,?)",
                    [(key, json.dumps(values[key])) for key in missing],
                )
        return [values[key] for key in keys]
