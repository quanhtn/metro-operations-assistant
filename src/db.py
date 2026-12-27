"""SQLite storage: schema, connections and loading the mock dataset."""

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .config import ROOT

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, title TEXT NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id),
    objective TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN
        ('running','awaiting_approval','completed','failed','limit_exceeded')),
    model_calls INTEGER NOT NULL DEFAULT 0, tool_calls INTEGER NOT NULL DEFAULT 0,
    rejections INTEGER NOT NULL DEFAULT 0, active_ms INTEGER NOT NULL DEFAULT 0,
    final_answer TEXT, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS trace_events (
    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
    seq INTEGER NOT NULL, type TEXT NOT NULL, payload TEXT NOT NULL,
    duration_ms INTEGER, created_at TEXT NOT NULL, UNIQUE (run_id, seq));
CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id), draft TEXT NOT NULL,
    decision TEXT NOT NULL DEFAULT 'pending' CHECK (decision IN ('pending','approved','rejected')),
    note TEXT, created_at TEXT NOT NULL, decided_at TEXT,
    incident_id TEXT);  -- set once the incident system confirms creation
CREATE TABLE IF NOT EXISTS incidents (
    number INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT REFERENCES runs(id),
    approval_id TEXT REFERENCES approvals(id), idempotency_key TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL, description TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('low','medium','high','critical')),
    created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS services (
    service_name TEXT PRIMARY KEY, display_name TEXT NOT NULL, description TEXT NOT NULL,
    location TEXT NOT NULL, status TEXT NOT NULL, details TEXT NOT NULL,
    updated_at TEXT NOT NULL, mock_behaviour TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS kb_documents (
    doc_id TEXT PRIMARY KEY, kind TEXT NOT NULL CHECK (kind IN ('procedure','history')),
    title TEXT NOT NULL, content TEXT NOT NULL, source TEXT NOT NULL,
    embedding BLOB, embedding_model TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS services_fts USING fts5(
    service_name UNINDEXED, display_name, description, tokenize='porter');
CREATE VIRTUAL TABLE IF NOT EXISTS kb_fts USING fts5(
    doc_id UNINDEXED, kind UNINDEXED, title, content, tokenize='porter');
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@contextmanager
def only_one_server(path: Path):
    """Hold a lock for as long as the server runs. The system releases it if the server crashes."""
    lock = sqlite3.connect(path, timeout=0, isolation_level=None)
    try:
        lock.execute("BEGIN EXCLUSIVE")
    except sqlite3.OperationalError:
        lock.close()
        raise RuntimeError("Another server is already using this database. Stop it first.") from None
    try:
        yield
    finally:
        lock.close()


class Database:
    def __init__(self, path: Path | str):
        self.path = str(path)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        """One short transaction: commits on success, rolls back on error."""
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def load_dataset(self, data: Path = ROOT / "data") -> None:
        """Replace the reference data. Runs, approvals and incidents are kept."""
        services = json.loads((data / "services.json").read_text(encoding="utf-8"))
        documents = [
            (doc_id, "procedure", title.strip(), content.strip(), "synthetic")
            for doc_id, title, content in re.findall(
                r"^## (\S+) \| (.+?)\n(.*?)(?=^## |\Z)",
                (data / "procedures.md").read_text(encoding="utf-8"), re.M | re.S)
        ]
        for line in (data / "history.jsonl").read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            documents.append((item["doc_id"], "history", item["title"], item["content"], item["source"]))

        with self.connect() as db:
            for table in ("services", "services_fts", "kb_fts"):
                db.execute(f"DELETE FROM {table}")
            for s in services:
                updated = datetime.now(timezone.utc) - timedelta(minutes=s["updated_minutes_ago"])
                db.execute("INSERT INTO services VALUES (?,?,?,?,?,?,?,?)", (
                    s["service_name"], s["display_name"], s["description"], s["location"],
                    s["status"], s["details"], updated.isoformat(timespec="seconds"), s["mock_behaviour"]))
                db.execute("INSERT INTO services_fts VALUES (?,?,?)",
                           (s["service_name"], s["display_name"], s["description"]))
            keep = [d[0] for d in documents]
            db.execute(f"DELETE FROM kb_documents WHERE doc_id NOT IN ({','.join('?' * len(keep))})", keep)
            for d in documents:
                # Keep a saved embedding only while the text it was made from is unchanged.
                db.execute("""INSERT INTO kb_documents (doc_id, kind, title, content, source) VALUES (?,?,?,?,?)
                    ON CONFLICT (doc_id) DO UPDATE SET kind=excluded.kind, source=excluded.source,
                    embedding=CASE WHEN title=excluded.title AND content=excluded.content THEN embedding END,
                    embedding_model=CASE WHEN title=excluded.title AND content=excluded.content THEN embedding_model END,
                    title=excluded.title, content=excluded.content""", d)
                db.execute("INSERT INTO kb_fts VALUES (?,?,?,?)", d[:4])
