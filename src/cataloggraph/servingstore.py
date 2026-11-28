"""Transactional local catalog and content-addressed inference cache."""

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


def digest(value):
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pair_key(left, right, model_version):
    return digest([model_version, sorted([digest(left), digest(right)])])


class Conflict(Exception):
    pass


class CatalogStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS catalog (
                    id TEXT PRIMARY KEY, payload TEXT NOT NULL, content_hash TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS state (
                    singleton INTEGER PRIMARY KEY CHECK(singleton = 1), revision INTEGER NOT NULL
                );
                INSERT OR IGNORE INTO state VALUES (1,0);
                CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, probability REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS builds (
                    version TEXT PRIMARY KEY, revision INTEGER NOT NULL, result TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS active (
                    singleton INTEGER PRIMARY KEY CHECK(singleton = 1), version TEXT NOT NULL
                );
            """)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def revision(db):
        return db.execute("SELECT revision FROM state").fetchone()[0]

    def upsert(self, records, expected=None):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            current = self.revision(db)
            if expected is not None and expected != current:
                # A lost response can be retried with the original precondition if
                # its requested state already exists. A conflicting edit still fails.
                if expected < current and all(
                    db.execute(
                        "SELECT 1 FROM catalog WHERE id=? AND content_hash=?",
                        (r["id"], digest(r)),
                    ).fetchone()
                    for r in records
                ):
                    return {"catalog_revision": current, "changed": 0}
                raise Conflict("Catalog revision changed")
            changed = 0
            for record in records:
                changed += db.execute(
                    """
                    INSERT INTO catalog VALUES (?,?,?)
                    ON CONFLICT(id) DO UPDATE SET payload=excluded.payload, content_hash=excluded.content_hash
                    WHERE content_hash <> excluded.content_hash
                """,
                    (record["id"], json.dumps(record), digest(record)),
                ).rowcount
            if changed:
                db.execute("UPDATE state SET revision=revision+1")
            return {"catalog_revision": self.revision(db), "changed": changed}

    def read(self, query="", limit=None, offset=0):
        with self.connection() as db:
            db.execute("BEGIN")
            # A literal substring search treats catalog text as data, including % and _.
            where = (
                " WHERE instr(lower(json_extract(payload, '$.title')), lower(?)) > 0"
                if query
                else ""
            )
            args = [query] if query else []
            count = db.execute("SELECT count(*) FROM catalog" + where, args).fetchone()[
                0
            ]
            sql = (
                "SELECT payload FROM catalog" + where + " ORDER BY id LIMIT ? OFFSET ?"
            )
            rows = db.execute(sql, [*args, -1 if limit is None else limit, offset])
            return self.revision(db), count, [json.loads(row[0]) for row in rows]

    def scores(self, keys):
        found = {}
        with self.connection() as db:
            for start in range(0, len(keys), 500):
                subset = keys[start : start + 500]
                placeholders = ",".join("?" for _ in subset)
                found.update(
                    db.execute(
                        f"SELECT key,probability FROM scores WHERE key IN ({placeholders})",
                        subset,
                    )
                )
        return found

    def save_scores(self, probabilities):
        with self.connection() as db:
            db.executemany(
                "INSERT OR IGNORE INTO scores VALUES (?,?)", probabilities.items()
            )

    def publish(self, revision, settings, result):
        version = digest([revision, settings, result.get("records", [])])
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if self.revision(db) != revision:
                raise Conflict("Catalog changed during rebuild")
            db.execute(
                "INSERT OR IGNORE INTO builds VALUES (?,?,?)",
                (version, revision, json.dumps(result)),
            )
            db.execute("INSERT OR REPLACE INTO active VALUES (1,?)", (version,))
        return version

    def build(self, version=None):
        with self.connection() as db:
            db.execute("BEGIN")
            if version:
                row = db.execute(
                    "SELECT version,revision,result FROM builds WHERE version=?",
                    (version,),
                ).fetchone()
            else:
                row = db.execute(
                    "SELECT version,revision,result FROM builds JOIN active USING(version)"
                ).fetchone()
            if row is None:
                return None
            current = self.revision(db)
            return {
                "version": row[0],
                "catalog_revision": row[1],
                "current_revision": current,
                "stale": row[1] != current,
                **json.loads(row[2]),
            }
