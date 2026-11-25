"""Inspectable persistent semantic, spatial, and episodic memory.

Task-execution traces live separately so the frozen memory snapshot does not
silently evolve during an embodiment-swap experiment.
"""
import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class MemoryStore:
    def __init__(self, path, writable=True):
        self.path = Path(path)
        self.writable = writable
        if writable:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.path)
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS entities (
                    entity_id TEXT PRIMARY KEY, label TEXT NOT NULL,
                    frame TEXT NOT NULL, xyz TEXT NOT NULL, attributes TEXT NOT NULL,
                    confidence REAL NOT NULL, origin TEXT NOT NULL, observed_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY, robot TEXT NOT NULL,
                    task_id TEXT NOT NULL, success INTEGER NOT NULL,
                    details TEXT NOT NULL, recorded_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS assertions (
                    assertion_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entity_id TEXT NOT NULL, predicate TEXT NOT NULL, value TEXT NOT NULL,
                    source TEXT NOT NULL, confidence REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS visual_observations (
                    observation_id TEXT PRIMARY KEY, entity_id TEXT NOT NULL,
                    robot TEXT NOT NULL, sensor TEXT NOT NULL, frame TEXT NOT NULL,
                    xyz TEXT NOT NULL, image_path TEXT, depth_path TEXT,
                    caption TEXT NOT NULL, confidence REAL NOT NULL, observed_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS embeddings (
                    entity_id TEXT NOT NULL, encoder TEXT NOT NULL, vector TEXT NOT NULL,
                    PRIMARY KEY(entity_id, encoder)
                );
            """)
            self.db.commit()
        else:
            self.db = sqlite3.connect(f"file:{self.path.resolve()}?mode=ro", uri=True)
        self.db.row_factory = sqlite3.Row

    def put_entity(self, entity_id, label, frame="world", xyz=(0.0, 0.0, 0.0),
                   attributes=None, confidence=1.0, origin="seed", observed_at=None):
        if not self.writable:
            raise PermissionError("Frozen benchmark memory is read-only")
        if len(xyz) != 3 or not 0 <= confidence <= 1:
            raise ValueError("Require 3D xyz and confidence in [0,1]")
        self.db.execute("""INSERT INTO entities VALUES (?,?,?,?,?,?,?,?)
            ON CONFLICT(entity_id) DO UPDATE SET label=excluded.label,
            frame=excluded.frame, xyz=excluded.xyz, attributes=excluded.attributes,
            confidence=excluded.confidence, origin=excluded.origin,
            observed_at=excluded.observed_at""",
            (entity_id, label, frame, canonical(list(xyz)), canonical(attributes or {}),
             confidence, origin, float(observed_at if observed_at is not None else time.time())))
        self.db.commit()

    def assert_fact(self, entity_id, predicate, value, source="observer", confidence=1.0):
        if not self.writable:
            raise PermissionError("Frozen benchmark memory is read-only")
        self.db.execute("INSERT INTO assertions(entity_id,predicate,value,source,confidence) VALUES(?,?,?,?,?)",
                        (entity_id, predicate, canonical(value), source, confidence))
        self.db.commit()

    def add_visual_observation(self, observation_id, entity_id, robot, sensor, frame, xyz,
                               caption, image_path=None, depth_path=None, confidence=1.0, observed_at=None):
        if not self.writable:
            raise PermissionError("Frozen benchmark memory is read-only")
        if len(xyz) != 3 or not 0 <= confidence <= 1:
            raise ValueError("Require 3D xyz and confidence in [0,1]")
        self.db.execute("INSERT INTO visual_observations VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (observation_id, entity_id, robot, sensor, frame, canonical(list(xyz)),
                         image_path, depth_path, caption, confidence,
                         float(observed_at if observed_at is not None else time.time())))
        self.db.commit()

    def attach_embedding(self, entity_id, encoder, vector):
        if not self.writable:
            raise PermissionError("Frozen benchmark memory is read-only")
        if not vector or not all(isinstance(x, (float, int)) and math.isfinite(x) for x in vector):
            raise ValueError("Embedding must contain finite numeric elements")
        self.db.execute("INSERT OR REPLACE INTO embeddings VALUES(?,?,?)",
                        (entity_id, encoder, canonical(list(vector))))
        self.db.commit()

    def vector_search(self, encoder, vector, limit=8):
        """Exact cosine search on stored vectors, with encoder match and dimension check."""
        norm_q = math.sqrt(sum(v*v for v in vector))
        if norm_q <= 0:
            raise ValueError("Nonzero query embedding required")
        candidates = []
        for row in self.db.execute("SELECT entity_id,vector FROM embeddings WHERE encoder=?", (encoder,)):
            other = json.loads(row["vector"])
            if len(other) != len(vector):
                continue
            norm = math.sqrt(sum(v*v for v in other))
            if norm <= 0:
                continue
            cos = sum(a*b for a,b in zip(vector, other))/(norm_q*norm)
            candidates.append({"entity_id": row["entity_id"], "cosine": round(cos, 6)})
        return sorted(candidates, key=lambda x: (-x["cosine"], x["entity_id"]))[:limit]

    def remember_episode(self, episode_id, robot, task_id, success, details):
        if not self.writable:
            raise PermissionError("Frozen benchmark memory is read-only")
        self.db.execute("INSERT INTO episodes VALUES (?,?,?,?,?,?)",
                        (episode_id, robot, task_id, int(success), canonical(details), time.time()))
        self.db.commit()

    def retrieve(self, text, frame=None, xyz=None, limit=8):
        """Lexical retrieval and optional same-frame spatial ranking; no invented TF transforms."""
        query_terms = {t.lower() for t in text.replace("_", " ").split() if len(t) > 2}
        captions = {}
        for row in self.db.execute("SELECT entity_id,caption FROM visual_observations"):
            captions[row["entity_id"]] = captions.get(row["entity_id"], "") + " " + row["caption"]
        result = []
        for row in self.db.execute("SELECT * FROM entities ORDER BY entity_id"):
            item = dict(row)
            item["xyz"] = json.loads(item["xyz"])
            item["attributes"] = json.loads(item["attributes"])
            haystack = f'{item["entity_id"]} {item["label"]} {canonical(item["attributes"])} {captions.get(item["entity_id"], "")}'.lower().replace("_", " ")
            matches = sum(t in haystack for t in query_terms)
            score = (matches / max(len(query_terms), 1)) + 0.2 * item["confidence"]
            if xyz is not None:
                if frame != item["frame"]:
                    continue  # never compare coordinates with mismatched frames
                score += 0.3 / (1 + math.dist(xyz, item["xyz"]))
            item["retrieval_score"] = round(score, 5)
            result.append(item)
        return sorted(result, key=lambda x: (-x["retrieval_score"], x["entity_id"]))[:limit]

    def export(self):
        data = {}
        for table in ("entities", "episodes", "assertions", "visual_observations", "embeddings"):
            data[table] = [dict(row) for row in self.db.execute(f"SELECT * FROM {table} ORDER BY 1")]
        return data

    def fingerprint(self):
        return hashlib.sha256(canonical(self.export()).encode()).hexdigest()

    def save_snapshot(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.export(), indent=2, sort_keys=True), encoding="utf-8")
        return self.fingerprint()

    @classmethod
    def from_snapshot(cls, snapshot_path, db_path):
        if Path(db_path).exists():
            Path(db_path).unlink()
        store = cls(db_path)
        data = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
        for table in ("entities", "episodes", "assertions", "visual_observations", "embeddings"):
            for row in data.get(table, []):
                cols = list(row)
                placeholders = ",".join("?" for _ in cols)
                store.db.execute(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders})", list(row.values()))
        store.db.commit()
        return store

    def close(self):
        self.db.close()
