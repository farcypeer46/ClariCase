"""Complaint storage for the intake app.

Supabase when deployed; a local SQLite file for development when no
Supabase secrets are configured. Both expose add(), add_many(), get(),
update(), assign() and fetch_recent().
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from src.app.pii import mask
from src.obs import logsetup

# Child of the shared ``claricase`` logger (Req 1.4). Obtained at import without
# side effects: ``get_logger`` only names a logger, it never attaches handlers,
# so importing this module can never trigger logging configuration or a circular
# import. Shared by every store operation in this module.
_log = logsetup.get_logger(__name__)

TABLE = "complaints"
LOCAL_DB = Path(__file__).resolve().parents[2] / "data" / "app" / "complaints.db"

# No 0/O or 1/I, so IDs are easy to read back.
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
COLUMNS = ["tracking_id", "submitted_at", "complaint_text", "team_id",
           "team_name", "confidence", "status", "issue_id", "issue_label",
           "route", "prediction_metadata", "issue_status", "confidence_scope"]
# Added after the first release; nullable so older rows stay valid.
ADDED_COLUMNS = {"prediction_metadata": "TEXT", "review_history": "TEXT",
                 "version": "INTEGER NOT NULL DEFAULT 0", "issue_status": "TEXT",
                 "reviewed_by": "TEXT", "confidence_scope": "TEXT","issue_id": "TEXT", "issue_label": "TEXT", "route": "TEXT",
                 "decision_record": "TEXT", "explanation": "TEXT",
                 "explanation_audit": "TEXT",
                 # Set when an admin assigns a "needs review" complaint.
                 "model_team_id": "TEXT", "model_team_name": "TEXT",
                 "reviewed_at": "TEXT", "review_note": "TEXT"}
# Columns update() may write. JSON text in SQLite, jsonb in Supabase.
JSON_COLUMNS = ("decision_record", "explanation", "explanation_audit",
                "prediction_metadata", "review_history")
UPDATABLE_COLUMNS = frozenset(("decision_record", "explanation", "explanation_audit"))
STATUS_BY_ROUTE = {"auto": "Routed", "review": "Under review"}
ASSIGNED = "Assigned"
REVIEW_NOTE_MAX = 500
# Columns the admin dashboard reads; the large decision record is left out.
DASHBOARD_COLUMNS = ["tracking_id", "submitted_at", "complaint_text", "team_id",
                     "team_name", "confidence", "status", "issue_id",
                     "issue_label", "route", "explanation"]
REVIEW_COLUMNS = ["model_team_id", "model_team_name", "reviewed_at",
                  "review_note", "version", "issue_status", "reviewed_by", "confidence_scope"]
DASHBOARD_MAX_ROWS = 50_000
PAGE_SIZE = 1000   # Supabase returns at most 1,000 rows per request.


def new_tracking_id() -> str:
    # Random, not sequential, so one user cannot guess another's ID.
    return "CC-" + "".join(secrets.choice(ALPHABET) for _ in range(26))


def normalise_tracking_id(raw: str) -> str:
    tid = raw.strip().upper()
    return tid if tid.startswith("CC-") else f"CC-{tid}"


def assignment_fields(row: dict, team_id: str, team_name: str,
                      note: str | None = None,
                      now: datetime | None = None, *, issue_id: str | None = None,
                      issue_label: str | None = None, reviewer: str = "local reviewer") -> dict:
    """Columns to write when an admin assigns a complaint to a team.

    The model's original choice is kept in model_team_*; if the complaint
    was already assigned once, the first recorded model choice is preserved.
    """
    if not team_id or not team_name:
        raise ValueError("a team is required")
    now = now or datetime.now(timezone.utc)
    note = mask((note or "").strip())[:REVIEW_NOTE_MAX] or None
    if issue_id:
        from src.app.taxonomy import issue_catalog
        entry = issue_catalog().get(issue_id)
        if not entry or entry["team_id"] != team_id:
            raise ValueError("Issue must belong to the selected team")
        issue_label = entry["label"]
    history = list(row.get("review_history") or [])
    history.append({"at": now.isoformat(), "reviewer": reviewer,
                    "before": {k: row.get(k) for k in
                               ("team_id", "issue_id", "status", "confidence", "explanation")},
                    "after": {"team_id": team_id, "issue_id": issue_id}, "note": note})
    return {
        "team_id": team_id,
        "team_name": team_name,
        "status": ASSIGNED,
        "model_team_id": row.get("model_team_id") or row["team_id"],
        "model_team_name": row.get("model_team_name") or row["team_name"],
        "reviewed_at": now.isoformat(timespec="seconds"),
        "review_note": note,
        "reviewed_by": reviewer,
        "version": int(row.get("version") or 0) + 1,
        "review_history": history,
        "issue_id": issue_id, "issue_label": issue_label if issue_id else None,
        "issue_status": "reviewed" if issue_id else "unresolved",
        "confidence_scope": "original_model",
        "explanation": None, "decision_record": None, "explanation_audit": None,
        "route": "review",

    }


def build_record(text: str, prediction: dict) -> dict:
    top_issue = (prediction.get("issue_top_k") or [{}])[0]
    route = prediction.get("route")
    return {
        "tracking_id": new_tracking_id(),
        "submitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # Masked here as well as at intake, so no caller can write raw text.
        # mask() is idempotent, so the second pass is a no-op.
        "complaint_text": mask(text),
        "team_id": prediction["predicted_team_id"],
        "team_name": prediction["predicted_team_name"],
        "confidence": round(prediction["confidence"], 4),
        "status": STATUS_BY_ROUTE.get(route, "Received"),
        "issue_id": top_issue.get("issue_id"),
        "issue_label": top_issue.get("issue_label"),
        "route": route,
        "prediction_metadata": {"original_prediction": prediction},
        "confidence_scope": "team_model",
        "issue_status": prediction.get("issue_result", {}).get("status", "proposed"),
    }


def issue_retry_fields(row, prediction, expected_version):
    if (row["version"] != expected_version or row["status"] == ASSIGNED
            or row.get("issue_status") != "unavailable"):
        raise ReviewConflict("Complaint changed before issue retry was saved")
    if prediction["predicted_team_id"] != row["team_id"]:
        raise ValueError("Issue retry cannot change the team")
    top = (prediction.get("issue_top_k") or [{}])[0]
    iid = top.get("issue_id")
    label = None
    if iid:
        from src.app.taxonomy import issue_catalog
        entry = issue_catalog().get(iid)
        if not entry or entry["team_id"] != row["team_id"]:
            raise ValueError("Issue must belong to the saved team")
        label = entry["label"]
    metadata = dict(row.get("prediction_metadata") or {})
    history = list(metadata.get("issue_retry_history") or [])
    history.append({"at": datetime.now(timezone.utc).isoformat(), "prediction": prediction})
    metadata.update(latest_prediction=prediction, issue_retry_history=history)
    fields = {"issue_id": iid, "issue_label": label,
              "issue_status": prediction["issue_result"]["status"],
              "status": "Under review", "route": "review",
              "prediction_metadata": metadata, "version": expected_version + 1,
              "explanation": None, "decision_record": None, "explanation_audit": None}
    return fields


class SupabaseStore:
    persistent = True
    backend = "supabase"

    def __init__(self, url: str, key: str):
        from supabase import ClientOptions, create_client
        self.client = create_client(url, key, options=ClientOptions(
            auto_refresh_token=False, persist_session=False,
            postgrest_client_timeout=10, postgrest_client_retry=False))

    def verify_schema(self):
        columns = list(dict.fromkeys(COLUMNS + list(ADDED_COLUMNS)))
        try:
            self.client.table(TABLE).select(",".join(columns)).limit(0).execute()
        except Exception:
            raise RuntimeError("Supabase is unavailable or its complaints schema needs src/app/migrations/20261205_workspace_reliability.sql") from None

    def batch_outcomes(self, tracking_ids):
        ids = list(dict.fromkeys(tracking_ids))
        records = {}
        for offset in range(0, len(ids), 100):
            rows = (self.client.table(TABLE)
                    .select("tracking_id,team_name,issue_label,confidence,status,issue_status")
                    .in_("tracking_id", ids[offset:offset + 100]).execute().data)
            records.update((row["tracking_id"], row) for row in rows)
        return records

    def save_issue_retry(self, tracking_id, prediction, expected_version):
        row = self.get(tracking_id)
        if row is None:
            raise KeyError(tracking_id)
        fields = issue_retry_fields(row, prediction, expected_version)
        changed = (self.client.table(TABLE).update(fields)
                   .eq("tracking_id", tracking_id).eq("version", expected_version)
                   .neq("status", ASSIGNED).eq("issue_status", "unavailable").execute().data)
        if not changed:
            raise ReviewConflict("Complaint changed before issue retry was saved")
        return changed[0]

    def add(self, record: dict) -> None:
        # Log the operation and outcome without logging the record contents or
        # any secret (Req 3.5, 7.2, 7.3, Property 3). On failure the store type
        # and the returned error message are logged (this captures the Supabase
        # permission-denied message) before re-raising the original exception.
        try:
            self.client.table(TABLE).upsert(record, on_conflict="tracking_id", ignore_duplicates=True).execute()
            saved = self.get(record["tracking_id"])
            if saved is None or saved["complaint_text"] != record["complaint_text"]:
                raise ValueError("Receipt verification failed")
        except Exception as exc:
            _log.error(
                "SupabaseStore.add failed",

                extra={"step": "store_add", "store": "SupabaseStore",
                       "rows": 1, "error": type(exc).__name__},
            )
            raise
        _log.info(
            "SupabaseStore.add succeeded",
            extra={"step": "store_add", "store": "SupabaseStore", "rows": 1},
        )

    def add_many(self, records: list[dict]) -> None:
        # One request, so the batch is saved whole or not at all.
        count = len(records)
        try:
            if records:
                self.client.table(TABLE).upsert(records, on_conflict="tracking_id", ignore_duplicates=True).execute()
                for record in records:
                    saved = self.get(record["tracking_id"])
                    if saved is None or saved["complaint_text"] != record["complaint_text"]:
                        raise ValueError("Receipt verification failed")
        except Exception as exc:
            _log.error(
                "SupabaseStore.add_many failed",

                extra={"step": "store_add_many", "store": "SupabaseStore",
                       "rows": count, "error": type(exc).__name__},
            )
            raise
        _log.info(
            "SupabaseStore.add_many succeeded",
            extra={"step": "store_add_many", "store": "SupabaseStore",
                   "rows": count},
        )

    def get(self, tracking_id: str) -> dict | None:
        try:
            rows = (self.client.table(TABLE).select("*")
                    .eq("tracking_id", tracking_id).limit(1).execute().data)
        except Exception as exc:
            _log.error(
                "SupabaseStore.get failed",

                extra={"step": "store_get", "store": "SupabaseStore",
                       "error": type(exc).__name__},
            )
            raise
        _log.info(
            "SupabaseStore.get succeeded",
            extra={"step": "store_get", "store": "SupabaseStore",
                   "rows": len(rows)},
        )
        return rows[0] if rows else None

    def update(self, tracking_id: str, fields: dict, expected_version: int = 0) -> None:
        _check_fields(fields)
        try:
            changed = (self.client.table(TABLE).update(fields)
                       .eq("tracking_id", tracking_id).eq("version", expected_version).execute().data)
            if not changed:
                raise ReviewConflict("Decision changed before explanation was saved")
        except Exception as exc:
            _log.error(
                "SupabaseStore.update failed",

                extra={"step": "store_update", "store": "SupabaseStore",
                       "error": type(exc).__name__},
            )
            raise
        _log.info(
            "SupabaseStore.update succeeded",
            extra={"step": "store_update", "store": "SupabaseStore"},
        )

    def assign(self, tracking_id: str, team_id: str, team_name: str,
               note: str | None = None, *, issue_id: str | None = None,
               reviewer: str = "local reviewer", expected_version: int | None = None) -> dict:
        row = self.get(tracking_id)
        if row is None:
            raise KeyError(tracking_id)
        version = int(row.get("version") or 0)
        if expected_version is not None and version != expected_version:
            raise ReviewConflict("Complaint changed; refresh before assigning")
        fields = assignment_fields(row, team_id, team_name, note,
                                   issue_id=issue_id, reviewer=reviewer)
        try:
            changed = (self.client.table(TABLE).update(fields)
                       .eq("tracking_id", tracking_id).eq("version", version).execute().data)
            if not changed:
                raise ReviewConflict("Complaint changed; refresh before assigning")
        except Exception as exc:
            _log.error(
                "SupabaseStore.assign failed",

                extra={"step": "store_assign", "store": "SupabaseStore",
                       "error": type(exc).__name__},
            )
            raise
        _log.info(
            "SupabaseStore.assign succeeded",
            extra={"step": "store_assign", "store": "SupabaseStore"},
        )
        return {**row, **fields}

    def pending_page(self, offset=0, limit=200, team=None):
        query = self.client.table(TABLE).select(",".join(DASHBOARD_COLUMNS + REVIEW_COLUMNS), count="exact").eq("status", "Under review")
        if team:
            query = query.eq("team_id", team)
        result = query.order("confidence").order("submitted_at").order("tracking_id").range(offset, offset + limit - 1).execute()
        return result.data, result.count

    def fetch_recent(self, limit: int = DASHBOARD_MAX_ROWS) -> list[dict]:
        """Newest complaints first, for the admin dashboard."""
        return self._fetch(DASHBOARD_COLUMNS + REVIEW_COLUMNS, limit)

    def activity_rows(self, limit: int = DASHBOARD_MAX_ROWS) -> list[dict]:
        """Only non-narrative fields needed by the atlas; no complaint text."""
        return self._fetch(["team_id", "status", "submitted_at"], limit)

    def _fetch(self, columns: list[str], limit: int) -> list[dict]:
        rows: list[dict] = []
        cols = ", ".join(columns)
        try:
            while len(rows) < limit:
                start = len(rows)
                end = min(start + PAGE_SIZE, limit) - 1      # inclusive
                page = (self.client.table(TABLE).select(cols)
                        .order("submitted_at", desc=True)
                        .order("tracking_id")
                        .range(start, end).execute().data)
                rows.extend(page)
                if len(page) < end - start + 1:               # last page
                    break
        except Exception as exc:
            _log.error(
                "SupabaseStore._fetch failed",

                extra={"step": "store_fetch", "store": "SupabaseStore",
                       "rows": len(rows), "error": type(exc).__name__},
            )
            raise
        _log.info(
            "SupabaseStore._fetch succeeded",
            extra={"step": "store_fetch", "store": "SupabaseStore",
                   "rows": len(rows)},
        )
        return rows


class ReviewConflict(RuntimeError):
    pass


def _encode(name, value):
    return json.dumps(value) if name in JSON_COLUMNS and value is not None else value


def _check_fields(fields: dict) -> None:
    unknown = set(fields) - UPDATABLE_COLUMNS
    if unknown:
        raise ValueError(f"cannot update columns: {sorted(unknown)}")


class LocalStore:
    persistent = False
    backend = "sqlite"

    def __init__(self, path: Path = LOCAL_DB):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.execute(f"""CREATE TABLE IF NOT EXISTS {TABLE} (
                tracking_id TEXT PRIMARY KEY,
                submitted_at TEXT NOT NULL,
                complaint_text TEXT NOT NULL,
                team_id TEXT NOT NULL,
                team_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'Received')""")
            # Bring databases created before ADDED_COLUMNS up to date.
            have = {r["name"] for r in con.execute(
                f"PRAGMA table_info({TABLE})")}
            for name, sql_type in ADDED_COLUMNS.items():
                if name not in have:
                    con.execute(f"ALTER TABLE {TABLE} ADD COLUMN {name} {sql_type}")
            con.execute(f"CREATE INDEX IF NOT EXISTS complaints_pending ON {TABLE}(status, confidence, submitted_at, tracking_id)")

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    def batch_outcomes(self, tracking_ids):
        """Read current decisions in bounded queries without loading narratives."""
        ids = list(dict.fromkeys(tracking_ids))
        records = {}
        with self._connect() as con:
            for offset in range(0, len(ids), 500):
                chunk = ids[offset:offset + 500]
                rows = con.execute(
                    f"SELECT tracking_id, team_name, issue_label, confidence, status, issue_status "
                    f"FROM {TABLE} WHERE tracking_id IN ({','.join('?' for _ in chunk)})", chunk)
                records.update((r["tracking_id"], dict(r)) for r in rows)
        return records

    def save_issue_retry(self, tracking_id, prediction, expected_version):
        row = self.get(tracking_id)
        if row is None:
            raise KeyError(tracking_id)
        fields = issue_retry_fields(row, prediction, expected_version)
        with self._connect() as con:
            changed = con.execute(
                f"UPDATE {TABLE} SET {', '.join(f'{c} = ?' for c in fields)} "
                "WHERE tracking_id = ? AND version = ? AND status != ? AND issue_status = ?",
                [_encode(c, v) for c, v in fields.items()] +
                [tracking_id, expected_version, ASSIGNED, "unavailable"])
            if changed.rowcount != 1:
                raise ReviewConflict("Complaint changed before issue retry was saved")
        return {**row, **fields}

    def add(self, record: dict) -> None:
        # Mirror the SupabaseStore operation logging so local mode is traceable
        # too (Req 3.5, 7.2). Log the operation and outcome without logging the
        # record contents; on failure the store type and error message are
        # logged before re-raising the original exception.
        try:
            with self._connect() as con:
                existing = con.execute(f"SELECT complaint_text FROM {TABLE} WHERE tracking_id = ?", (record["tracking_id"],)).fetchone()
                if existing and existing[0] != record["complaint_text"]:
                    raise ValueError("Receipt belongs to a different complaint")
                con.execute(f"INSERT INTO {TABLE} ({', '.join(COLUMNS)}) "
                            f"VALUES ({', '.join('?' * len(COLUMNS))}) ON CONFLICT(tracking_id) DO NOTHING",
                            [_encode(c, record.get(c)) for c in COLUMNS])
        except Exception as exc:
            _log.error(
                "LocalStore.add failed",

                extra={"step": "store_add", "store": "LocalStore",
                       "rows": 1, "error": type(exc).__name__},
            )
            raise
        _log.info(
            "LocalStore.add succeeded",
            extra={"step": "store_add", "store": "LocalStore", "rows": 1},
        )

    def add_many(self, records: list[dict]) -> None:
        # One transaction, so the batch is saved whole or not at all.
        count = len(records)
        try:
            with self._connect() as con:
                for record in records:
                    existing = con.execute(f"SELECT complaint_text FROM {TABLE} WHERE tracking_id = ?", (record["tracking_id"],)).fetchone()
                    if existing and existing[0] != record["complaint_text"]:
                        raise ValueError("Receipt belongs to a different complaint")
                con.executemany(f"INSERT INTO {TABLE} ({', '.join(COLUMNS)}) "
                                f"VALUES ({', '.join('?' * len(COLUMNS))}) ON CONFLICT(tracking_id) DO NOTHING",
                                [[_encode(c, r.get(c)) for c in COLUMNS] for r in records])
        except Exception as exc:
            _log.error(
                "LocalStore.add_many failed",

                extra={"step": "store_add_many", "store": "LocalStore",
                       "rows": count, "error": type(exc).__name__},
            )
            raise
        _log.info(
            "LocalStore.add_many succeeded",
            extra={"step": "store_add_many", "store": "LocalStore",
                   "rows": count},
        )

    def get(self, tracking_id: str) -> dict | None:
        try:
            with self._connect() as con:
                row = con.execute(f"SELECT * FROM {TABLE} WHERE tracking_id = ?",
                                  (tracking_id,)).fetchone()
        except Exception as exc:
            _log.error(
                "LocalStore.get failed",

                extra={"step": "store_get", "store": "LocalStore",
                       "error": type(exc).__name__},
            )
            raise
        _log.info(
            "LocalStore.get succeeded",
            extra={"step": "store_get", "store": "LocalStore",
                   "rows": 1 if row else 0},
        )
        if not row:
            return None
        record = dict(row)
        # Decode JSON text so both stores return the same shapes.
        for name in JSON_COLUMNS:
            if record.get(name) is not None:
                record[name] = json.loads(record[name])
        return record

    def update(self, tracking_id: str, fields: dict, expected_version: int = 0) -> None:
        _check_fields(fields)
        if not fields:
            return
        # Column names come from the allow-list, never from the caller.
        names = [c for c in JSON_COLUMNS if c in fields]
        values = [None if fields[c] is None else json.dumps(fields[c])
                  for c in names]
        try:
            with self._connect() as con:
                changed = con.execute(f"UPDATE {TABLE} SET "
                            f"{', '.join(f'{c} = ?' for c in names)} "
                            f"WHERE tracking_id = ? AND version = ?", [*values, tracking_id, expected_version])
                if changed.rowcount != 1:
                    raise ReviewConflict("Decision changed before explanation was saved")
        except Exception as exc:
            _log.error(
                "LocalStore.update failed",

                extra={"step": "store_update", "store": "LocalStore",
                       "error": type(exc).__name__},
            )
            raise
        _log.info(
            "LocalStore.update succeeded",
            extra={"step": "store_update", "store": "LocalStore"},
        )

    def assign(self, tracking_id: str, team_id: str, team_name: str,
               note: str | None = None, *, issue_id: str | None = None,
               reviewer: str = "local reviewer", expected_version: int | None = None) -> dict:
        row = self.get(tracking_id)
        if row is None:
            raise KeyError(tracking_id)
        version = int(row.get("version") or 0)
        if expected_version is not None and version != expected_version:
            raise ReviewConflict("Complaint changed; refresh before assigning")
        fields = assignment_fields(row, team_id, team_name, note,
                                   issue_id=issue_id, reviewer=reviewer)
        try:
            with self._connect() as con:
                changed = con.execute(f"UPDATE {TABLE} SET "
                            f"{', '.join(f'{c} = ?' for c in fields)} "
                            f"WHERE tracking_id = ? AND version = ?",
                            [_encode(c, v) for c, v in fields.items()] + [tracking_id, version])
                if changed.rowcount != 1:
                    raise ReviewConflict("Complaint changed; refresh before assigning")
        except Exception as exc:
            _log.error(
                "LocalStore.assign failed",

                extra={"step": "store_assign", "store": "LocalStore",
                       "error": type(exc).__name__},
            )
            raise
        _log.info(
            "LocalStore.assign succeeded",
            extra={"step": "store_assign", "store": "LocalStore"},
        )
        return {**row, **fields}

    def activity_rows(self, limit: int = DASHBOARD_MAX_ROWS) -> list[dict]:
        with self._connect() as con:
            return [dict(row) for row in con.execute(
                f"SELECT team_id, status, submitted_at FROM {TABLE} ORDER BY submitted_at DESC LIMIT ?", (limit,)
            ).fetchall()]

    def pending_page(self, offset=0, limit=200, team=None):
        where = "status = ?" + (" AND team_id = ?" if team else "")
        args = ["Under review"] + ([team] if team else [])
        with self._connect() as con:
            total = con.execute(f"SELECT count(*) FROM {TABLE} WHERE {where}", args).fetchone()[0]
            rows = con.execute(f"SELECT * FROM {TABLE} WHERE {where} ORDER BY confidence, submitted_at, tracking_id LIMIT ? OFFSET ?",
                               [*args, limit, offset]).fetchall()
        out = []
        for row in rows:
            value = dict(row)
            for name in JSON_COLUMNS:
                if value.get(name) is not None:
                    value[name] = json.loads(value[name])
            out.append(value)
        return out, total

    def fetch_recent(self, limit: int = DASHBOARD_MAX_ROWS) -> list[dict]:
        """Newest complaints first, for the admin dashboard."""
        cols = DASHBOARD_COLUMNS + REVIEW_COLUMNS
        try:
            with self._connect() as con:
                rows = con.execute(
                    f"SELECT {', '.join(cols)} FROM {TABLE} "
                    f"ORDER BY submitted_at DESC LIMIT ?", (limit,)).fetchall()
        except Exception as exc:
            _log.error(
                "LocalStore.fetch_recent failed",

                extra={"step": "store_fetch", "store": "LocalStore",
                       "error": type(exc).__name__},
            )
            raise
        out = []
        for row in rows:
            record = dict(row)
            if record.get("explanation") is not None:
                record["explanation"] = json.loads(record["explanation"])
            out.append(record)
        _log.info(
            "LocalStore.fetch_recent succeeded",
            extra={"step": "store_fetch", "store": "LocalStore",
                   "rows": len(out)},
        )
        return out


def workspace_store() -> SupabaseStore | LocalStore:
    """Select the active API store; a configured Supabase never falls back silently."""
    url = os.getenv("SUPABASE_URL", "").strip()
    key = (os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_KEY") or "").strip()
    backend = os.getenv("CLARICASE_STORAGE", "supabase" if url or key else "sqlite").strip().lower()
    if backend == "supabase":
        from urllib.parse import urlsplit
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
                or parsed.query or parsed.fragment or parsed.path not in ("", "/")):
            raise RuntimeError("Set a valid HTTPS SUPABASE_URL")
        if not key or key.startswith("sb_publishable_"):
            raise RuntimeError("Set the backend-only SUPABASE_SECRET_KEY")
        store = SupabaseStore(url.rstrip("/"), key)
        store.verify_schema()
        return store
    if backend != "sqlite":
        raise RuntimeError("CLARICASE_STORAGE must be sqlite or supabase")
    from src.app.settings import data_directory, production
    if production():
        raise RuntimeError("Production requires Supabase storage")
    return LocalStore(data_directory() / "complaints.db")


def make_store(secrets) -> SupabaseStore | LocalStore:
    """Supabase when its secrets are configured, else the local SQLite file."""
    try:
        cfg = secrets["supabase"]
        url, key = cfg["url"], cfg["key"]
        # Log presence only, never the URL or key value (Req 3.5, 6.3,
        # Property 3). ``source`` names where the credentials came from (the
        # Streamlit secrets "supabase" section), not any value.
        _log.info(
            "store selected: SupabaseStore",
            extra={
                "store": "SupabaseStore",
                "reason": "supabase secrets configured",
                "source": "st.secrets[supabase]",
                "supabase_url_present": bool(url),
                "supabase_key_present": bool(key),
            },
        )
        return SupabaseStore(url, key)
    except (KeyError, FileNotFoundError, TypeError) as exc:
        from src.app.settings import production
        if production():
            raise RuntimeError("Production requires configured Supabase storage") from None
        # Fell back to the local SQLite store because the Supabase secrets were
        # absent or malformed. Record why without logging any value (Req 3.5,
        # 6.3, Property 3): ``type(exc).__name__`` names the failure (for
        # example a missing key) without exposing the secrets mapping contents.
        _log.info(
            "store selected: LocalStore",
            extra={
                "store": "LocalStore",
                "reason": f"supabase secrets unavailable ({type(exc).__name__})",
                "source": "st.secrets[supabase]",
                "supabase_url_present": False,
                "supabase_key_present": False,
            },
        )
        return LocalStore()
