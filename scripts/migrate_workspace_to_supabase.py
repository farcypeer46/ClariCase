"""Copy a stopped workspace's SQLite records into Supabase without overwrites.

Pass --source and --backup-dir. An optional --env-file supplies private server
configuration. Dry-run is the default; --apply backs up and copies records.
Keep the source app stopped throughout migration, verification, and switchover.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.app.storage import ADDED_COLUMNS, COLUMNS, JSON_COLUMNS, workspace_store


def read_records(source):
    with sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("select * from complaints order by tracking_id").fetchall()
    allowed = set(COLUMNS) | set(ADDED_COLUMNS)
    records = []
    for row in rows:
        record = {k: row[k] for k in row.keys() if k in allowed}
        for field in JSON_COLUMNS:
            if record.get(field) is not None:
                record[field] = json.loads(record[field])
        records.append(record)
    return records


def equivalent(source, target):
    for key, value in source.items():
        other = target.get(key)
        if key in ("submitted_at", "reviewed_at") and value and other:
            if datetime.fromisoformat(value.replace("Z", "+00:00")) != datetime.fromisoformat(other.replace("Z", "+00:00")):
                return False
        elif key == "confidence" and value is not None and other is not None:
            if not math.isclose(float(value), float(other), abs_tol=1e-6):
                return False
        elif value != other:
            return False
    return True


def migrate(source, backup_dir, store, apply=False):
    records = read_records(source)
    existing, missing = 0, []
    # Check all collisions before copying any rows. Never overwrite a newer
    # cloud review with an older local snapshot.
    for record in records:
        saved = store.get(record["tracking_id"])
        if saved is None:
            missing.append(record)
        elif equivalent(record, saved):
            existing += 1
        else:
            raise RuntimeError("A receipt has different data in Supabase; no records were copied")
    result = {"source_rows": len(records), "already_present": existing,
              "rows_to_copy": len(missing), "copied": 0, "verified": False}
    if not apply:
        return result
    backup_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    backup = backup_dir / (source.stem + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".db")
    fd = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    with sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True) as original:
        with sqlite3.connect(backup) as destination:
            original.backup(destination)
    if read_records(backup) != records:
        raise RuntimeError("Source changed during backup; stop intake and retry")
    for record in missing:
        store.add(record)
    for record in records:
        saved = store.get(record["tracking_id"])
        if saved is None or not equivalent(record, saved):
            raise RuntimeError("Migration verification failed; source database and backup are retained")
    if read_records(source) != records:
        raise RuntimeError("Source changed during migration; stop intake and retry before switching")
    result.update(copied=len(missing), verified=True, backup=str(backup))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--backup-dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.env_file:
        from dotenv import load_dotenv
        load_dotenv(args.env_file, override=True)
    os.environ["CLARICASE_STORAGE"] = "supabase"
    try:
        result = migrate(args.source, args.backup_dir, workspace_store(), args.apply)
    except Exception as exc:
        print("Migration stopped safely:", type(exc).__name__, file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
