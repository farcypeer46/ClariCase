"""Original issue IDs stay intact; canonical IDs are explicit metadata only."""
import csv
import hashlib
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def issue_catalog():
    with (ROOT / "data/processed/issue_mapping.csv").open() as f:
        return {r["product_issue_id"]: {"team_id": r["team_id"],
                "label": r["product_issue_label"]} for r in csv.DictReader(f)}


@lru_cache(maxsize=1)
def team_catalog():
    with (ROOT / "data/processed/team_mapping.csv").open() as f:
        return {r["team_id"]: r["team_name"] for r in csv.DictReader(f)}


@lru_cache(maxsize=1)
def catalog_version():
    return hashlib.sha256((ROOT / "data/processed/issue_mapping.csv").read_bytes()).hexdigest()
