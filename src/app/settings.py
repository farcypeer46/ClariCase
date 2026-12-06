"""Explicit runtime modes; production must never fall back to local storage."""
import os
from pathlib import Path
from zoneinfo import ZoneInfo


def production() -> bool:
    mode = os.getenv("CLARICASE_ENV", "development")
    if mode not in ("development", "demo", "production"):
        raise RuntimeError("CLARICASE_ENV must be development, demo or production")
    return mode == "production"


def data_directory() -> Path:
    default = Path(__file__).resolve().parents[2] / "data/app"
    path = Path(os.getenv("CLARICASE_DATA_DIR", str(default)))
    if os.getenv("CLARICASE_ENV") == "demo" and not path.is_absolute():
        raise RuntimeError("The demo requires an absolute persistent data directory")
    return path


def business_timezone():
    return ZoneInfo(os.getenv("CLARICASE_TIMEZONE", "America/New_York"))
