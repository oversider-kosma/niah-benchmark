import glob
import os
import tomllib
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Optional


def get_version() -> str:
    pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    if tomllib and pyproject_path.is_file():
        try:
            with open(pyproject_path, "rb") as f:
                data = tomllib.load(f)
            return data.get("project", {}).get("version", "0.0.0-dev")
        except Exception:
            pass

    try:
        return pkg_version("niah-benchmark")
    except PackageNotFoundError:
        return "0.0.0-dev"


def get_api_key() -> str:
    return (os.getenv("NIAH_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()


def get_latest_log_file(pattern: str) -> Optional[str]:
    files = glob.glob(pattern)
    return max(files, key=os.path.getmtime) if files else None


def format_duration(seconds: float) -> str:
    if seconds <= 0 or seconds > 86400 * 7:
        return "--:--:--"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"
