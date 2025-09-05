"""
Store pathing utilities, such as fetching files in the repository.
"""

from pathlib import Path


def get_base_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    return get_base_dir() / "data"
