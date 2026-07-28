from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.support import load_stubbed_ingestor_module, load_stubbed_train_bundle


@pytest.fixture
def train_bundle(tmp_path: Path) -> tuple[Any, dict[str, Any], Path]:
    """``scripts/train.py`` loaded with stubbed heavy dependencies.

    Returns ``(module, state, model_root)`` where *state* records the calls made
    to the stubbed training backends and *model_root* is the experiment
    directory the entrypoint should populate.
    """
    return load_stubbed_train_bundle(tmp_path)


@pytest.fixture
def ingestor_module(tmp_path: Path) -> Any:
    """``zlbg.ingestor`` loaded with lightweight dependency stubs."""
    return load_stubbed_ingestor_module(tmp_path)
