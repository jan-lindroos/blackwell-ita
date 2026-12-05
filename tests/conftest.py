import sys
from pathlib import Path

import pytest

from blackwell_ita import hub

# Lets test modules share stubs, such as the character tokenizer
sys.path.insert(0, str(Path(__file__).parent))


def fail(*arguments, **keywords):
    raise AssertionError("the hub was contacted")


@pytest.fixture
def offline_local_hub(tmp_path, monkeypatch):
    """A local hub, offline with an empty cache, that fails on any hub call."""
    monkeypatch.setenv(hub.LOCAL_HUB_VARIABLE, str(tmp_path / "local-hub"))
    monkeypatch.setattr(hub.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(
        hub, "try_to_load_from_cache", lambda *arguments, **keywords: None
    )
    for name in ["file_exists", "hf_hub_download", "HfApi"]:
        monkeypatch.setattr(hub, name, fail)
    return tmp_path / "local-hub"
