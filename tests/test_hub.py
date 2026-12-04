import pandas as pd
import pytest

from blackwell_ita import hub
from blackwell_ita.hub import (
    ARTIFACTS_REPOSITORY,
    download_hub_file,
    hub_file_exists,
    read_hub_dataframe,
    upload_dataframe,
)


def fail(*arguments, **keywords):
    raise AssertionError("the hub was contacted")


@pytest.fixture
def offline_local_hub(tmp_path, monkeypatch):
    monkeypatch.setenv(hub.LOCAL_HUB_VARIABLE, str(tmp_path / "local-hub"))
    monkeypatch.setattr(hub.constants, "HF_HUB_OFFLINE", True)
    for name in ["file_exists", "hf_hub_download", "HfApi"]:
        monkeypatch.setattr(hub, name, fail)
    return tmp_path / "local-hub"


def test_uploads_land_in_the_local_hub_and_are_read_back(offline_local_hub):
    table = pd.DataFrame({"value": [1, 2]})
    upload_dataframe(ARTIFACTS_REPOSITORY, "table.parquet", table, "prefix")
    assert (
        offline_local_hub / ARTIFACTS_REPOSITORY / "prefix" / "table.parquet"
    ).exists()
    assert hub_file_exists(ARTIFACTS_REPOSITORY, "table.parquet", "prefix")
    assert read_hub_dataframe(ARTIFACTS_REPOSITORY, "table.parquet", "prefix").equals(
        table
    )
    assert not list(offline_local_hub.rglob("*.partial"))


def test_offline_a_file_exists_only_if_cached(offline_local_hub, monkeypatch):
    cached = {"prefix/cached.npz": "/cache/cached.npz"}
    monkeypatch.setattr(
        hub,
        "try_to_load_from_cache",
        lambda repository_id, filename, repo_type: cached.get(filename),
    )
    assert hub_file_exists(ARTIFACTS_REPOSITORY, "cached.npz", "prefix")
    assert not hub_file_exists(ARTIFACTS_REPOSITORY, "missing.npz", "prefix")


def test_without_a_local_hub_reads_go_to_the_hub(monkeypatch, tmp_path):
    monkeypatch.delenv(hub.LOCAL_HUB_VARIABLE, raising=False)
    monkeypatch.setattr(
        hub, "hf_hub_download", lambda *arguments, **keywords: str(tmp_path / "x")
    )
    assert download_hub_file(ARTIFACTS_REPOSITORY, "x", "prefix") == tmp_path / "x"


def test_push_needs_a_local_hub(monkeypatch):
    monkeypatch.delenv(hub.LOCAL_HUB_VARIABLE, raising=False)
    with pytest.raises(RuntimeError):
        hub.push_local_hub()
