import pandas as pd
from conftest import fail

from blackwell_ita import hub
from blackwell_ita.hub import (
    ARTIFACTS_REPOSITORY,
    UNRECORDED,
    download_hub_file,
    ensure_hub_dataframe,
    hub_file_exists,
    read_hub_dataframe,
    upload_dataframe,
)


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


def test_without_a_local_hub_sync_only_refreshes_the_cache(monkeypatch):
    monkeypatch.delenv(hub.LOCAL_HUB_VARIABLE, raising=False)
    monkeypatch.setattr(hub, "HfApi", fail)
    refreshed = []
    assert hub.sync_local_hub(lambda: refreshed.append(True)) == []
    assert refreshed == [True]


def test_sync_uploads_then_refreshes_the_cache_then_empties_the_local_hub(
    offline_local_hub, monkeypatch
):
    upload_dataframe(ARTIFACTS_REPOSITORY, "table.parquet", pd.DataFrame(), "prefix")
    events = []

    class RecordingApi:
        def upload_folder(self, folder_path, repo_id, **keywords):
            # Every file is still there to upload
            events.append(
                (
                    "upload",
                    repo_id,
                    sorted(p.name for p in folder_path.rglob("*.parquet")),
                )
            )

    monkeypatch.setattr(hub, "HfApi", RecordingApi)
    pushed = hub.sync_local_hub(
        lambda: events.append(
            (
                "refresh",
                hub_file_exists(ARTIFACTS_REPOSITORY, "table.parquet", "prefix"),
            )
        )
    )
    # The local copy outlives the refresh, so a job never finds the file nowhere
    assert events == [
        ("upload", ARTIFACTS_REPOSITORY, ["table.parquet"]),
        ("refresh", True),
    ]
    assert pushed == [f"{ARTIFACTS_REPOSITORY}/prefix/table.parquet"]
    # From now on reads go to the hub's copy, through the cache
    assert not hub_file_exists(ARTIFACTS_REPOSITORY, "table.parquet", "prefix")


def test_a_dataframe_built_from_other_models_is_rebuilt(offline_local_hub):
    builds = []

    def build(value):
        def make():
            builds.append(value)
            return pd.DataFrame({"value": [value]})

        return make

    def ensure(value, provenance):
        return ensure_hub_dataframe(
            ARTIFACTS_REPOSITORY, "grid.parquet", "prefix", build(value), provenance
        )["value"].tolist()

    # A file from before provenance stays usable with models from before it
    upload_dataframe(
        ARTIFACTS_REPOSITORY, "grid.parquet", pd.DataFrame({"value": [0]}), "prefix"
    )
    assert ensure(1, {"gold": UNRECORDED}) == [0]
    assert ensure(1, {"gold": "a"}) == [1]
    assert ensure(2, {"gold": "a"}) == [1]
    assert ensure(3, {"gold": "b"}) == [3]
    assert builds == [1, 3]
