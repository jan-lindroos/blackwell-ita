"""Every artifact's home is the Hugging Face hub.

Where compute nodes have no internet, as assumed on Sulis, set
``$BLACKWELL_ITA_LOCAL_HUB`` to a directory and ``HF_HUB_OFFLINE=1``. Uploads
then land in that directory, laid out as ``<repository>/<prefix>/<file>``,
and reads look there first, then in the Hugging Face cache that ``prefetch``
filled. ``push``, run where there is internet, uploads the directory, then
refreshes the cache and removes what it uploaded, so the hub's copy, and any
later change to it, is what jobs read from then on.

Every artifact derived from a trained model records that model's identity,
its provenance, as a JSON object of model name to identity: in an npz under
``PROVENANCE_KEY``, in a parquet file in its metadata. An artifact whose
provenance does not match the current models is rebuilt from scratch, never
reused or added to. An artifact or model from before provenance was recorded
reads as ``UNRECORDED``, so it stays usable only alongside other such models.
"""

import json
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from huggingface_hub import (
    HfApi,
    constants,
    file_exists,
    hf_hub_download,
    snapshot_download,
    try_to_load_from_cache,
)

ARTIFACTS_REPOSITORY = "blackwell-ita/artifacts"
REWARD_MODELS_REPOSITORY = "blackwell-ita/reward-models"
DATASET_REPOSITORIES = {ARTIFACTS_REPOSITORY}
LOCAL_HUB_VARIABLE = "BLACKWELL_ITA_LOCAL_HUB"
PROVENANCE_KEY = "__provenance__"
UNRECORDED = "unrecorded"
# Model files a reward model never loads; Llama ships a second copy in original/
UNUSED_MODEL_FILES = [
    "*.bin",
    "*.pth",
    "*.gguf",
    "*.onnx",
    "*.h5",
    "*.msgpack",
    "original/*",
]


def local_hub() -> Path | None:
    """The local stand-in for the hub, when ``$BLACKWELL_ITA_LOCAL_HUB`` is set."""
    directory = os.environ.get(LOCAL_HUB_VARIABLE)
    return Path(directory) if directory else None


def local_hub_path(repository_id: str, filename: str, prefix: str) -> Path | None:
    """Where ``filename`` sits in the local hub, if there is one."""
    directory = local_hub()
    return None if directory is None else directory / repository_id / prefix / filename


def repository_type(repository_id: str) -> str:
    """Artifacts live in a dataset repository, checkpoints in a model one."""
    return "dataset" if repository_id in DATASET_REPOSITORIES else "model"


def hub_file_exists(repository_id: str, filename: str, prefix: str) -> bool:
    """Whether ``filename`` exists under ``prefix``, locally or on the hub.

    Offline, the hub's copy counts only if it is in the cache.
    """
    local_path = local_hub_path(repository_id, filename, prefix)
    if local_path is not None and local_path.exists():
        return True
    if constants.HF_HUB_OFFLINE:
        return isinstance(
            try_to_load_from_cache(
                repository_id,
                f"{prefix}/{filename}",
                repo_type=repository_type(repository_id),
            ),
            str,
        )
    return file_exists(
        repository_id,
        f"{prefix}/{filename}",
        repo_type=repository_type(repository_id),
    )


def download_hub_file(repository_id: str, filename: str, prefix: str) -> Path:
    """Download ``filename`` from under ``prefix``, returning its local path."""
    local_path = local_hub_path(repository_id, filename, prefix)
    if local_path is not None and local_path.exists():
        return local_path
    return Path(
        hf_hub_download(
            repository_id,
            f"{prefix}/{filename}",
            repo_type=repository_type(repository_id),
        )
    )


def upload_hub_file(repository_id: str, local_path: Path, prefix: str) -> None:
    """Upload ``local_path`` under ``prefix``, keeping its filename.

    With a local hub the file is copied there instead, atomically.
    """
    target_path = local_hub_path(repository_id, local_path.name, prefix)
    if target_path is not None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        partial_path = target_path.with_name(target_path.name + ".partial")
        shutil.copyfile(local_path, partial_path)
        os.replace(partial_path, target_path)
        return
    hub_api = HfApi()
    hub_api.create_repo(
        repository_id, repo_type=repository_type(repository_id), exist_ok=True
    )
    hub_api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo=f"{prefix}/{local_path.name}",
        repo_id=repository_id,
        repo_type=repository_type(repository_id),
    )


def is_current(recorded: dict[str, str], provenance: dict[str, str]) -> bool:
    """Whether an artifact that recorded ``recorded`` came from these models."""
    return all(
        recorded.get(name, UNRECORDED) == identity
        for name, identity in provenance.items()
    )


def recorded_provenance(dataframe: pd.DataFrame) -> dict[str, str]:
    """The provenance a parquet file was uploaded with, empty if none."""
    return json.loads(dataframe.attrs.get("provenance", "{}"))


def upload_dataframe(
    repository_id: str,
    filename: str,
    dataframe: pd.DataFrame,
    prefix: str,
    provenance: dict[str, str] | None = None,
) -> None:
    """Upload ``dataframe`` as parquet under ``prefix``, recording ``provenance``."""
    with tempfile.TemporaryDirectory() as temporary_directory:
        local_path = Path(temporary_directory) / filename
        dataframe = dataframe.copy()
        dataframe.attrs = (
            {} if provenance is None else {"provenance": json.dumps(provenance)}
        )
        dataframe.to_parquet(local_path)
        upload_hub_file(repository_id, local_path, prefix)


def read_hub_dataframe(repository_id: str, filename: str, prefix: str) -> pd.DataFrame:
    """Read a parquet file from under ``prefix``."""
    return pd.read_parquet(download_hub_file(repository_id, filename, prefix))


def ensure_hub_dataframe(
    repository_id: str,
    filename: str,
    prefix: str,
    build: Callable[[], pd.DataFrame],
    provenance: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Build and upload ``filename`` unless the hub has it, then read it back.

    With ``provenance``, a file built from other models is rebuilt.
    """
    if hub_file_exists(repository_id, filename, prefix):
        dataframe = read_hub_dataframe(repository_id, filename, prefix)
        if provenance is None or is_current(recorded_provenance(dataframe), provenance):
            return dataframe
        print(f"{prefix}/{filename} was built from other models: rebuilding it")
    upload_dataframe(repository_id, filename, build(), prefix, provenance)
    return read_hub_dataframe(repository_id, filename, prefix)


def push_local_hub(refresh_cache: Callable[[], None]) -> list[str]:
    """Upload everything in the local hub, one commit per repository, then
    call ``refresh_cache`` and remove the uploaded files from the local hub.

    Reads prefer the local hub, so a file left there would hide any later
    change to the hub's copy. The cache is refreshed first so that an
    offline job never finds a file in neither place. A file a job rewrote
    during the push stays, for the next push. Returns the files pushed.
    """
    directory = local_hub()
    if directory is None:
        raise RuntimeError(f"${LOCAL_HUB_VARIABLE} is not set")
    pushed_files = {
        path: path.stat().st_mtime_ns
        for repository_id in [ARTIFACTS_REPOSITORY, REWARD_MODELS_REPOSITORY]
        for path in (directory / repository_id).rglob("*")
        if path.is_file() and path.suffix != ".partial"
    }
    for repository_id in [ARTIFACTS_REPOSITORY, REWARD_MODELS_REPOSITORY]:
        if any(path.is_relative_to(directory / repository_id) for path in pushed_files):
            HfApi().upload_folder(
                folder_path=directory / repository_id,
                repo_id=repository_id,
                repo_type=repository_type(repository_id),
                ignore_patterns=["*.partial"],
                commit_message="Push results computed offline",
            )
    refresh_cache()
    for path, modified in pushed_files.items():
        if path.stat().st_mtime_ns == modified:
            path.unlink()
    return sorted(str(path.relative_to(directory)) for path in pushed_files)


def prefetch(encoder_names: list[str], prefixes: dict[str, list[str]]) -> None:
    """Fill the cache with model weights and hub files for offline jobs.

    ``prefixes`` maps each repository to the prefixes to fetch whole.
    """
    for encoder_name in encoder_names:
        snapshot_download(encoder_name, ignore_patterns=UNUSED_MODEL_FILES)
    for repository_id, repository_prefixes in prefixes.items():
        snapshot_download(
            repository_id,
            repo_type=repository_type(repository_id),
            allow_patterns=[f"{prefix}/*" for prefix in repository_prefixes],
        )
