"""Load the pinned Video-MME metadata and cache the selected raw videos."""
import ast
from collections import defaultdict
from contextlib import contextmanager
import csv
import fcntl
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from methods import ROOT

REVISION = "ead1408f75b618502df9a1d8e0950166bf0a2a0b"
REPOS = ("lmms-lab/Video-MME", "VLM2Vec/Video-MME")
PARQUET = "videomme/test-00000-of-00001.parquet"
SPLITS = {"short": 0, "long": 1800}


def metadata(local):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    if local is not None and (local / "Video-MME.tsv").is_file():
        with (local / "Video-MME.tsv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        for row in rows:
            row["index"] = int(row["index"])
            row["candidates"] = ast.literal_eval(row["candidates"])
        return rows, local, REPOS[0]
    if local is not None and (local / PARQUET).is_file():
        return parquet_rows(local / PARQUET), local, REPOS[0]

    for repo in REPOS:
        try:
            path = Path(hf_hub_download(repo, PARQUET, repo_type="dataset", revision=REVISION, local_files_only=True))
        except LocalEntryNotFoundError:
            continue
        return parquet_rows(path), path.parent.parent, repo

    errors = []
    for repo in REPOS:
        try:
            path = Path(hf_hub_download(repo, PARQUET, repo_type="dataset", revision=REVISION))
        except (OSError, ValueError) as exc:
            errors.append(f"{repo}: {exc}")
            continue
        return parquet_rows(path), path.parent.parent, repo
    raise RuntimeError("Could not load pinned Video-MME metadata. " + " | ".join(errors))


def parquet_rows(path):
    import pyarrow.parquet as parquet

    rows = parquet.read_table(path).to_pylist()
    for i, row in enumerate(rows):
        row.update(index=i, video=str(row["videoID"]), candidates=row["options"])
    return rows


@contextmanager
def cache_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def open_archive(path, repo, filename):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    if not path.is_file():
        try:
            path = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=REVISION, local_files_only=True))
        except LocalEntryNotFoundError:
            print(f"Downloading Video-MME archive {filename}", flush=True)
            path = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=REVISION))
    with ZipFile(path) as archive:
        yield archive


def extract_video(archive, record, target):
    entry = archive.getinfo(record["member"])
    if (entry.file_size, entry.CRC) != (record["bytes"], record["crc32"]):
        raise ValueError(f"Video-MME archive entry has changed: {entry.filename}")
    with NamedTemporaryFile(prefix=f".{target.stem}-", suffix=".part", dir=target.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            with archive.open(entry) as raw:
                shutil.copyfileobj(raw, out, length=4 * 1024 * 1024)
            out.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def prepare(duration, limit, supplied=None):
    from huggingface_hub.constants import HF_HOME, HF_HUB_CACHE

    local = Path(supplied) if supplied else None
    if local is not None and not local.is_dir():
        raise FileNotFoundError(local)
    rows, snapshot, repo = metadata(local)
    records = [row for row in rows if row["duration"] == duration][:limit]
    expected = list(range(SPLITS[duration], SPLITS[duration] + limit))
    if [row["index"] for row in records] != expected:
        raise ValueError(f"Unexpected Video-MME {duration} record IDs")
    lookup = json.loads((ROOT / "cfg/video/archives.json").read_text())
    selected = {row["video"]: lookup[row["video"]] for row in records}
    cached_snapshots = [
        Path(HF_HUB_CACHE) / ("datasets--" + item.replace("/", "--")) / "snapshots" / REVISION
        for item in REPOS
    ]
    known = list(dict.fromkeys(d for d in (local, snapshot, *cached_snapshots) if d is not None))

    def present(directory, video):
        path = directory / "video" / f"{video}.mp4"
        return path.is_file() and path.stat().st_size == selected[video]["bytes"]

    for directory in known:
        if all(present(directory, video) for video in selected):
            print(f"Using Video-MME videos from {directory}", flush=True)
            return directory, records

    cache = Path(HF_HOME) / "silenus" / "video-mme" / REVISION
    with cache_lock(cache):
        (cache / "video").mkdir(exist_ok=True)
        downloads = defaultdict(list)
        for video, entry in selected.items():
            if present(cache, video):
                continue
            target = cache / "video" / f"{video}.mp4"
            existing = next((d for d in known if present(d, video)), None)
            if existing is not None:
                target.unlink(missing_ok=True)
                target.symlink_to((existing / "video" / f"{video}.mp4").resolve())
            else:
                downloads[entry["archive"]].append((entry, target))
        for filename, entries in downloads.items():
            archive = next((directory / filename for directory in known if (directory / filename).is_file()), snapshot / filename)
            with open_archive(archive, repo, filename) as file:
                for entry, target in entries:
                    extract_video(file, entry, target)
        assert all(present(cache, video) for video in selected)
    return cache, records

