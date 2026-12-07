"""Restore large simulator inputs from the versioned GitHub release."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent
BUNDLES = ("fig14a", "fig18ab", "fig14b_17_table2")
MANIFEST = ROOT / "release_inputs.json"
BUFFER = 1024 * 1024


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(BUFFER), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid_part(path, spec):
    return (path.is_file() and path.stat().st_size == spec["size"]
            and checksum(path) == spec["sha256"])


def download(url, cache, spec):
    path = cache / spec["name"]
    if valid_part(path, spec):
        return path
    cache.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        temp = None
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "SILENUS-artifact"})
            with urllib.request.urlopen(request, timeout=120) as source:
                with tempfile.NamedTemporaryFile(dir=cache, delete=False) as target:
                    temp = Path(target.name)
                    shutil.copyfileobj(source, target, BUFFER)
            if not valid_part(temp, spec):
                raise ValueError(f"Download checksum mismatch for {spec['name']}")
            temp.replace(path)
            return path
        except (OSError, ValueError, urllib.error.URLError) as exc:
            if attempt == 3:
                raise RuntimeError(f"Could not download {url}: {exc}") from exc
            time.sleep(2 ** attempt)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


def restore(entry, url, cache, source_dir):
    relative = Path(entry["path"])
    target = ROOT / relative
    if target.is_file() and target.stat().st_size == entry["size"]:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Restoring {relative} ({entry['size'] / 1024**2:.0f} MiB)", flush=True)
    digest = hashlib.sha256()
    size = 0
    session_parts = []
    pending = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as draft:
            pending = Path(draft.name)
            for part in entry["parts"]:
                if source_dir is None:
                    asset = download(url + "/" + urllib.parse.quote(part["name"]), cache, part)
                    session_parts.append(asset)
                else:
                    asset = source_dir / part["name"]
                    if not valid_part(asset, part):
                        raise ValueError(f"Missing or mismatched release asset {asset}")
                with gzip.open(asset, "rb") as payload:
                    for data in iter(lambda: payload.read(BUFFER), b""):
                        digest.update(data)
                        size += len(data)
                        draft.write(data)
            if size != entry["size"] or digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"Restored file checksum mismatch for {relative}")
        pending.chmod(0o644)
        pending.replace(target)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
    for part in session_parts:
        part.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=BUNDLES)
    parser.add_argument("--mode", choices=("replay", "full"), default="replay")
    parser.add_argument("--asset-dir", type=Path, help="Use a local copy of the release assets.")
    args = parser.parse_args()
    # The HPC tree already contains the original inputs and can run without
    # the GitHub distribution manifest.
    if not MANIFEST.is_file():
        return
    manifest = json.loads(MANIFEST.read_text())
    cache = ROOT / ".cache" / "release-inputs" / manifest["tag"]
    for entry in manifest["files"]:
        bundle = Path(entry["path"]).parts[0]
        if args.only and bundle != args.only:
            continue
        if args.mode == "full" and not entry["software_input"]:
            continue
        restore(entry, manifest["url"], cache, args.asset_dir)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
