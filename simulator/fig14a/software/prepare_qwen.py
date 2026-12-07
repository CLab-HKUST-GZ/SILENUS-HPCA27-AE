"""Replay fixed-budget Qwen3-VL selectors on the pinned video inputs."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


def write(path, data):
    stage = path.with_suffix(f".{os.getpid()}.partial")
    stage.write_text(json.dumps(data, indent=2))
    stage.replace(path)


def relocate(value, vendor):
    if isinstance(value, dict):
        result = {}
        for k, v in value.items():
            nk = relocate(k, vendor)
            result[nk] = relocate(v, vendor)
        return result
    if isinstance(value, list):
        return [relocate(item, vendor) for item in value]
    if isinstance(value, str) and value.startswith("vendor:"):
        return str(vendor / value.removeprefix("vendor:"))
    return value


def prepare(work, duration):
    package, vendor = [Path(os.environ[k]) for k in ("AE_PACKAGE", "AE_VENDOR")]
    source = package / "inputs/video" / duration
    out = work / duration
    out.mkdir(parents=True, exist_ok=True)
    meta = relocate(json.loads((source / "input.json").read_text()), vendor)
    meta["model"] = os.environ["QWEN_VL_MODEL"]
    baselines = relocate(json.loads((source / "baseline_settings.json").read_text()), vendor)
    for setting in baselines.values():
        if "path" in setting and sha256(Path(setting["path"]).read_bytes()).hexdigest() != setting["sha256"]:
            raise ValueError(f"Configuration changed: {setting['path']}")
    write(out / "input.json", meta)
    write(out / "baseline_settings.json", baselines)
    try:
        (out / "inputs.pt").symlink_to(source / "inputs.pt")
    except FileExistsError:
        pass


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), sys.argv[2])

