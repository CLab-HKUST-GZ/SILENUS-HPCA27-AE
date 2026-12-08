"""Read bundled prompts, load exporters and verify protected sources."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(os.environ["AE_VENDOR"])
PROTECTED = {'sparse_llama.py': '2fdcfda725bd0619f9e28db06f367f00e305cd154b96e2a52865bccf04fbd0ac', 'sparse_glm.py': '0dfd33a50d43f7b9c5b3ec75ec3d9b0b682edd2e36eaa4c0e0be12d83e3b7d6d', 'cfg/glm.json': '4ef103b13cd2361cf32b07122881ef658073ca659bdb8b725bbd8992df51d8e3'}


def read_ruler_rows(path: Path):
    """Read a bundled JSON prompt or iterate over an existing JSONL input."""
    with path.open(encoding="utf-8") as stream:
        if path.suffix == ".json":
            yield json.load(stream)
        else:
            for line in stream:
                yield json.loads(line)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod



def verify_protected_files():
    verified = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in PROTECTED}
    if verified != PROTECTED:
        raise ValueError("A packaged algorithm source or the GLM configuration changed")
    return verified
