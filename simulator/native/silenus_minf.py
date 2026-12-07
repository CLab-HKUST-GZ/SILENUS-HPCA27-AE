"""Load the MInference index converter for the vendored Python implementations."""
import importlib.util
import sysconfig
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import torch  # Load the matching libtorch libraries before importing the extension.

bundled = Path(sysconfig.get_path("platlib")) / "silenus_minf_cuda.so"
try:
    installed = Path(distribution("minference").locate_file("minference"))
except PackageNotFoundError:
    installed = None
library = next(installed.glob("cuda*.so"), bundled) if installed else bundled
spec = importlib.util.spec_from_file_location("_silenus_minf.cuda", library)
if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load MInference CUDA extension at {library}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
convert_vertical_slash_indexes = module.convert_vertical_slash_indexes

