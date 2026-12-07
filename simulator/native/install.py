"""Install SILENUS index extensions into the current Python environment."""
import argparse
import importlib
from pathlib import Path
import platform
import shutil
import sys
import sysconfig

import torch

if (platform.system(), platform.machine(), sys.implementation.name, sys.version_info[:2]) != (
    "Linux", "x86_64", "cpython", (3, 10),
):
    sys.exit("The SILENUS index extensions require Linux x86-64 and CPython 3.10.")
if torch.__version__.split("+")[0] != "2.9.1" or torch.version.cuda != "12.8" or not torch.compiled_with_cxx11_abi():
    sys.exit("The SILENUS index extensions require PyTorch 2.9.1 with CUDA 12.8 and the C++11 ABI.")

native = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--index-dir", type=Path, default=native / "index")
args = parser.parse_args()

target = Path(sysconfig.get_path("platlib"))
suffix = sysconfig.get_config_var("EXT_SUFFIX")
modules = ("custom_index_compiler", "custom_index_compiler_qwen3vl")
files = {name: args.index_dir / (name + suffix) for name in modules}
for file in files.values():
    if not file.is_file():
        sys.exit(f"Missing compiled extension: {file}")
for file in files.values():
    destination = target / file.name
    if not destination.exists() or file.read_bytes() != destination.read_bytes():
        shutil.copy2(file, destination)
for name, file in files.items():
    module = importlib.import_module(name)
    if Path(module.__file__).resolve() != (target / file.name).resolve() or not callable(module.convert_indexes_forward):
        sys.exit(f"{name} did not load from the current Python environment.")
    print(f"Loaded {name} from {target / file.name}")


# Install the common MInference loader and bundled Ampere index converter.
for name, output in (("silenus_minf.py", "silenus_minf.py"), ("minf-cuda.so", "silenus_minf_cuda.so"), ("LICENSE.MInference", "silenus_minf.LICENSE")):
    file = native / name
    destination = target / output
    if not destination.exists() or file.read_bytes() != destination.read_bytes():
        shutil.copy2(file, destination)
importlib.import_module("silenus_minf")
