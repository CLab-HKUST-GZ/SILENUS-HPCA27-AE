#!/bin/bash
set -euo pipefail
out="$1"; task="${2:-$SLURM_ARRAY_TASK_ID}"
if (( task < 2 )); then model=llama; size=16; else model=glm; size=20; fi
first=$((task % 2 * size))
last=$((first + size))
mkdir -p "$out/$model"
"$PYTHON_CPU" - "$out/$model" "$model" "$AE_PACKAGE" "$AE_VENDOR" <<'PY'
import json
import os
from pathlib import Path
import sys
out, model, package, vendor = sys.argv[1:]
out, package, vendor = map(Path, (out, package, vendor))
source = package / "inputs" / model
meta = json.loads((source / "input.json").read_text())
if (meta["sample_id"], meta["seq_len"]) != (1, 131072):
    raise ValueError("Wrong packaged token prefix")
meta["model_path"] = os.environ[model.upper() + "_MODEL"]
meta["config_path"] = str(vendor / "cfg" / Path(meta["config_path"]).name)
stage = out / f"input.{os.getpid()}.partial"
stage.write_text(json.dumps(meta, indent=2))
stage.replace(out / "input.json")
try:
    (out / "tokens.i64").symlink_to(source / "tokens.i64")
except FileExistsError:
    pass
PY
exec "$PYTHON_GPU" -u "$AE_PACKAGE/software/capture.py" "$out/$model" "$first" "$last"

