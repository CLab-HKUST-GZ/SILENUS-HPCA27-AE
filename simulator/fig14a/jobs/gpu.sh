#!/bin/bash
set -euo pipefail
out="$1"; task="${2:-$SLURM_ARRAY_TASK_ID}"
bundle="$AE_PACKAGE/inputs"
case "$task" in
    0|1|2|3)
        gc="$AE_VENDOR/cfg/glm.json"
        if (( task % 2 )); then bucket=131072; len=130560; else
            bucket=4096; len=3840; fi
        if (( task < 2 )); then model=llama; conf="$AE_VENDOR/cfg/llama.json"; else model=glm; conf="$gc"; fi
        "$PYTHON_GPU" -u "$AE_PACKAGE/software/export_native.py" "$model" "$bundle/text/$bucket.json" \
            "$len" "$bucket" "$conf" "$out/$model/$bucket"
        ;;
    4|5)
        if [[ "$task" == 4 ]]; then bucket=4096; else bucket=131072; fi
        mkdir -p "$out/llama/$bucket"
        "$PYTHON_GPU" -u - "$bundle/text/$bucket.json" "$bucket" "$out/llama/$bucket/baselines.json" <<'PY'
import sys
import ruler_llama as m
source, bucket, output = sys.argv[1:]
m.RULER_BUCKETS[int(bucket)]["jsonl"] = m.Path(source)
sys.argv = [sys.argv[0], "--buckets", bucket, "--out-json", output]
m.main()
PY
        ;;
    6|7)
        if [[ "$task" == 6 ]]; then bucket=4096; len=3840; else bucket=131072; len=130560; fi
        base="$out/glm/$bucket"
        mkdir -p "$base"
        "$PYTHON_CPU" - "$bundle" "$base" <<'PY'
import json
from pathlib import Path
import sys
inputs, output = map(Path, sys.argv[1:])
data = {}
for path in (inputs / "text/glm").glob("*.json"):
    row = json.loads(path.read_text())
    data[path.stem] = {**row, "path": str(inputs / "text" / path.name)}
(output / "sample.json").write_text(json.dumps(data))
PY
        "$PYTHON_GPU" -u "$AE_SIM/scripts/ruler_glm_base.py" --manifest "$base/sample.json" \
            --bucket "$bucket" --out "$base/accuracy_baselines.json"
        ;;
    8|9|10|11|12|13|14|15)
        n=$((task-8))
        if (( n < 4 )); then mode=short; else mode=long; fi
        slot=$((n%4))
        methods=(software silenus silenus silenus)
        first=(0 0 12 24)
        last=(36 12 24 36)
        export AE_QWEN_RUN="$out/qwen"
        "$PYTHON_GPU" "$AE_PACKAGE/software/prepare_qwen.py" "$AE_QWEN_RUN" "$mode"
        cd "$AE_SIM"
        "$PYTHON_GPU" -u scripts/fig14a_qwen3vl/measure.py "$mode" "${methods[slot]}" \
            "${first[slot]}" "${last[slot]}"
        ;;
    *) exit 2 ;;
esac

