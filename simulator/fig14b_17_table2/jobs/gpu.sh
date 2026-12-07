#!/bin/bash
set -euo pipefail
out="$1"; task="${2:-$SLURM_ARRAY_TASK_ID}"
case "$task" in
  0|1)
    if [[ "$task" == 0 ]]; then model=llama; else model=glm; fi
    config="$AE_VENDOR/cfg/$model.json"
    "$PYTHON_GPU" -u "$AE_PACKAGE/software/export_native.py" "$model" "$AE_PACKAGE/inputs/text/sample1.json" \
      131072 131072 "$config" "$out/${model}128"
    ;;
  2)
    "$PYTHON_GPU" -u "$AE_PACKAGE/software/collect_1m.py" --sample-id 2 --out-dir "$out/glm1m"
    ;;
  3|4)
    mode=sparse
    if [[ "$task" == 4 ]]; then mode=hybrid; fi
    "$PYTHON_QWEN35" -u "$AE_PACKAGE/software/qwen35/capture.py" "$mode" "$out/qwen35/$mode"
    ;;
  *) exit 2 ;;
esac

