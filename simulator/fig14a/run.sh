#!/usr/bin/env bash
set -euo pipefail
bundle="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode=replay
if (( $# )) && [[ "$1" != --* ]]; then
    mode="$1"
    shift
fi
exec bash "$bundle/../run.sh" "$mode" --only "${bundle##*/}" "$@"
