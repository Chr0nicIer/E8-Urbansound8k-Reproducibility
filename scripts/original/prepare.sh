#!/usr/bin/env bash
set -euo pipefail

if (( $# != 0 )); then
    echo "Usage: $0 (no arguments)" >&2
    exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT/original"
"${PYTHON:-python}" - <<'PY'
import config
from prepare_data.urbansound8k import UrbanSound8K

dataset = UrbanSound8K(config.path_to_UrbanSound8K, fold=1, download=True)
dataset.compute_melspec()
PY
