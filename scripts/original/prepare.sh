#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT/original"
python - <<'PY'
import config
from prepare_data.urbansound8k import UrbanSound8K

dataset = UrbanSound8K(config.path_to_UrbanSound8K, fold=1, download=True)
dataset.compute_melspec()
PY
