#!/usr/bin/env bash
set -euo pipefail

if (( $# != 0 )); then
    echo "Usage: $0 (no arguments)" >&2
    exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ORIGINAL="$ROOT/original"
EXPECTED_COMMIT="e8775f0242cc955e990da33d4e6824dfb0b0546d"

if [[ ! -e "$ORIGINAL/.git" ]]; then
    git -C "$ROOT" submodule update --init original
fi

ACTUAL_COMMIT="$(git -C "$ORIGINAL" rev-parse HEAD)"
if [[ "$ACTUAL_COMMIT" != "$EXPECTED_COMMIT" ]]; then
    echo "Unexpected original commit: $ACTUAL_COMMIT" >&2
    exit 1
fi

CHANGED_FILES="$(git -C "$ORIGINAL" diff --name-only)"
if [[ -n "$CHANGED_FILES" ]]; then
    echo "Unexpected tracked changes in original:" >&2
    git -C "$ORIGINAL" status --short >&2
    exit 1
fi

echo "Original is pinned at $ACTUAL_COMMIT and uses ../data without patches."
