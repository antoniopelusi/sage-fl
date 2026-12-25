#!/usr/bin/env bash
# TEMPORARY: same as sage.sh <CONFIG_FILE>, but generation uses fixedgoals_run.py
set -eu

PYTHON=".venv/bin/python"
USAGE="Usage: $0 <CONFIG_FILE>"

if [ $# -ne 1 ]; then
    echo "$USAGE"
    exit 1
fi
CONFIG_FILE="$1"

if [ ! -x "$PYTHON" ]; then
    echo "Virtual environment not found: run 'make setup' first." >&2
    exit 1
fi

"$PYTHON" fixedgoals_run.py "$CONFIG_FILE"
"$PYTHON" validation.py "$CONFIG_FILE"
