#!/usr/bin/env bash
# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0
set -eu

PYTHON=".venv/bin/python"
USAGE="Usage: $0 <CONFIG_FILE> | --results | --gui | --demo | --gui --demo"

DEMO=0
GUI=0
RESULTS=0
CONFIG_FILE=""

for arg in "$@"; do
    case "$arg" in
        --demo) DEMO=1 ;;
        --gui) GUI=1 ;;
        --results) RESULTS=1 ;;
        -*)
            echo "$USAGE"
            exit 1
            ;;
        *)
            if [ -n "$CONFIG_FILE" ]; then
                echo "$USAGE"
                exit 1
            fi
            CONFIG_FILE="$arg"
            ;;
    esac
done

if [ "$RESULTS" -eq 1 ] && [ $# -ne 1 ]; then
    echo "$USAGE"
    exit 1
fi
if [ -n "$CONFIG_FILE" ] && [ $# -ne 1 ]; then
    echo "$USAGE"
    exit 1
fi

if [ ! -x "$PYTHON" ]; then
    echo "Virtual environment not found: run 'make setup' first." >&2
    exit 1
fi

if [ "$RESULTS" -eq 1 ]; then
    "$PYTHON" results.py
elif [ "$GUI" -eq 1 ]; then
    if [ "$DEMO" -eq 1 ]; then
        "$PYTHON" gui.py --demo
    else
        "$PYTHON" gui.py
    fi
elif [ "$DEMO" -eq 1 ]; then
    "$PYTHON" -m demo
elif [ -n "$CONFIG_FILE" ]; then
    "$PYTHON" generation.py "$CONFIG_FILE"
    "$PYTHON" validation.py "$CONFIG_FILE"
else
    echo "$USAGE"
    exit 1
fi
