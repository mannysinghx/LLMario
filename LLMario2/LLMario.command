#!/bin/sh
set -eu
if ! command -v python3 >/dev/null 2>&1; then
    echo "Install Python 3.11 or newer with Tk. See QUICKSTART.md." >&2
    exit 1
fi
exec python3 -B "$(dirname "$0")/launch.py" "$@"
