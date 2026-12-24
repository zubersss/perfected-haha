#!/bin/bash
# Fetch only the motion clips named in mocap.json from the public GitHub copy of the CMU library.
# usage: tools/fetch_mocap.sh <empty or existing clone dir>
set -e; here=$(cd "$(dirname "$0")" && pwd); [ -d "$1/.git" ] || git clone -q --depth 1 --filter=blob:none --no-checkout https://github.com/una-dinosauria/cmu-mocap "$1"
python3 -I - "$here/mocap.json" <<'P' | (cd "$1" && xargs git checkout -q HEAD -- READMEFIRST.txt)
import json, sys
for c in sorted({c for v in json.load(open(sys.argv[1]))['clips'].values() for c in v}): print(f"data/{int(c.split('_')[0]):03d}/{c}.bvh")
P
