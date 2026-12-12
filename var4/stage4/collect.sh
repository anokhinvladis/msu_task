#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
dir=${1:?usage: bash collect.sh logs/RUN_DIRECTORY}
shopt -s nullglob
logs=("$dir"/*.out)
if ((${#logs[@]} == 0)); then
    echo "No LSF logs in $dir" >&2
    exit 1
fi
for file in "${logs[@]}"; do
    printf '== %s\n' "$file"
    awk '/^(CASE |M=|PROFILE |WALL |VERIFY )/' "$file"
done | tee "$dir/results_stage4.txt"
