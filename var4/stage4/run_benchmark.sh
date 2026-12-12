#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=threads

run() {
    local label=$1
    shift
    printf 'CASE mode=%s\n' "$label"
    local TIMEFORMAT='WALL seconds=%3R'
    { time "$@" 2>&3; } 3>&2 2>&1
}

mpi=(mpiexec --map-by core --bind-to core)
case ${1:-} in
test)
    dir=$2
    run serial ./bin/serial 80 80 1e-8 1 "$dir/serial.txt"
    run mpi "${mpi[@]}" -n 2 ./bin/mpi 80 80 1e-8 1
    run cuda "${mpi[@]}" -n 1 ./bin/cuda 80 80 1e-8 1 "$dir/gpu1.txt"
    run cuda "${mpi[@]}" -n 2 ./bin/cuda 80 80 1e-8 1 "$dir/gpu2.txt"
    for gpu in gpu1 gpu2; do
        paste "$dir/serial.txt" "$dir/$gpu.txt" | awk -v gpu="$gpu" '
            NF != 6 || $1 != $4 || $2 != $5 { exit 1 }
            { diff = $3 - $6; if (diff < 0) diff = -diff; if (diff > max) max = diff }
            END {
                printf "VERIFY device=%s points=%d max_abs_diff=%.3e\n", gpu, NR, max
                if (NR != 6561 || max > 1e-7) exit 1
            }'
    done ;;
all)
    m=$2 n=$3 limit=$4 d=1e-12
    run serial ./bin/serial "$m" "$n" "$d" 0 - "$limit"
    run omp mpiexec --map-by ppr:1:node:PE=20 --bind-to core -n 1 \
        env OMP_NUM_THREADS=20 OMP_PLACES=cores ./bin/omp "$m" "$n" "$d" 0 - "$limit"
    run mpi "${mpi[@]}" -n 20 ./bin/mpi "$m" "$n" "$d" 0 "$limit"
    run hybrid env OMP_NUM_THREADS=8 "${mpi[@]}" -n 20 ./bin/hybrid "$m" "$n" "$d" 0 "$limit"
    run cuda "${mpi[@]}" -n 1 ./bin/cuda "$m" "$n" "$d" 0 - "$limit"
    run cuda "${mpi[@]}" -n 2 ./bin/cuda "$m" "$n" "$d" 0 - "$limit" ;;
*) echo "usage: bash run_benchmark.sh test DIR | all M N MAX_ITERS" >&2; exit 1 ;;
esac
