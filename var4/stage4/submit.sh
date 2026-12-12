#!/bin/bash
# На узле входа Polus: test проверяет обе конфигурации GPU, all запускает замеры.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

mode=${1:-}
case "$mode" in test|all) ;; *) echo "usage: bash submit.sh test|all" >&2; exit 1 ;; esac
for solver in serial omp mpi hybrid cuda; do
    if [[ ! -x bin/$solver ]]; then
        echo "Build bin/$solver first (bash build.sh)" >&2
        exit 1
    fi
done
command -v bsub >/dev/null

hosts=${HOSTS:-polus-c3-ib}
wall=${WALL_LIMIT:-00:30}
repeats=${REPEATS:-3}
max_iters=${MAX_ITERS:-20}
read -r -a grids <<< "${BENCH_GRIDS:-12000 18000}"
if [[ ! $repeats =~ ^[1-9][0-9]*$ || ! $max_iters =~ ^[1-9][0-9]*$ ]]; then
    echo "REPEATS and MAX_ITERS must be positive integers" >&2
    exit 1
fi
output="logs/$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$output"
printf 'Logs: %s\n' "$output"
previous=""

submit() {
    local name=$1 slots=$2 wall_limit=$3
    shift 3
    local resources="span[hosts=1] affinity[core(1)]" gpu_line="#" dependency="#" command answer
    case "${GPU_STYLE:-modern}" in
        modern) gpu_line='#BSUB -gpu "num=2:mode=exclusive_process"' ;;
        legacy) resources+=" rusage[ngpus_excl_p=2]" ;;
        *) echo "GPU_STYLE must be modern or legacy" >&2; return 1 ;;
    esac
    if [[ -n $previous ]]; then dependency="#BSUB -w \"ended($previous)\""; fi
    printf -v command '%q ' bash ./run_benchmark.sh "$@"
    answer=$(bsub <<EOF
#!/bin/bash
#BSUB -J $name
#BSUB -n $slots
#BSUB -W $wall_limit
#BSUB -oo $output/$name.out
#BSUB -eo $output/$name.err
#BSUB -m "$hosts"
#BSUB -R "$resources"
$gpu_line
$dependency
cd $(printf '%q' "$PWD")
$command
EOF
)
    printf '%s\n' "$answer"
    if [[ $answer =~ Job\ \<([0-9]+)\> ]]; then
        previous=${BASH_REMATCH[1]}
    else
        echo "Could not read the LSF job ID for $name" >&2
        return 1
    fi
}

if [[ $mode == test ]]; then
    submit verify 2 00:10 test "$output"
else
    for m in "${grids[@]}"; do
        for ((r=1; r<=repeats; r++)); do
            submit "bench_${m}x${m}_r$r" 20 "$wall" all "$m" "$m" "$max_iters"
        done
    done
fi
