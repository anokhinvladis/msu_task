#!/bin/bash
# test проверяет привязку нитей на сетке 400x600.
# all запускает контроль на 80x80 и три повтора замеров для таблиц OpenMP и MPI+OpenMP.
#
# Замеры идут последовательно на c3. Гибридный запуск на 32 ядрах занимает два узла.
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
# В режиме pe каждый процесс получает по ядру на нить OpenMP.
MAP=${MAP:-pe}
case "$MAP" in
    default|none|pe) ;;
    *) echo "MAP must be default, none or pe" >&2; exit 1 ;;
esac

if ! command -v mpiexec > /dev/null; then
    echo "mpiexec не найден. Сначала выполните: module load SpectrumMPI"
    exit 1
fi
mkdir -p logs
TIME=00:15
D80=1e-8
D=1e-6
HOSTS="polus-c3-ib"
PREV=""      # номер предыдущей задачи

# Ставит задачу в очередь: run <имя> <процессы> <ядер на процесс> <нитей> <команда>
run() {
    local name=$1 procs=$2 cores=$3 threads=$4; shift 4
    local hosts=$HOSTS place="span[hosts=1]"
    # больше 16 ядер - на двух узлах, по 16 ядер на узел (на узле 20 ядер)
    if [ $((procs * cores)) -gt 16 ] && [ "$procs" -gt 1 ]; then
        place="span[ptile=$((16 / cores))]"
        hosts="polus-c1-ib polus-c2-ib polus-c3-ib polus-c4-ib"
    fi
    local wait_line="#"
    if [ -n "$PREV" ]; then wait_line="#BSUB -w \"ended($PREV)\""; fi
    local answer
    local command
    printf -v command '%q ' "$@"
    answer=$(bsub <<EOF
#BSUB -J $name
#BSUB -n $procs
#BSUB -W $TIME
#BSUB -oo logs/$name.out
#BSUB -eo logs/$name.err
#BSUB -m "$hosts"
#BSUB -R "$place affinity[core($cores)]"
$wait_line
export OMP_NUM_THREADS=$threads
export OMP_PLACES=cores OMP_PROC_BIND=close
$command
EOF
)
    echo "$name: $answer"
    PREV=$(echo "$answer" | sed -n 's/^Job <\([0-9]*\)>.*/\1/p')
    if [ -z "$PREV" ]; then
        echo "Не удалось получить ID задания $name" >&2
        return 1
    fi
}

serial() {   # serial <имя> <аргументы>
    local name=$1; shift
    run $name 1 1 1 ./bin/serial "$@"
}
omp() {      # omp <нитей> <имя> <аргументы>; 32 нити - на 16 ядрах, как на этапе 1
    local t=$1 name=$2; shift 2
    local cores=$t
    if [ "$t" -gt 16 ]; then cores=16; fi
    run $name 1 $cores $t ./bin/omp "$@"
}
hybrid() {   # hybrid <процессы> <нитей> <способ запуска> <имя> <аргументы>
    local p=$1 t=$2 map=$3 name=$4; shift 4
    local opt=()
    if [ "$map" = none ]; then opt=(--bind-to none); fi
    if [ "$map" = pe ]; then opt=(--map-by "slot:PE=$t" --bind-to core); fi
    run "$name" "$p" "$t" "$t" mpiexec -n "$p" "${opt[@]}" \
        -x OMP_NUM_THREADS -x OMP_PLACES -x OMP_PROC_BIND ./bin/hybrid "$@"
}

case "$1" in
test)
    hybrid 2 1 default test_p2t1_default 400 600 $D
    for m in default none pe; do hybrid 2 4 $m test_p2t4_$m 400 600 $D; done
    omp 4 test_omp_t4 400 600 $D ;;
all)
    for r in r1 r2 r3; do
        serial serial_80x80_$r 80 80 $D80
        for p in 1 2; do hybrid $p 4 $MAP hybrid_80x80_p${p}t4_$r 80 80 $D80; done
        for t in 1 4 16; do omp $t omp_80x80_t${t}_$r 80 80 $D80; done
        serial serial_400x600_$r 400 600 $D
        for t in 1 2 4 8; do hybrid 2 $t $MAP hybrid_400x600_p2t${t}_$r 400 600 $D; done
        for t in 2 4 8 16; do omp $t omp_400x600_t${t}_$r 400 600 $D; done
        serial serial_800x1200_$r 800 1200 $D
        for t in 1 2 4; do hybrid 4 $t $MAP hybrid_800x1200_p4t${t}_$r 800 1200 $D; done
        for t in 4 8 16 32; do omp $t omp_800x1200_t${t}_$r 800 1200 $D; done
    done
    hybrid 2 4 $MAP exact_80x80_p2t4 80 80 $D80 1
    # 4 процесса по 8 нитей (32 ядра) - в конце: эти задачи дольше всего ждут двух узлов
    for r in r1 r2 r3; do hybrid 4 8 $MAP hybrid_800x1200_p4t8_$r 800 1200 $D; done ;;
*)
    echo "использование: bash submit.sh test|all" >&2
    exit 1 ;;
esac
