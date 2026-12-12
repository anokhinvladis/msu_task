#!/bin/bash
# Этап 2: постановка расчётов в очередь Polus по группам. Запуск: bash submit.sh <группа>
# Перед запуском: module load SpectrumMPI
#   test   - пробные задачи 80x80: последовательная и MPI на 2 процессах
#   nodes  - последовательная программа 400x600 на каждом из четырёх узлов (сравнить скорость узлов)
#   check  - п. 5 задания: последовательная программа и MPI на 80x80 (1, 2, 4 процесса),
#            тест с точным решением
#   table2 - п. 6 задания: таблица 2 и последовательная программа на 400x600, 800x1200
#   repeat - все замеры check и table2 по три раза (в отчёт идёт наименьшее время)
#
# Задачи одной группы выполняются строго по очереди (каждая ждёт окончания предыдущей),
# чтобы они не мешали друг другу. Группы ставить по одной: следующую - когда bjobs пуст.
# Все замеры идут на узле c3 (32 процесса - на любых двух узлах): узлы отличаются по скорости
# (c2 быстрее c3 и c4 примерно на 15%), поэтому T1 и Tp надо измерять на одном узле.

if ! command -v mpiexec > /dev/null; then
    echo "mpiexec не найден. Сначала выполните: module load SpectrumMPI"
    exit 1
fi
mkdir -p logs
TIME=00:15
D80=1e-8
D=1e-6
HOSTS="polus-c3-ib"
PREV=""      # номер предыдущей задачи группы

# Ставит задачу в очередь: run <имя> <число процессов> <команда>
run() {
    local name=$1 procs=$2; shift 2
    # до 16 процессов - все на одном узле; больше - по 16 процессов на узел (на узле 20 ядер)
    local place="span[hosts=1]"
    if [ "$procs" -gt 16 ]; then place="span[ptile=16]"; HOSTS="polus-c1-ib polus-c2-ib polus-c3-ib polus-c4-ib"; fi
    local wait_line="#"
    if [ -n "$PREV" ]; then wait_line="#BSUB -w \"ended($PREV)\""; fi
    local answer
    answer=$(bsub <<EOF
#BSUB -J $name
#BSUB -n $procs
#BSUB -W $TIME
#BSUB -oo logs/$name.out
#BSUB -eo logs/$name.err
#BSUB -m "$HOSTS"
#BSUB -R "$place affinity[core(1)]"
$wait_line
$@
EOF
)
    echo "$name: $answer"
    PREV=$(echo "$answer" | sed -n 's/^Job <\([0-9]*\)>.*/\1/p')
}

serial() {   # serial <имя> <аргументы>
    local name=$1; shift
    run $name 1 ./bin/serial "$@"
}
mpi() {      # mpi <процессы> <имя> <аргументы>
    local procs=$1 name=$2; shift 2
    run $name $procs mpiexec ./bin/mpi "$@"
}

case "$1" in
test)
    serial test_serial 80 80 $D80
    mpi 2  test_mpi_p2 80 80 $D80 ;;
nodes)
    for c in 1 2 3 4; do
        HOSTS="polus-c$c-ib"
        PREV=""
        serial nodes_c$c 400 600 $D
    done ;;
check)
    serial serial_80x80 80 80 $D80
    for p in 1 2 4; do mpi $p mpi_80x80_p$p 80 80 $D80; done
    mpi 4 exact_80x80_p4 80 80 $D80 1 ;;
table2)
    serial serial_400x600 400 600 $D
    for p in 2 4 8 16;  do mpi $p mpi_400x600_p$p  400 600 $D; done
    serial serial_800x1200 800 1200 $D
    for p in 4 8 16 32; do mpi $p mpi_800x1200_p$p 800 1200 $D; done ;;
repeat)
    for r in r1 r2 r3; do
        serial serial_80x80_$r 80 80 $D80
        for p in 1 2 4; do mpi $p mpi_80x80_p${p}_$r 80 80 $D80; done
        serial serial_400x600_$r 400 600 $D
        for p in 2 4 8 16; do mpi $p mpi_400x600_p${p}_$r 400 600 $D; done
        serial serial_800x1200_$r 800 1200 $D
        for p in 4 8 16; do mpi $p mpi_800x1200_p${p}_$r 800 1200 $D; done
    done
    # 32 процесса - в конце: эти задачи дольше всего ждут двух свободных узлов
    for r in r1 r2 r3; do mpi 32 mpi_800x1200_p32_$r 800 1200 $D; done ;;
*)
    echo "использование: bash submit.sh test|nodes|check|table2|repeat" ;;
esac
