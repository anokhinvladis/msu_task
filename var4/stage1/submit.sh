#!/bin/bash
# Этап 1: постановка расчётов в очередь Polus по группам. Запуск: bash submit.sh <группа>
#   test     - одна короткая последовательная задача 80x80 (проверить, что всё работает)
#   check    - п. 1 и 2 задания: последовательная программа на сетках 20, 40, 80,
#              тест с точным решением на тех же сетках, OpenMP на 80x80 с 1, 4, 16 нитями
#   table1   - п. 3 задания: таблица 1 и последовательная программа на 400x600, 800x1200
#   solution - решение на наибольшей сетке 800x1200, записывается в solution_800x1200.txt
#
# Ограничения Polus: одновременно выполняется не больше 4 задач пользователя (остальные ждут
# в состоянии PEND), все поставленные задачи вместе не могут требовать больше 200 ядер.
# Поэтому группы ставятся по одной: следующую - когда bjobs покажет, что предыдущая закончилась.
# Результаты: logs/<имя>.out, собрать все: bash collect.sh

mkdir -p logs
TIME=00:15
D80=1e-8
D=1e-6

# последовательная программа: обычный bsub на 1 ядро
serial() {   # serial имя аргументы...
    local name=$1; shift
    bsub -n 1 -W $TIME -oo logs/$name.out -eo logs/$name.err ./bin/serial "$@"
}

# OpenMP: командный файл LSF, одна нить на ядро, все ядра на одном узле.
# На узле 20 ядер, поэтому 32 нити запускаются на 16 ядрах (по 2 нити на ядро).
omp() {      # omp нити имя аргументы...
    local threads=$1 name=$2; shift 2
    local cores=$threads
    if [ $cores -gt 16 ]; then cores=16; fi
    bsub <<EOF
#BSUB -J $name
#BSUB -W $TIME
#BSUB -oo logs/$name.out
#BSUB -eo logs/$name.err
#BSUB -R "affinity[core($cores)]"
export OMP_NUM_THREADS=$threads
./bin/omp $@
EOF
}

case "$1" in
test)
    serial test_serial_80 80 80 $D80 ;;
check)
    for m in 20 40 80; do
        serial serial_${m}x$m $m $m $D80
        serial exact_${m}x$m  $m $m $D80 1
    done
    for t in 1 4 16; do omp $t omp_80x80_t$t 80 80 $D80; done ;;
table1)
    serial serial_400x600  400 600 $D
    serial serial_800x1200 800 1200 $D
    for t in 2 4 8 16;  do omp $t omp_400x600_t$t  400 600 $D; done
    for t in 4 8 16 32; do omp $t omp_800x1200_t$t 800 1200 $D; done ;;
solution)
    omp 16 solution_800x1200 800 1200 $D 0 solution_800x1200.txt ;;
*)
    echo "использование: bash submit.sh test|check|table1|solution" ;;
esac
