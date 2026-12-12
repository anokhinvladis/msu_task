#!/bin/bash
# Сборка на узле входа Polus после module load SpectrumMPI.
if ! command -v mpicxx > /dev/null; then
    echo "mpicxx не найден. Сначала выполните: module load SpectrumMPI"
    exit 1
fi
# Для сравнения последовательный и MPI-решатели собираются одним компилятором.
export OMPI_CXX=g++
if [ "$(mpicxx --showme:command)" != "g++" ]; then
    echo "mpicxx вызывает не g++, а: $(mpicxx --showme:command)"
    exit 1
fi
set -e                      # при ошибке компиляции остановиться
mkdir -p bin logs
rm -f bin/serial bin/mpi    # чтобы случайно не запустить старые программы
g++ -O2 -std=c++11 poisson.cpp -o bin/serial
mpicxx -O2 -std=c++11 poisson_mpi.cpp -o bin/mpi
g++ --version | head -1
echo "mpicxx вызывает:"
mpicxx --version | head -1
ls -l bin
