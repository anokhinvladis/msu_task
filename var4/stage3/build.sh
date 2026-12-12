#!/bin/bash
# Сборка на узле входа Polus после module load SpectrumMPI.
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if ! command -v mpicxx > /dev/null; then
    echo "mpicxx не найден. Сначала выполните: module load SpectrumMPI"
    exit 1
fi
# Все варианты для сравнения собираются одним компилятором.
export OMPI_CXX=g++
mpi_cxx=$(mpicxx --showme:command 2>/dev/null || mpicxx -show)
if [ "${mpi_cxx%% *}" != "g++" ]; then
    echo "mpicxx вызывает не g++, а: $mpi_cxx" >&2
    exit 1
fi
mkdir -p bin logs
rm -f bin/serial bin/omp bin/hybrid    # чтобы случайно не запустить старые программы
g++ -O2 -std=c++11 poisson.cpp -o bin/serial
g++ -O2 -std=c++11 -fopenmp poisson.cpp -o bin/omp
mpicxx -O2 -std=c++11 -fopenmp poisson_hybrid.cpp -o bin/hybrid
g++ --version | head -1
echo "mpicxx вызывает:"
mpicxx --version | head -1
ls -l bin
