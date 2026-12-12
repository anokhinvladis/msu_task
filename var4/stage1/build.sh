#!/bin/bash
# Сборка последовательного и OpenMP-решателей на узле входа Polus.
set -e                      # при ошибке компиляции остановиться
mkdir -p bin logs
rm -f bin/serial bin/omp    # чтобы случайно не запустить старые программы
g++ -O2 -std=c++11 poisson.cpp -o bin/serial
g++ -O2 -std=c++11 -fopenmp poisson.cpp -o bin/omp
g++ --version | head -1
ls -l bin
