#!/bin/bash
# Собирает результаты из logs/ в один файл results_stage2.txt. Запуск: bash collect.sh
# Для каждой задачи: строка с результатом и узлы Polus, на которых она считалась.
{
g++ --version | head -1
for f in logs/*.out; do
    echo "== $f"
    grep -h '^M=' "$f" || echo "(нет результата: задача не завершилась или упала, см. ${f%.out}.err)"
    grep -ho '<[0-9*]*polus-c[0-9]-ib[^>]*>' "$f" | sort -u    # узлов может быть несколько
done
} | tee results_stage2.txt
