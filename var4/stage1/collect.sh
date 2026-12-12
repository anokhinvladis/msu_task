#!/bin/bash
# Собирает результаты из logs/ в один файл results_stage1.txt. Запуск: bash collect.sh
# Для каждой задачи: строка с результатом и узел Polus, на котором она считалась.
{
g++ --version | head -1
for f in logs/*.out; do
    echo "== $f"
    grep -h '^M=' "$f" || echo "(нет результата: задача не завершилась или упала, см. ${f%.out}.err)"
    grep -ho 'executed on host(s) <[^>]*>' "$f" | head -1
done
} | tee results_stage1.txt
