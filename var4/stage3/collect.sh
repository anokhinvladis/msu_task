#!/bin/bash
# Сводка по отдельным прогонам с указанием узлов Polus.
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
shopt -s nullglob
logs=(logs/*.out)
if ((${#logs[@]} == 0)); then
    echo "В logs/ пока нет файлов .out" >&2
    exit 1
fi
{
g++ --version | head -1
for f in "${logs[@]}"; do
    echo "== $f"
    grep -h '^M=' "$f" || echo "(нет результата: задача не завершилась или упала, см. ${f%.out}.err)"
    grep -h '^PROFILE ' "$f" || true
    grep -ho '<[0-9*]*polus-c[0-9]-ib[^>]*>' "$f" | sort -u    # узлов может быть несколько
done
} | tee results_stage3.txt
