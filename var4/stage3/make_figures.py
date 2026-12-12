# python make_figures.py results_stage3.txt report
# Для каждой конфигурации используется минимальное время из повторных прогонов.
import re
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

results_file, out_dir = sys.argv[1], sys.argv[2]
Path(out_dir).mkdir(parents=True, exist_ok=True)

times = {}      # (программа, M, N, процессы, нити) -> наименьшее время
iters = {}
name = ''
for line in open(results_file, encoding='utf-8'):
    if line.startswith('=='):
        name = line.split('/')[-1]
        continue
    prog = name.split('_')[0]
    if prog not in ('serial', 'omp', 'hybrid'):
        continue    # пробные запуски и тест с точным решением в таблицы не входят
    m = re.match(r'M=(\d+) N=(\d+) procs=(\d+) threads=(\d+) iters=(\d+) time=([\d.]+)', line)
    if m:
        key = (prog, int(m[1]), int(m[2]), int(m[3]), int(m[4]))
        elapsed = float(m[6])
        if 0 < elapsed < times.get(key, float('inf')):
            times[key] = elapsed
            iters[key] = int(m[5])


def show(title, rows):
    print(title)
    for prog, M, N, p, t in rows:
        key = (prog, M, N, p, t)
        if key not in times:
            print(f'  {prog} {M}x{N} {p}x{t}: нет результата')
            continue
        T1 = times.get(('serial', M, N, 1, 1))
        s = f'{T1 / times[key]:.2f}' if T1 else '?'
        print(f'  {prog:7s} {M}x{N} процессов {p} нитей {t:2d}: итераций {iters[key]}, время {times[key]:.6f}, ускорение {s}')


show('Сетка 80x80 (п. 2 и п. 7)', [('serial', 80, 80, 1, 1)] + [('omp', 80, 80, 1, t) for t in (1, 4, 16)]
     + [('hybrid', 80, 80, p, 4) for p in (1, 2)])
show('Таблица 1 (OpenMP)', [('serial', 400, 600, 1, 1)] + [('omp', 400, 600, 1, t) for t in (2, 4, 8, 16)]
     + [('serial', 800, 1200, 1, 1)] + [('omp', 800, 1200, 1, t) for t in (4, 8, 16, 32)])
hybrid_rows = [('hybrid', 400, 600, 2, t) for t in (1, 2, 4, 8)]
hybrid_rows += [('hybrid', 800, 1200, 4, t) for t in (1, 2, 4, 8)]
show('Таблица 3 (MPI+OpenMP)', hybrid_rows)

if any(key in times for key in hybrid_rows):
    rows = [
        r'\begin{center}\begin{tabular}{rrrrrr}',
        r'\toprule',
        r'$M\times N$ & MPI & OpenMP & Итерации & Время, с & Ускорение \\',
        r'\midrule',
    ]
    for key in hybrid_rows:
        _, M, N, p, t = key
        if key in times:
            baseline = times.get(('serial', M, N, 1, 1))
            speedup = f'{baseline / times[key]:.2f}' if baseline else '--'
            rows.append(f'${M} \\times {N}$ & {p} & {t} & {iters[key]} & {times[key]:.6f} & {speedup}' + r' \\')
    rows += [r'\bottomrule', r'\end{tabular}\end{center}']
    (Path(out_dir) / 'stage3_results.tex').write_text('\n'.join(rows) + '\n', encoding='utf-8')


def plot(file, xlabel, lines):
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, points in lines:
        x, y = [], []
        for cores, key in points:
            T1 = times.get(('serial', key[1], key[2], 1, 1))
            if key in times and T1:
                x.append(cores)
                y.append(T1 / times[key])
        ax.plot(x, y, 'o-', label=label)
    ax.plot([1, 32], [1, 32], 'k--', lw=1, label='линейное ускорение')
    ax.set_xscale('log', base=2)
    ax.set_yscale('log', base=2)
    ticks = [1, 2, 4, 8, 16, 32]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.set_xlabel(xlabel)
    ax.set_ylabel('ускорение')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{out_dir}/{file}', dpi=150)


plot('fig_speedup_omp.png', 'число OpenMP-нитей', [
    ('400×600', [(t, ('omp', 400, 600, 1, t)) for t in (2, 4, 8, 16)]),
    ('800×1200', [(t, ('omp', 800, 1200, 1, t)) for t in (4, 8, 16, 32)])])
plot('fig_speedup_hybrid.png', 'число процессов × число нитей', [
    ('400×600, 2 процесса', [(2 * t, ('hybrid', 400, 600, 2, t)) for t in (1, 2, 4, 8)]),
    ('800×1200, 4 процесса', [(4 * t, ('hybrid', 800, 1200, 4, t)) for t in (1, 2, 4, 8)])])
