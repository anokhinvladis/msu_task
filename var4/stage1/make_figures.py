# python make_figures.py results_stage1.txt solution_800x1200.txt report
import re
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

results_file, solution_file, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]

# ---------- рисунок решения ----------
data = np.loadtxt(solution_file)
xs = np.unique(data[:, 0])
ys = np.unique(data[:, 1])
w = data[:, 2].reshape(len(xs), len(ys)).T       # файл записан циклом по x, внутри по y

fig, ax = plt.subplots(figsize=(8, 4.2))
c = ax.contourf(xs, ys, w, levels=30, cmap='viridis')
ax.add_patch(Polygon([(-3, 0), (3, 0), (2, 3), (-2, 3)], closed=True, fill=False, ec='white', lw=1.5))
fig.colorbar(c, ax=ax)
ax.set_aspect('equal')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title(f'Приближённое решение, сетка {len(xs) - 1}×{len(ys) - 1}')
fig.tight_layout()
fig.savefig(f'{out_dir}/fig_solution.png', dpi=150)
plt.close(fig)

# ---------- график ускорения OpenMP ----------
times = {}      # (M, N, нити, последовательная?) -> время
name = ''
for line in open(results_file, encoding='utf-8'):
    if line.startswith('=='):
        name = line
        continue
    if 'solution' in name or 'test' in name or 'exact' in name:
        continue    # эти запуски не входят в таблицу 1
    m = re.match(r'M=(\d+) N=(\d+) procs=\d+ threads=(\d+) iters=\d+ time=([\d.]+)', line)
    if m:
        M, N, t, sec = int(m[1]), int(m[2]), int(m[3]), float(m[4])
        times[(M, N, t, 'serial' in name)] = sec

fig, ax = plt.subplots(figsize=(6, 4))
for grid, threads in (((400, 600), [2, 4, 8, 16]), ((800, 1200), [4, 8, 16, 32])):
    base = times.get((grid[0], grid[1], 1, True))
    if base is None:
        continue
    t_ok = [t for t in threads if (grid[0], grid[1], t, False) in times]
    ax.plot(t_ok, [base / times[(grid[0], grid[1], t, False)] for t in t_ok], 'o-', label=f'{grid[0]}×{grid[1]}')
ax.plot([1, 32], [1, 32], 'k--', lw=1, label='линейное ускорение')
ax.set_xscale('log', base=2)
ax.set_yscale('log', base=2)
ax.set_xticks([1, 2, 4, 8, 16, 32])
ax.set_xticklabels(['1', '2', '4', '8', '16', '32'])
ax.set_yticks([1, 2, 4, 8, 16, 32])
ax.set_yticklabels(['1', '2', '4', '8', '16', '32'])
ax.set_xlabel('число OpenMP-нитей')
ax.set_ylabel('ускорение')
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(f'{out_dir}/fig_speedup_omp.png', dpi=150)
plt.close(fig)
print('готово:', out_dir)
