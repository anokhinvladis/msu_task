# python make_figures.py results_stage2.txt report
import re
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

results_file, out_dir = sys.argv[1], sys.argv[2]

times = {}      # (M, N, процессы, последовательная?) -> время
name = ''
for line in open(results_file, encoding='utf-8'):
    if line.startswith('=='):
        name = line
        continue
    if 'test' in name or 'exact' in name or 'nodes' in name:
        continue    # эти запуски не входят в таблицу 2
    m = re.match(r'M=(\d+) N=(\d+) procs=(\d+) threads=\d+ iters=\d+ time=([\d.]+)', line)
    if m:
        key = (int(m[1]), int(m[2]), int(m[3]), 'serial' in name)
        times[key] = min(float(m[4]), times.get(key, 1e30))    # из повторов берём наименьшее

fig, ax = plt.subplots(figsize=(6, 4))
for grid, procs in (((400, 600), [2, 4, 8, 16]), ((800, 1200), [4, 8, 16, 32])):
    base = times.get((grid[0], grid[1], 1, True))
    if base is None:
        continue
    ok = [p for p in procs if (grid[0], grid[1], p, False) in times]
    ax.plot(ok, [base / times[(grid[0], grid[1], p, False)] for p in ok], 'o-', label=f'{grid[0]}×{grid[1]}')
ax.plot([1, 32], [1, 32], 'k--', lw=1, label='линейное ускорение')
ax.set_xscale('log', base=2)
ax.set_yscale('log', base=2)
ticks = [1, 2, 4, 8, 16, 32]
ax.set_xticks(ticks, [str(t) for t in ticks])
ax.set_yticks(ticks, [str(t) for t in ticks])
ax.set_xlabel('число MPI-процессов')
ax.set_ylabel('ускорение')
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(f'{out_dir}/fig_speedup_mpi.png', dpi=150)
