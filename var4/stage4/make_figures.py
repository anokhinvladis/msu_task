"""Таблицы замеров и графики по результатам collect.sh."""

import argparse
import csv
import re
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODES = [
    ("serial", 1, 1),
    ("omp", 1, 20),
    ("mpi", 20, 1),
    ("hybrid", 20, 8),
    ("cuda", 1, 1),
    ("cuda", 2, 1),
]
LABELS = ["Serial", "OpenMP 20", "MPI 20", "MPI 20 × 8", "CUDA 1 GPU", "CUDA 2 GPU"]
METRICS = re.compile(r'(\S+)=("[^"]*"|\S+)')


def metrics(line):
    return {key: value.strip('"') for key, value in METRICS.findall(line)}


def read_runs(source):
    log, run = "", None
    with source.open(encoding="utf-8-sig") as file:
        for line in file:
            if line.startswith("== "):
                log = Path(line[3:].strip()).name
                run = None
            elif line.startswith("CASE "):
                run = {"log": log, **metrics(line)}
            elif run is not None and line.startswith(("M=", "PROFILE ")):
                run.update(metrics(line))
            elif run is not None and line.startswith("WALL "):
                run["wall"] = metrics(line)["seconds"]
                if "M" in run and "solve" in run:
                    yield run
                run = None


def configure(run):
    return run["mode"], int(run["procs"]), int(run["threads"])


def summarize(runs):
    groups = {}
    for run in runs:
        if not run["log"].startswith("bench_"):
            continue
        # Match the workload by grid and actual iteration count.
        key = (int(run["M"]), int(run["N"]), int(run["iters"]))
        groups.setdefault(key, {}).setdefault(configure(run), []).append(run)

    for workload, modes in sorted(groups.items()):
        if MODES[0] not in modes:
            continue
        for mode, label in zip(MODES, LABELS):
            if mode not in modes:
                print(f"{workload}: missing {label}")
                continue
            samples = modes[mode]
            solve = median(float(run["solve"]) for run in samples)
            wall = median(float(run["wall"]) for run in samples)
            serial = modes[MODES[0]]
            speedup = median(float(run["solve"]) for run in serial) / solve
            yield {
                "M": workload[0], "N": workload[1], "iters": workload[2],
                "label": label, "repeats": len(samples), "solve": solve, "wall": wall,
                "speedup": speedup, "efficiency": speedup / (mode[1] * mode[2]),
            }


def save_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, metric, ylabel, out):
    fig, ax = plt.subplots(figsize=(8, 4))
    workloads = sorted({(row["M"], row["N"], row["iters"]) for row in rows})
    for m, n, iters in workloads:
        points = [row for row in rows if (row["M"], row["N"], row["iters"]) == (m, n, iters)]
        factor = 100 if metric == "efficiency" else 1
        ax.plot([LABELS.index(row["label"]) for row in points],
                [row[metric] * factor for row in points], "o-", label=f"{m}×{n}, {iters} iters")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=15)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def write_tex(out, rows, runs):
    lines = [
        r"\begin{center}", r"\small",
        r"\begin{tabular}{lrrrrrrr}", r"\toprule",
        r"Режим & $M$ & $N$ & Ит. & Повторы & $T$, с & $S$ & $E$, \% \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            "{label} & {M} & {N} & {iters} & {repeats} & {solve:.3f} & "
            "{speedup:.2f} & {efficiency:.1f}".format(
                **{**row, "label": row["label"].replace("×", r"$\times$"),
                   "efficiency": row["efficiency"] * 100}
            ) + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{center}"])
    timing_tables = [
        ("Основные фазы", [("init", "Иниц."), ("coeff", "Коэфф."), ("solve", "Решение"),
                          ("result", "Нормы"), ("cleanup", "Освоб."), ("wall", "Полное")]),
        ("Операции и редукции", [("workspace", "Раб. массивы"),
                                 ("residual_dot", "$z,r$"), ("precond", "$z$"),
                                 ("direction", "$p$"), ("operator", "$Ap$"), ("update", "$w,r$")]),
        ("Редукции и обмены", [("dot_z", "$(z,r)$"), ("dot_ap", "$(Ap,p)$"),
                               ("dot_p", "$(p,p)$"), ("sum_z", "GPU $z,r$"),
                               ("sum_ap", "GPU $Ap,p$"), ("reduce_mpi", "MPI")]),
        ("Граничные слои и копирование", [("pack", "Упак."),
                                          ("unpack", "Распак."), ("halo_mpi", "Обмен MPI"),
                                          ("h2d", "H2D"), ("d2h", "D2H"), ("mpi_finalize_root", "Finalize")]),
    ]
    for title, phases in timing_tables:
        lines.extend([r"\paragraph{" + title + "}", r"\begingroup\scriptsize",
                      r"\begin{longtable}{lrr" + "r" * len(phases) + "}",
                      r"\toprule", "Режим & $M$ & № & " + " & ".join(label for _, label in phases) + r" \\",
                      r"\midrule\endhead"])
        for run in runs:
            if not run["log"].startswith("bench_"):
                continue
            mode = configure(run)
            label = LABELS[MODES.index(mode)] if mode in MODES else " ".join(map(str, mode))
            label = label.replace("×", r"$\times$")
            repeat = run["log"].rsplit("_r", 1)[-1].split(".")[0]
            values = [f"{float(run[key]):.4f}" if key in run else "--" for key, _ in phases]
            lines.append(" & ".join([label, run["M"], repeat, *values]) + r" \\")
        lines.extend([r"\bottomrule", r"\end{longtable}", r"\endgroup"])
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    runs = list(read_runs(args.results))
    if not runs:
        parser.error("no complete timing records")
    args.out.mkdir(parents=True, exist_ok=True)
    save_csv(args.out / "stage4_runs.csv", runs)
    rows = list(summarize(runs))
    if rows:
        save_csv(args.out / "stage4_summary.csv", rows)
        plot(rows, "speedup", "Speedup vs serial", args.out / "fig_speedup_cuda.png")
        plot(rows, "efficiency", "Efficiency, %", args.out / "fig_efficiency_cuda.png")
        write_tex(args.out / "stage4_results.tex", rows, runs)


if __name__ == "__main__":
    main()
