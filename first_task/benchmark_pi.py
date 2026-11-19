"""Запуск экспериментов и построение графиков для первой задачи OpenMP."""
import csv
import re
import statistics
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SIZES = [1_000_000, 10_000_000, 100_000_000]
THREADS = [1, 2, 4, 8]
REPEATS = 5


def main():
    rows = []
    for n in SIZES:
        for p in THREADS:
            for repeat in range(1, REPEATS + 1):
                output = subprocess.check_output([str(ROOT / "pi"), str(n), str(p)], text=True)
                values = dict(re.findall(r"^(pi|error|time) = ([\d.]+)$", output, re.MULTILINE))
                row = {"n": n, "threads": p, "repeat": repeat,
                       "time": float(values["time"]), "pi": float(values["pi"]),
                       "error": float(values["error"])}
                rows.append(row)
                print(row, flush=True)

    with (ROOT / "pi_measurements.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    mean_time = {(n, p): statistics.mean(row["time"] for row in rows
                                      if row["n"] == n and row["threads"] == p)
                 for n in SIZES for p in THREADS}
    summary = []
    for n in SIZES:
        for p in THREADS:
            t = mean_time[n, p]
            speedup = mean_time[n, 1] / t
            summary.append({"n": n, "threads": p, "avg_time": t,
                            "speedup": speedup, "efficiency": speedup / p})
    with (ROOT / "pi_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    for metric, ylabel, filename in [
        ("avg_time", "Время, с", "pi_time.png"),
        ("speedup", "Ускорение", "pi_speedup.png"),
        ("efficiency", "Эффективность", "pi_efficiency.png"),
    ]:
        plt.figure(figsize=(8, 5))
        for n in SIZES:
            subset = [r for r in summary if r["n"] == n]
            plt.plot(THREADS, [r[metric] for r in subset], "o-", label=f"N = {n:,}".replace(",", " "))
        plt.xticks(THREADS)
        plt.xlabel("Число потоков")
        plt.ylabel(ylabel)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(ROOT / filename, dpi=160)
        plt.close()


if __name__ == "__main__":
    main()
