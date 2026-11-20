"""Измерения OpenMP для второй задачи: выпуклая оболочка Препараты — Хонга.

Положить рядом с скомпилированным исполняемым файлом hull.
Запуск: python3 benchmark_hull.py
"""

import csv
import random
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
PROGRAM = ROOT / "hull"
SIZES = [10_000, 100_000, 1_000_000]
THREADS = [1, 2, 4, 8]
REPEATS = 5


def generate_points(path, n):
    """Один и тот же набор точек используется для всех потоков и повторов."""
    rng = random.Random(2026 + n)
    with path.open("w", buffering=1024 * 1024) as file:
        file.write(f"{n}\n")
        for _ in range(n):
            file.write(f"{rng.randrange(-1_000_000_000, 1_000_000_001)} "
                       f"{rng.randrange(-1_000_000_000, 1_000_000_001)}\n")


def run_once(path, nthreads):
    with path.open("r") as stdin:
        result = subprocess.run(
            [str(PROGRAM), str(nthreads)],
            stdin=stdin, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            text=True, timeout=180, check=True,
        )
    sort_match = re.search(r"sort time\s*=\s*([0-9.]+)", result.stderr)
    hull_match = re.search(r"hull time\s*=\s*([0-9.]+)", result.stderr)
    if sort_match is None or hull_match is None:
        raise ValueError("Нет строк 'sort time' и 'hull time' в stderr программы hull")
    sort_time = float(sort_match.group(1))
    hull_time = float(hull_match.group(1))
    return sort_time, hull_time


def save_csv(name, data):
    with (ROOT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def create_plots(summary):
    metrics = [
        ("avg_total", "Время выполнения, с", "hull_time.png"),
        ("speedup", "Ускорение", "hull_speedup.png"),
        ("efficiency", "Эффективность", "hull_efficiency.png"),
    ]
    for field, y_label, filename in metrics:
        plt.figure(figsize=(8, 5))
        for n in SIZES:
            subset = [row for row in summary if row["n"] == n]
            plt.plot(THREADS, [row[field] for row in subset], "o-",
                     label=f"N = {n:,}".replace(",", " "))
        plt.xticks(THREADS)
        plt.xlabel("Количество потоков")
        plt.ylabel(y_label)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(ROOT / filename, dpi=170)
        plt.close()
        print(f"Сохранён график: {filename}")


def main():
    if not PROGRAM.is_file():
        raise SystemExit("Не найден файл 'hull'. Сначала скомпилируй hull.c в hull.")

    measurements = []
    with tempfile.TemporaryDirectory(prefix="hull_benchmark_") as folder:
        points_file = Path(folder) / "points.txt"
        for n in SIZES:
            print(f"\nГенерация {n:,} точек...".replace(",", " "), flush=True)
            generate_points(points_file, n)
            for threads in THREADS:
                for repeat in range(1, REPEATS + 1):
                    sort_time, hull_time = run_once(points_file, threads)
                    record = {
                        "n": n, "threads": threads, "repeat": repeat,
                        "sort_time": sort_time, "hull_time": hull_time,
                        "total_time": sort_time + hull_time,
                    }
                    measurements.append(record)
                    print(f"N={n}  потоки={threads}  запуск={repeat}: "
                          f"всего {record['total_time']:.6f} с", flush=True)

    save_csv("hull_measurements.csv", measurements)

    summary = []
    for n in SIZES:
        baseline = statistics.mean(row["total_time"] for row in measurements
                                   if row["n"] == n and row["threads"] == 1)
        for threads in THREADS:
            current = [row for row in measurements
                       if row["n"] == n and row["threads"] == threads]
            avg_sort = statistics.mean(row["sort_time"] for row in current)
            avg_hull = statistics.mean(row["hull_time"] for row in current)
            avg_total = statistics.mean(row["total_time"] for row in current)
            speedup = baseline / avg_total
            summary.append({
                "n": n, "threads": threads,
                "avg_sort": avg_sort, "avg_hull": avg_hull,
                "avg_total": avg_total, "speedup": speedup,
                "efficiency": speedup / threads,
            })

    save_csv("hull_summary.csv", summary)
    create_plots(summary)
    print("\nГотово! Данные: hull_measurements.csv, hull_summary.csv")
    print("Важно: ускорение считается для сортировки + построения оболочки.")


if __name__ == "__main__":
    main()
