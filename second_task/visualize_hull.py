"""Тесты алгоритма выпуклой оболочки + визуализация для лабораторной №2.

Положите рядом с исполняемым файлом hull и выполните:
    python3 visualize_hull.py
"""

import random
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
PROGRAM = ROOT / "hull"
THREADS = 4


def reference_hull(points):
    """Эталонная выпуклая оболочка: алгоритм монотонной цепи."""
    pts = sorted(set(points))
    if len(pts) <= 1:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def run_program(points):
    stdin = str(len(points)) + "\n" + "\n".join(f"{x} {y}" for x, y in points) + "\n"
    result = subprocess.run(
        [str(PROGRAM), str(THREADS)], input=stdin, text=True,
        capture_output=True, timeout=25, check=True,
    )
    lines = result.stdout.strip().splitlines()
    if not lines:
        raise ValueError("Программа не вывела результат")
    count = int(lines[0])
    actual = [tuple(map(float, line.split())) for line in lines[1:]]
    if len(actual) != count:
        raise ValueError(f"Заявлено {count} вершин, но выведено {len(actual)}")
    return actual, result.stderr


def check(points, name):
    expected = reference_hull(points)
    try:
        actual, timing = run_program(points)
        # Для тестов применяются только целочисленные координаты:
        # напечатанных шести знаков после точки достаточно для точного сравнения.
        if len(actual) != len(expected) or set(actual) != set(expected):
            raise AssertionError(
                f"ожидались вершины {expected}, получены {actual}"
            )
        if len(actual) >= 3:
            area2 = sum(actual[i][0] * actual[(i + 1) % len(actual)][1]
                        - actual[(i + 1) % len(actual)][0] * actual[i][1]
                        for i in range(len(actual)))
            if area2 <= 0:
                raise AssertionError("Вершины идут не против часовой стрелки")
        print(f"OK: {name} ({len(points)} точек, {len(actual)} вершин)")
        return actual, timing
    except (AssertionError, ValueError, subprocess.SubprocessError) as err:
        print(f"ОШИБКА: {name}: {err}")
        return None, None


def make_points(n, seed):
    rng = random.Random(seed)
    points = set()
    while len(points) < n:
        points.add((rng.randrange(-10000, 10001), rng.randrange(-10000, 10001)))
    return list(points)


def plot(points, hull):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    xs, ys = zip(*points)
    for ax in axes:
        ax.scatter(xs, ys, s=7, color="#4c78a8", alpha=0.55)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    axes[0].set_title("Исходные точки")
    axes[1].set_title("Построенная выпуклая оболочка")
    if len(hull) > 1:
        cycle = hull + [hull[0]]
        hx, hy = zip(*cycle)
        axes[1].plot(hx, hy, color="#e45756", linewidth=2)
        axes[1].scatter([p[0] for p in hull], [p[1] for p in hull],
                        s=28, color="#e45756", zorder=3)
    fig.tight_layout()
    target = ROOT / "hull_visualization.png"
    fig.savefig(target, dpi=180)
    plt.close(fig)
    print(f"\nВизуализация сохранена: {target.name}")


def main():
    if not PROGRAM.is_file():
        raise SystemExit("Не найден исполняемый файл hull. Сначала скомпилируйте hull.c")

    tests = [
        ("одна точка", [(0, 0)]),
        ("две точки", [(0, 0), (4, 4)]),
        ("треугольник", [(0, 0), (5, 0), (1, 4)]),
        ("квадрат с внутренними точками", [(0, 0), (0, 4), (4, 0), (4, 4), (1, 1), (2, 2), (3, 1), (2, 3)]),
        ("точки на одной прямой", [(i, 2 * i) for i in range(25)]),
        ("много точек на границе", [(x, y) for x in range(20) for y in (0, 19)] + [(x, y) for y in range(1, 19) for x in (0, 19)]),
    ]
    for n in (100, 1000, 5000):
        tests.append((f"случайные {n}", make_points(n, seed=n)))

    failures = 0
    for name, points in tests:
        hull, _ = check(points, name)
        if hull is None:
            failures += 1

    if failures:
        print(f"\nНе пройдено тестов: {failures}. Исправьте алгоритм перед измерением производительности.")
        raise SystemExit(1)

    points = make_points(1000, seed=2026)
    hull, timing = run_program(points)
    plot(points, hull)
    print("Все тесты пройдены.\n" + timing.strip())


if __name__ == "__main__":
    main()
