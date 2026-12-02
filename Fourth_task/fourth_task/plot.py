from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'plots'

METHODS = {
    'MCG59': ('o', '-'),
    'Sobol': ('s', '--')
}


def read_result(path):
    accuracy, performance = {}, {}
    section = None
    analytic_time = None

    for line in path.read_text(encoding='utf-8').splitlines():

        if line.startswith('Black-Scholes mean time per call:'):
            analytic_time = float(line.split(':')[1].split()[0])

        elif line.startswith('ACCURACY'):
            section = 'accuracy'

        elif line.startswith('PERFORMANCE'):
            section = 'performance'

        else:
            parts = line.split()

            if not parts or not parts[0].isdigit():
                continue

            if section == 'accuracy':
                n, _, mcg_error, _, sobol_error = parts

                accuracy[int(n)] = (
                    float(mcg_error),
                    float(sobol_error)
                )

            elif section == 'performance':
                n, method, p, time, speedup, efficiency = parts

                performance[method, int(n), int(p)] = (
                    float(time),
                    float(speedup),
                    float(efficiency)
                )

    if not accuracy or not performance or not analytic_time:
        raise ValueError(f'Incomplete results: {path.name}')

    return accuracy, performance, analytic_time

def prepare(title):
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 8), sharey=True
    )

    fig.suptitle(title, fontsize=15)

    return fig, axes.ravel()

def setup(ax, i, xlabel, ylabel):
    ax.set(
        title=f'Эксперимент {i}',
        xlabel=xlabel,
        ylabel=ylabel
    )

    ax.grid(True, which='both', alpha=0.25)


def save(fig, axes, filename):
    legend = {}

    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles))

    fig.legend(
        legend.values(),
        legend.keys(),
        loc='lower center',
        ncol=4,
        fontsize=9,
        frameon=False
    )

    fig.tight_layout(rect=(0, 0.13, 1, 0.95))

    fig.savefig(
        OUT / filename,
        dpi=160,
        bbox_inches='tight'
    )

    plt.close(fig)


def plot_threads(data, column, title, ylabel, filename):

    fig, axes = prepare(title)

    for i, (ax, (accuracy, perf, _)) in enumerate(
        zip(axes, data), 1
    ):
        ns = sorted(accuracy)
        ps = sorted({p for _, _, p in perf})

        for j, n in enumerate(ns):

            for method, (marker, style) in METHODS.items():

                values = [
                    perf[method, n, p][column]
                    for p in ps
                ]

                ax.plot(
                    ps,
                    values,
                    marker=marker,
                    linestyle=style,
                    color=f'C{j}',
                    label=f'{method}, N={n}'
                )

        ax.set_xticks(ps)

        if column == 0:
            ax.set_yscale('log')

        elif column == 1:
            ax.plot(
                ps, ps, ':',
                color='gray',
                label='Идеальное ускорение'
            )

        else:
            ax.axhline(
                100,
                linestyle=':',
                color='gray',
                label='100%'
            )

        setup(ax, i, 'Количество потоков', ylabel)

    save(fig, axes, filename)


def set_n_axis(ax, ns):
    ax.set_xscale('log', base=2)

    ax.set_xticks(
        ns,
        [f'{n:,}'.replace(',', ' ') for n in ns],
        rotation=20
    )

    ax.set_yscale('log')


def plot_size(data):
    fig, axes = prepare(
        'Зависимость времени выполнения от числа итераций'
    )

    for i, (ax, (accuracy, perf, bs_time)) in enumerate(
        zip(axes, data), 1
    ):
        ns = sorted(accuracy)

        for j, (method, (marker, _)) in enumerate(METHODS.items()):

            for p, style in [(1, '-'), (8, '--')]:

                values = [
                    perf[method, n, p][0]
                    for n in ns
                ]

                ax.plot(
                    ns,
                    values,
                    marker=marker,
                    linestyle=style,
                    color=f'C{j}',
                    label=f'{method}, p={p}'
                )

        ax.axhline(
            bs_time,
            color='gray',
            linestyle=':',
            label='Блэк–Шоулс'
        )

        set_n_axis(ax, ns)

        setup(
            ax, i,
            'Количество итераций N',
            'Время, с'
        )

    save(fig, axes, '04_time_vs_n.png')

def plot_accuracy(data):
    fig, axes = prepare(
        'Зависимость абсолютной погрешности от числа итераций'
    )

    for i, (ax, (accuracy, _, _)) in enumerate(
        zip(axes, data), 1
    ):
        ns = sorted(accuracy)

        for j, (method, (marker, style)) in enumerate(METHODS.items()):

            values = [accuracy[n][j] for n in ns]

            ax.plot(
                ns,
                values,
                marker=marker,
                linestyle=style,
                label=method
            )

        set_n_axis(ax, ns)

        setup(
            ax, i,
            'Количество итераций N',
            'Абсолютная погрешность'
        )

    save(fig, axes, '05_accuracy.png')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)

    data = [
        read_result(ROOT / f'results_{i}.txt')
        for i in range(1, 5)
    ]

    plot_threads(
        data, 0,
        'Время выполнения',
        'Время, с',
        '01_time.png'
    )

    plot_threads(
        data, 1,
        'Ускорение',
        'Ускорение',
        '02_speedup.png'
    )

    plot_threads(
        data, 2,
        'Эффективность',
        'Эффективность, %',
        '03_efficiency.png'
    )

    plot_size(data)
    plot_accuracy(data)

    print(f'Готово: графики сохранены в {OUT}')
