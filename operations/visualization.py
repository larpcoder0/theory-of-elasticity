"""Построение графиков."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from models.square import Square
from operations.simulation import Simulation


BLUE = "#174d7b"
TEAL = "#087d77"
ORANGE = "#c44c15"


def motion_limits(simulation: Simulation):
    """Общая область графиков с запасом вокруг всех траекторий."""
    points = [p for path in simulation.paths.values() for _, p in path.samples]
    x = [p.x1 for p in points]
    y = [p.x2 for p in points]
    margin = 0.65
    return (min(x) - margin, max(x) + margin), (min(y) - margin, max(y) + margin)


def prepare_axes(ax, limits):
    """Один и тот же масштаб координат на всех рисунках движения."""
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.set_aspect("equal")
    ax.set_axisbelow(True)
    ax.grid(color="#e0e6eb", linewidth=0.7)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel("$x_1$", fontsize=12)
    ax.set_ylabel("$x_2$", fontsize=12, rotation=0, labelpad=12)
    for spine in ax.spines.values():
        spine.set_color("#cdd7de")


def coordinates(points):
    """Разделить список точек на два списка координат для Matplotlib."""
    return [p.x1 for p in points], [p.x2 for p in points]


class Visualization:
    """Графики для анализа движения тела."""

    @staticmethod
    def initial_square(square: Square):
        """Показать квадрат, сетку материальных точек и центр при t = 0."""
        fig, ax = plt.subplots(figsize=(7, 7.5), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.15, h_pad=0.15)
        ax.set_title("Начальное положение квадрата при $t = 0$", fontsize=15, pad=14)
        ax.set_aspect("equal")
        ax.set_axisbelow(True)
        ax.grid(color="#e0e6eb", linewidth=0.7)
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.yaxis.set_major_locator(MultipleLocator(1))

        # Показываем начало координат и оставляем место для подписей вершин.
        a, b, _, d = square.vertices
        ax.set_xlim(min(a.x1, 0) - 1.4, max(b.x1, 0) + 0.8)
        ax.set_ylim(min(d.x2, 0) - 1, max(a.x2, 0) + 0.8)
        ax.axhline(0, color="#34495e", linewidth=1.2)
        ax.axvline(0, color="#34495e", linewidth=1.2)
        ax.set_xlabel("$x_1$", fontsize=14)
        ax.set_ylabel("$x_2$", fontsize=14, rotation=0, labelpad=12)
        for spine in ax.spines.values():
            spine.set_color("#cdd7de")

        border = square.boundary_points()
        inside = square.interior_points()
        x = [p.x1 for p in border]
        y = [p.x2 for p in border]
        ax.fill(x, y, facecolor="#e8f4fa", edgecolor="#174d7b", linewidth=1.8)
        ax.scatter(x, y, color="#174d7b", s=21, label="Граница", zorder=3)
        ax.scatter(
            [p.x1 for p in inside], [p.x2 for p in inside],
            color="#16867f", s=16, label="Внутренние точки", zorder=3,
        )

        # Смещения подписей в типографских пунктах, вне контура квадрата.
        offsets = [(-12, 12), (12, 12), (12, -12), (-12, -12)]
        for name, point, offset in zip("ABCD", square.vertices, offsets):
            ax.annotate(
                name, (point.x1, point.x2), xytext=offset, textcoords="offset points",
                ha="center", va="center", fontsize=12, weight="bold", color="#174d7b",
            )

        center = square.center
        ax.scatter(
            center.x1, center.x2, marker="D", s=68, color="#c44c15",
            edgecolor="white", label="Центр $C_0$", zorder=4,
        )
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, 0.84), ncols=3,
            frameon=False, handletextpad=0.3, columnspacing=1.2,
        )
        return fig

    @staticmethod
    def trajectories(square: Square, simulation: Simulation):
        """Слева выделить характерные точки, справа показать все пути."""
        fig, (left, right) = plt.subplots(1, 2, figsize=(9, 7.6), layout="constrained")
        fig.suptitle("Траектории материальных точек", fontsize=16)
        limits = motion_limits(simulation)
        for ax in (left, right):
            prepare_axes(ax, limits)
        left.set_title("Вершины и центр")
        right.set_title(f"Все траектории ({len(simulation.paths)})")

        for start, path in simulation.paths.items():
            points = [point for _, point in path.samples]
            color = BLUE if start in simulation.boundary else TEAL
            right.plot(*coordinates(points), color=color, lw=0.9, alpha=0.7)
            right.scatter(start.x1, start.x2, facecolor="white", edgecolor=color,
                          linewidth=0.9, s=10, zorder=3)

        selected = dict(zip(square.vertices, "ABCD"))
        if square.center in simulation.paths:
            selected[square.center] = "$C_0$"
        for start, name in selected.items():
            path = simulation.paths[start]
            points = [point for _, point in path.samples]
            color = ORANGE if start == square.center else BLUE
            left.plot(*coordinates(points), color=color, lw=2)
            left.scatter(start.x1, start.x2, facecolor="white", edgecolor=color,
                         linewidth=1.6, s=40, zorder=3)
            left.scatter(path.end.x1, path.end.x2, color=color, s=34, zorder=3)
            offset = (15, -12) if start == square.center else (0, 7)
            left.annotate(name, (start.x1, start.x2), xytext=offset,
                          textcoords="offset points", ha="center", color=color,
                          fontsize=12, weight="bold")
            # Стрелка направлена от предыдущего узла к следующему.
            i = len(points) // 2
            before, after = points[i - 1], points[i]
            left.annotate("", (after.x1, after.x2), (before.x1, before.x2),
                          arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8,
                                          shrinkA=0, shrinkB=0, mutation_scale=14))

        keys = [
            Line2D([], [], marker="o", ls="", mfc="white", color=BLUE, label="Начало"),
            Line2D([], [], marker="o", ls="", color=BLUE, label="Конец"),
            Line2D([], [], color=ORANGE, label="Центр"),
            Line2D([], [], color=BLUE, label="Граница"),
            Line2D([], [], color=TEAL, label="Внутренние точки"),
        ]
        fig.legend(handles=keys, loc="outside lower center", ncols=5, frameon=False)
        return fig

    @staticmethod
    def deformation(simulation: Simulation):
        """Сопоставить контуры тела и проследить за размерами его сторон."""
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 7), layout="constrained")
        fig.suptitle("Деформация квадрата", fontsize=16)
        prepare_axes(left, motion_limits(simulation))
        times = simulation.times
        left.set_title("Начальная и конечная формы")
        for t, color, style in [(times[0], BLUE, "--"), (times[-1], TEAL, "-")]:
            border = simulation.boundary_at(t)
            left.fill(*coordinates(border), color=color, alpha=0.09)
            left.plot(*coordinates(border + [border[0]]), color=color,
                      ls=style, lw=2, label=f"$t = {t:g}$")
        left.legend(loc="lower left", frameon=False)

        sizes = [simulation.size_at(t) for t in times]
        widths, heights = zip(*sizes)
        right.set_title("Изменение размеров тела")
        right.plot(times, widths, color=BLUE, lw=2.2, label="Ширина")
        right.plot(times, heights, color=TEAL, lw=2.2, label="Высота")
        right.set_xlim(times[0], times[-1])
        right.set_xlabel("Время $t$")
        right.set_ylabel("Длина стороны")
        right.set_box_aspect(1.15)
        peak = heights.index(max(heights))
        right.scatter(times[peak], heights[peak], color=TEAL, s=30, zorder=3)
        right.annotate(
            f"Максимум на сетке\n$t = {times[peak]:g}$",
            (times[peak], heights[peak]), xytext=(0, -42),
            textcoords="offset points", ha="center", color=TEAL,
        )
        for spine in right.spines.values():
            spine.set_color("#cdd7de")
        right.grid(color="#e0e6eb", linewidth=0.7)
        right.legend(loc="center right", frameon=False)
        return fig

    @staticmethod
    def snapshots(simulation: Simulation, times):
        """Показать одни и те же материальные точки в разные моменты."""
        fig, axes = plt.subplots(1, len(times), figsize=(12, 5.3), layout="constrained")
        fig.suptitle("Изменение формы и положения тела", fontsize=16)
        limits = motion_limits(simulation)
        for ax, t in zip(axes, times):
            prepare_axes(ax, limits)
            ax.set_title(f"$t = {t:g}$")
            border = simulation.boundary_at(t)
            inside = simulation.interior_at(t)
            ax.fill(*coordinates(border), facecolor="#e8f4fa", edgecolor=BLUE, lw=1.5)
            ax.scatter(*coordinates(border), s=10, color=BLUE, zorder=3)
            ax.scatter(*coordinates(inside), s=8, color=TEAL, zorder=3)
        return fig
