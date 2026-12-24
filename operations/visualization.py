"""Построение графиков."""

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from models.square import Square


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
