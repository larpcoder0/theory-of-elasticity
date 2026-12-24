"""Поля скоростей на общей области движения тела."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from models.trajectory import Trajectory
from operations.simulation import Simulation
from operations.streamlines import Streamlines
from operations.velocity_field import VelocityField
from operations.visualization import (
    BLUE, ORANGE, TEAL, coordinates, motion_limits, prepare_axes,
)


class FlowPlots:
    """Графики поля и границы тела в заданные моменты времени."""

    def __init__(self, field: VelocityField, simulation: Simulation):
        self.field = field
        self.simulation = simulation
        self.limits = motion_limits(simulation)

    def draw_boundary(self, ax, time: float):
        """На всех графиках отмечаем текущее положение границы тела."""
        border = self.simulation.boundary_at(time)
        ax.plot(*coordinates(border + [border[0]]), color=ORANGE, lw=1.6,
                label="Контур тела", zorder=3)

    def draw_velocity(self, ax, time: float):
        """Длины стрелок пропорциональны скорости при общем масштабе."""
        prepare_axes(ax, self.limits)
        (left, right), (bottom, top) = self.limits
        # Стрелки размещаем в центрах ячеек, оставляя отступ от рамки.
        x = np.linspace(left + 0.3, right - 0.3, 10)
        y = np.linspace(bottom + 0.35, top - 0.35, 14)
        x1, x2 = np.meshgrid(x, y)
        v1, v2 = self.field.velocity(time, (x1, x2))
        arrows = ax.quiver(
            x1, x2, v1, v2, angles="xy", scale_units="xy", scale=18,
            pivot="mid", color=BLUE, width=0.005, minlength=0,
        )
        self.draw_boundary(ax, time)
        return arrows

    def velocity_fields(self, times):
        """Сравнить поле скоростей в трёх заданных состояниях."""
        fig, axes = plt.subplots(1, len(times), figsize=(11, 6.6), layout="constrained")
        fig.suptitle("Поле скоростей в разные моменты времени", fontsize=16)
        for ax, time in zip(axes, times):
            ax.set_title(f"$t = {time:g}$")
            self.draw_velocity(ax, time)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
                   frameon=False)
        return fig

    def pair(self, time: float):
        """Показать поле и линии тока при одном и том же времени."""
        fig, (left, right) = plt.subplots(1, 2, figsize=(9, 7.6), layout="constrained")
        fig.suptitle(f"Движение тела при $t = {time:g}$", fontsize=16)
        left.set_title("Поле скоростей")
        self.draw_velocity(left, time)
        right.set_title("Линии тока")
        prepare_axes(right, self.limits)
        lines = Streamlines(self.field, time)
        for x, y in lines.family(self.limits):
            right.plot(x, y, color=TEAL, lw=1.2)
            # Стрелка указывает направление возрастания параметра s.
            i = len(x) // 2
            right.annotate(
                "", xy=(x[i + 1], y[i + 1]), xytext=(x[i - 1], y[i - 1]),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, mutation_scale=13,
                                shrinkA=0, shrinkB=0),
            )
        self.draw_boundary(right, time)
        fig.legend(*left.get_legend_handles_labels(), loc="outside lower center",
                   frameon=False)
        return fig

    def comparison(self, path: Trajectory, time: float):
        """Сопоставить движение центра с линией тока через его положение в момент time."""
        point = path.position_at(time)
        line = Streamlines(self.field, time).through(point, self.limits)
        track = coordinates([p for _, p in path.samples])
        fig, (full, detail) = plt.subplots(1, 2, figsize=(9.6, 7.6), layout="constrained")
        fig.suptitle("Траектория центра и линия тока", fontsize=16)
        full.set_title("Общая область движения")
        prepare_axes(full, self.limits)
        detail.set_title(f"Окрестность точки $P$ при $t = {time:g}$")
        zoom = ((point.x1 - 1.35, point.x1 + 1.35), (point.x2 - 2.15, point.x2 + 2.15))
        prepare_axes(detail, zoom)
        for axis in (detail.xaxis, detail.yaxis):
            axis.set_major_locator(MultipleLocator(0.5))

        for ax in (full, detail):
            ax.plot(*track, color=BLUE, lw=2.4, label="Траектория центра")
            ax.plot(*line, "--", color=TEAL, lw=2, label=f"Линия тока при $t = {time:g}$")
            ax.scatter(point.x1, point.x2, color=ORANGE, edgecolor="white", s=65,
                       zorder=4, label="Общая точка $P$")
            ax.annotate("$P$", (point.x1, point.x2), xytext=(-17, -10),
                        textcoords="offset points", color=ORANGE, fontsize=12)
            for t, p in (path.samples[0], path.samples[-1]):
                ax.annotate(f"$t = {t:g}$", (p.x1, p.x2), xytext=(5, 6),
                            textcoords="offset points", color=BLUE)
        fig.legend(*full.get_legend_handles_labels(), loc="outside lower center",
                   ncols=3, frameon=False)
        return fig
