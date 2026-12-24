"""Поля скоростей на общей области движения тела."""

import matplotlib.pyplot as plt
import numpy as np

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
