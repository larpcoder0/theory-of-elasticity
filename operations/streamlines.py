"""Линии тока в третьей четверти для поля варианта 13."""

from math import log

import numpy as np

from models.point import Point
from operations.velocity_field import VelocityField


class Streamlines:
    """Фиксируем время и решаем dx/ds = v(t, x) при постоянных коэффициентах."""

    def __init__(self, field: VelocityField, time: float):
        self.rate1 = -field.a(time)
        self.rate2 = field.b(time)
        # При t = π/4 вычисленное значение cos(2t) отличается от нуля на округление.
        if abs(self.rate2) < 1e-15:
            self.rate2 = 0.0

    def through(self, point: Point, limits):
        """Вернуть видимую часть линии, проходящей через point при s = 0."""
        start, stop = -np.inf, np.inf
        for value, rate, bounds in (
            (point.x1, self.rate1, limits[0]),
            (point.x2, self.rate2, limits[1]),
        ):
            low, high = bounds
            if not low <= value <= high < 0:
                raise ValueError("Точка должна лежать в заданной области III четверти")
            if rate == 0:
                continue  # Эта координата постоянна и не ограничивает параметр s.
            # Решаем value * exp(rate * s) = граница для обеих сторон.
            s1 = log(low / value) / rate
            s2 = log(high / value) / rate
            start = max(start, min(s1, s2))
            stop = min(stop, max(s1, s2))

        if self.rate1 == self.rate2 == 0:
            raise ValueError("При нулевой скорости направление линии не определено")
        # Добавляем s = 0, даже если его нет на равномерной сетке.
        s = np.unique(np.append(np.linspace(start, stop, 201), 0.0))
        return point.x1 * np.exp(self.rate1 * s), point.x2 * np.exp(self.rate2 * s)

    def family(self, limits):
        """Расположить исходные точки вдоль диагонали поперёк потока."""
        (left, right), (bottom, top) = limits
        if self.rate2 < 0:
            bottom, top = top, bottom
        curves = []
        for fraction in np.linspace(0, 1, 21)[1:-1]:
            x = left + fraction * (right - left)
            y = bottom + fraction * (top - bottom)
            curves.append(self.through(Point(x, y), limits))
        return curves
