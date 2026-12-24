"""Явный трёхстадийный метод Рунге — Кутты по таблице Бутчера № 4."""

from math import isfinite

import numpy as np

from models.point import Point
from models.trajectory import Trajectory
from operations.velocity_field import VelocityField


class RungeKutta:
    """Расчёт траектории одной материальной точки."""

    def __init__(self, field: VelocityField, table_number: int):
        if table_number != 4:
            raise ValueError("Для варианта 13 реализована только таблица Бутчера № 4.")
        self.field = field

    def step(self, t: float, point: Point, h: float) -> Point:
        """Перейти из момента t в момент t + h за три вычисления скорости."""
        x = np.array([point.x1, point.x2], dtype=float)
        f = self.field.velocity

        # Каждая стадия вычисляется относительно начала шага.
        k1 = f(t, x)
        k2 = f(t + h / 3, x + h / 3 * k1)
        k3 = f(t + 2 * h / 3, x + 2 * h / 3 * k2)

        # Веса 1/4, 0, 3/4. Вторая стадия нужна для вычисления третьей.
        next_x = x + h * (k1 / 4 + 3 * k3 / 4)
        return Point(float(next_x[0]), float(next_x[1]))

    def integrate(
        self, start: Point, start_time: float, end_time: float, num_steps: int
    ) -> Trajectory:
        """Разбить интервал на равные шаги и сохранить оба его конца."""
        if type(num_steps) is not int or num_steps <= 0:
            raise ValueError("Число шагов должно быть целым и положительным.")
        if not isfinite(end_time - start_time) or end_time <= start_time:
            raise ValueError("Нужен конечный интервал с возрастающим временем.")

        h = (end_time - start_time) / num_steps
        path = Trajectory(start_time, start)
        point = start
        for i in range(num_steps):
            # Вычисляем время по номеру шага, чтобы не накапливать ошибку суммы.
            t = start_time + i * h
            point = self.step(t, point, h)
            next_time = end_time if i + 1 == num_steps else start_time + (i + 1) * h
            path.add(next_time, point)
        return path
