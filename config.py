"""Исходные данные варианта 13 и параметры численного расчёта."""

from math import cos


VARIANT = 13
CENTER = (-4, -5)
SIDE_LENGTH = 4
SIDE_DIVISIONS = 8  # Число равных отрезков на каждой стороне квадрата.
BUTCHER_TABLE = 4

START_TIME = 0.0
END_TIME = 1.0
SNAPSHOT_TIMES = (0.2, 0.6, 1.0)
COMPARISON_TIME = 0.6  # Сравниваем траекторию центра и линию тока в этом узле.

# Делим интервал на 100 шагов, чтобы все три момента попали в сетку.
NUM_STEPS = 100
TIME_STEP = (END_TIME - START_TIME) / NUM_STEPS


def a(t):
    """Коэффициент A(t) в формуле v₁ = −A(t)·x₁."""
    return t


def b(t):
    """Коэффициент B(t) в формуле v₂ = B(t)·x₂."""
    return cos(2 * t)
