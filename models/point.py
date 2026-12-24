"""Положение материальной точки на плоскости."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    """Координаты точки в один момент времени."""

    x1: float
    x2: float
