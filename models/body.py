"""Общие свойства плоских тел."""

from abc import ABC, abstractmethod

from models.point import Point


class Body(ABC):
    """Для расчёта движения нужны точки границы и внутренние точки тела."""

    def __init__(self, center: Point):
        self.center = center

    @abstractmethod
    def boundary_points(self) -> list[Point]:
        """Вернуть точки в порядке обхода границы без повтора первой точки."""

    @abstractmethod
    def interior_points(self) -> list[Point]:
        """Вернуть точки внутри тела без границы."""
