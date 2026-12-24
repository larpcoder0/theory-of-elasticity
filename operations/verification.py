"""Независимая проверка численного решения для варианта 13."""

from math import exp, hypot, sin

from models.point import Point
from models.trajectory import Trajectory


class SolutionCheck:
    """Сравнение одной траектории с точным решением в тех же узлах времени."""

    def __init__(self, path: Trajectory):
        self.samples = path.samples
        self.start_time, self.start = self.samples[0]

    def exact_position(self, t: float) -> Point:
        """Решение уравнений x1' = -t x1 и x2' = cos(2t) x2."""
        t0 = self.start_time
        x1 = self.start.x1 * exp(-(t**2 - t0**2) / 2)
        x2 = self.start.x2 * exp((sin(2 * t) - sin(2 * t0)) / 2)
        return Point(x1, x2)

    def errors(self) -> list[float]:
        """Расстояния между численной и точной позициями во всех узлах."""
        distances = []
        for t, point in self.samples:
            exact = self.exact_position(t)
            distance = hypot(point.x1 - exact.x1, point.x2 - exact.x2)
            distances.append(distance)
        return distances
