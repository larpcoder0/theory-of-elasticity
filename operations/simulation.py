"""Движение материальных точек плоского тела на общей сетке времени."""

from models.body import Body
from models.point import Point
from models.trajectory import Trajectory
from operations.runge_kutta import RungeKutta


class Simulation:
    """Каждой начальной точке ставим в соответствие одну траекторию."""

    def __init__(
        self, body: Body, solver: RungeKutta,
        start_time: float, end_time: float, num_steps: int,
    ):
        self.boundary = body.boundary_points()
        self.interior = body.interior_points()
        self.paths: dict[Point, Trajectory] = {}
        for start in self.boundary + self.interior:
            self.paths[start] = solver.integrate(
                start, start_time, end_time, num_steps
            )
        # У всех точек одна сетка времени. Берём её из первой траектории.
        first_path = self.paths[self.boundary[0]]
        self.times = [t for t, _ in first_path.samples]

    def boundary_at(self, time: float) -> list[Point]:
        """Обойти границу в том же порядке, что и в начальный момент."""
        return [self.paths[p].position_at(time) for p in self.boundary]

    def interior_at(self, time: float) -> list[Point]:
        """Положения внутренних точек в заданном узле времени."""
        return [self.paths[p].position_at(time) for p in self.interior]

    def size_at(self, time: float) -> tuple[float, float]:
        """Размах по каждой оси. Для варианта 13 это ширина и высота тела."""
        border = self.boundary_at(time)
        x1 = [p.x1 for p in border]
        x2 = [p.x2 for p in border]
        return max(x1) - min(x1), max(x2) - min(x2)
