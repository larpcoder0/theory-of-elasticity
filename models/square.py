"""Начальная геометрия квадрата со сторонами вдоль координатных осей."""

from math import isfinite

from models.body import Body
from models.point import Point


class Square(Body):
    """Квадрат с равномерной сеткой материальных точек."""

    def __init__(self, center: Point, side_length: float, divisions: int):
        super().__init__(center)
        if not isfinite(side_length) or side_length <= 0:
            raise ValueError("Длина стороны должна быть положительной и конечной.")
        if type(divisions) is not int or divisions < 1:
            raise ValueError("Число делений стороны должно быть целым и положительным.")
        if not isfinite(center.x1) or not isfinite(center.x2):
            raise ValueError("Координаты центра должны быть конечными числами.")

        half = side_length / 2
        if abs(center.x1) <= half or abs(center.x2) <= half:
            raise ValueError("Квадрат пересекает координатную ось или касается её.")

        self.side_length = side_length
        self.divisions = divisions

    def _grid_point(self, column: int, row: int) -> Point:
        """Отсчитываем столбцы вправо, строки вниз от верхней левой вершины."""
        half = self.side_length / 2
        step = self.side_length / self.divisions
        x1 = self.center.x1 - half + column * step
        x2 = self.center.x2 + half - row * step
        return Point(x1, x2)

    @property
    def vertices(self) -> tuple[Point, ...]:
        """Вершины A, B, C, D по часовой стрелке."""
        n = self.divisions
        return (
            self._grid_point(0, 0),
            self._grid_point(n, 0),
            self._grid_point(n, n),
            self._grid_point(0, n),
        )

    def boundary_points(self) -> list[Point]:
        """Начало каждой стороны включаем в обход, конец оставляем следующей."""
        n = self.divisions
        points = []
        for i in range(n):
            points.append(self._grid_point(i, 0))      # A → B
        for i in range(n):
            points.append(self._grid_point(n, i))      # B → C
        for i in range(n):
            points.append(self._grid_point(n - i, n))  # C → D
        for i in range(n):
            points.append(self._grid_point(0, n - i))  # D → A
        return points

    def interior_points(self) -> list[Point]:
        """Пропускаем крайние строки и столбцы, уже вошедшие в границу."""
        points = []
        for row in range(1, self.divisions):
            for column in range(1, self.divisions):
                points.append(self._grid_point(column, row))
        return points
