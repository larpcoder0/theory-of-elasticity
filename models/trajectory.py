"""История движения одной материальной точки."""

from math import isclose, isfinite

from models.point import Point


class Trajectory:
    """Хранит пары (время, положение) в порядке возрастания времени."""

    def __init__(self, start_time: float, start_point: Point):
        if not isfinite(start_time):
            raise ValueError("Начальное время должно быть конечным числом.")
        self._samples = [(start_time, start_point)]

    def add(self, time: float, point: Point):
        """Добавить положение после очередного шага расчёта."""
        last_time, _ = self._samples[-1]
        if not isfinite(time) or time <= last_time:
            raise ValueError("Время должно быть конечным и строго возрастать.")
        self._samples.append((time, point))

    def position_at(self, time: float) -> Point:
        """Найти рассчитанный узел с учётом округления чисел в Python."""
        for t, point in self._samples:
            if isclose(t, time, rel_tol=0, abs_tol=1e-12):
                return point
        raise ValueError(f"Момент t = {time} отсутствует на сетке расчёта.")

    @property
    def samples(self):
        """Все записи траектории, включая начальное положение."""
        return tuple(self._samples)

    @property
    def start(self) -> Point:
        return self._samples[0][1]

    @property
    def end(self) -> Point:
        return self._samples[-1][1]
