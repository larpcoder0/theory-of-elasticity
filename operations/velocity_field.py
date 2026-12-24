"""Скорость точки в заданном нестационарном поле."""

import numpy as np


class VelocityField:
    """Поле с коэффициентами A(t) и B(t), заданными функциями."""

    def __init__(self, a, b):
        self.a = a
        self.b = b

    def velocity(self, t: float, position) -> np.ndarray:
        """Вернуть обе компоненты скорости в текущем положении."""
        x1, x2 = position
        v1 = -self.a(t) * x1
        v2 = self.b(t) * x2
        return np.array([v1, v2])
