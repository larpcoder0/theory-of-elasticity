"""Проверки хранения траектории без численного интегрирования."""

import unittest

from models.point import Point
from models.trajectory import Trajectory


class TrajectoryTests(unittest.TestCase):
    def test_initial_position(self):
        point = Point(-4, -5)
        path = Trajectory(0, point)
        self.assertEqual(path.start, point)
        self.assertEqual(path.end, point)

    def test_time_and_position_stay_together(self):
        first = Point(-4, -5)
        second = Point(-3, -6)
        path = Trajectory(0, first)
        path.add(0.5, second)
        self.assertEqual(path.samples, ((0, first), (0.5, second)))
        self.assertEqual(path.start, first)
        self.assertEqual(path.end, second)

    def test_reject_invalid_times(self):
        point = Point(-4, -5)
        path = Trajectory(0, point)
        path.add(0.1, point)
        for time in (0.1, 0.05, float("nan"), float("inf")):
            with self.subTest(time=time), self.assertRaises(ValueError):
                path.add(time, point)
        self.assertEqual(len(path.samples), 2)

    def test_reject_invalid_start_time(self):
        with self.assertRaises(ValueError):
            Trajectory(float("nan"), Point(-4, -5))
