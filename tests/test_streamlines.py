"""Проверки геометрии и направления линий тока."""

import unittest
from math import pi

import numpy as np

import config
from models.point import Point
from operations.streamlines import Streamlines
from operations.velocity_field import VelocityField


class StreamlineTests(unittest.TestCase):
    field = VelocityField(config.a, config.b)
    limits = ((-7, -0.5), (-13, -2))
    point = Point(-4, -5)

    def test_passes_through_seed(self):
        for time in config.SNAPSHOT_TIMES:
            x, y = Streamlines(self.field, time).through(self.point, self.limits)
            self.assertTrue(np.any((x == self.point.x1) & (y == self.point.x2)))

    def test_family_stays_in_bounds_and_follows_velocity(self):
        for time in config.SNAPSHOT_TIMES:
            curves = Streamlines(self.field, time).family(self.limits)
            self.assertGreater(len(curves), 1)
            for x, y in curves:
                for values, (low, high) in zip((x, y), self.limits):
                    self.assertGreaterEqual(min(values), low - 1e-12)
                    self.assertLessEqual(max(values), high + 1e-12)
                # Для постоянного t величина B ln|x₁| + A ln|x₂| постоянна.
                invariant = np.cos(2 * time) * np.log(-x) + time * np.log(-y)
                np.testing.assert_allclose(invariant, invariant[0], atol=1e-12, rtol=0)
                v1, v2 = self.field.velocity(time, (x[:-1], y[:-1]))
                self.assertTrue(np.all(v1 * np.diff(x) + v2 * np.diff(y) >= 0))

    def test_vertical_at_start(self):
        x, y = Streamlines(self.field, 0).through(self.point, self.limits)
        np.testing.assert_equal(x, self.point.x1)
        np.testing.assert_allclose(y[[0, -1]], [-2, -13])

    def test_horizontal_at_turn(self):
        x, y = Streamlines(self.field, pi / 4).through(self.point, self.limits)
        np.testing.assert_equal(y, self.point.x2)
        np.testing.assert_allclose(x[[0, -1]], [-7, -0.5])

    def test_rejects_point_outside_domain(self):
        with self.assertRaises(ValueError):
            Streamlines(self.field, 0.6).through(Point(0, -5), self.limits)
