"""Проверки стадий таблицы № 4 и временной сетки."""

import unittest
from unittest.mock import Mock

import numpy as np

import config
from models.point import Point
from operations.runge_kutta import RungeKutta
from operations.velocity_field import VelocityField


class RungeKuttaTests(unittest.TestCase):
    def setUp(self):
        self.field = VelocityField(config.a, config.b)
        self.solver = RungeKutta(self.field, config.BUTCHER_TABLE)
        self.center = Point(*config.CENTER)

    def test_stages_and_weights(self):
        # Контрольный пример с простыми скоростями (-x1, x2).
        field = VelocityField(lambda t: 1, lambda t: 1)
        field.velocity = Mock(wraps=field.velocity)
        solver = RungeKutta(field, 4)
        result = solver.step(0.2, Point(1, 1), 0.3)

        calls = field.velocity.call_args_list
        self.assertEqual(len(calls), 3)
        stages = [(0.2, [1, 1]), (0.3, [0.9, 1.1]), (0.4, [0.82, 1.22])]
        for call, (time, position) in zip(calls, stages):
            self.assertAlmostEqual(call.args[0], time)
            np.testing.assert_allclose(call.args[1], position)
        self.assertAlmostEqual(result.x1, 0.7405)
        self.assertAlmostEqual(result.x2, 1.3495)

    def test_variant_time_grid(self):
        path = self.solver.integrate(self.center, 0, 1, 100)
        samples = path.samples
        self.assertEqual(len(samples), 101)
        self.assertEqual(samples[0], (0, self.center))
        for index, expected in zip((20, 60, 100), config.SNAPSHOT_TIMES):
            self.assertAlmostEqual(samples[index][0], expected)
        self.assertEqual(samples[-1][0], 1)

    def test_stationary_point_with_nonzero_start_time(self):
        field = VelocityField(lambda t: 0, lambda t: 0)
        path = RungeKutta(field, 4).integrate(self.center, 0.2, 0.6, 3)
        self.assertEqual(path.samples[0][0], 0.2)
        self.assertEqual(path.samples[-1][0], 0.6)
        for _, point in path.samples:
            self.assertEqual(point, self.center)

    def test_invalid_grid(self):
        cases = [(1, 0), (1, -3), (1, 1.5), (0, 2), (-1, 2), (float("inf"), 2)]
        for end, steps in cases:
            with self.subTest(end=end, steps=steps), self.assertRaises(ValueError):
                self.solver.integrate(self.center, 0, end, steps)

    def test_unsupported_table(self):
        with self.assertRaises(ValueError):
            RungeKutta(self.field, 6)
