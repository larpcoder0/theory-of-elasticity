"""Проверка движения тела по точному решению варианта 13."""

import unittest
from math import exp, hypot, sin

import config
from models.point import Point
from models.square import Square
from operations.runge_kutta import RungeKutta
from operations.simulation import Simulation
from operations.velocity_field import VelocityField


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.square = Square(
            Point(*config.CENTER), config.SIDE_LENGTH, config.SIDE_DIVISIONS
        )
        field = VelocityField(config.a, config.b)
        solver = RungeKutta(field, config.BUTCHER_TABLE)
        cls.motion = Simulation(cls.square, solver, 0, 1, 100)

    def test_one_path_per_point_on_common_grid(self):
        self.assertEqual(len(self.motion.paths), 81)
        for start, path in self.motion.paths.items():
            self.assertEqual(start, path.start)
            self.assertEqual(len(path.samples), 101)
            for i, (t, _) in enumerate(path.samples):
                self.assertAlmostEqual(t, i / 100)

    def test_all_positions_match_exact_solution(self):
        for start, path in self.motion.paths.items():
            for t, point in path.samples:
                x1 = start.x1 * exp(-t**2 / 2)
                x2 = start.x2 * exp(sin(2 * t) / 2)
                self.assertLess(hypot(point.x1 - x1, point.x2 - x2), 1e-6)
                self.assertLess(point.x1, 0)
                self.assertLess(point.x2, 0)

    def test_snapshots_preserve_order_and_shape(self):
        for t in (0, *config.SNAPSHOT_TIMES):
            boundary = self.motion.boundary_at(t)
            interior = self.motion.interior_at(t)
            self.assertEqual(len(boundary), 32)
            self.assertEqual(len(interior), 49)
            self.assertEqual(len(set(boundary + interior)), 81)
            corners = [self.motion.paths[p].position_at(t) for p in self.square.vertices]
            self.assertEqual(boundary[::8], corners)
            a, b, c, d = corners
            self.assertEqual(a.x2, b.x2)
            self.assertEqual(b.x1, c.x1)
            self.assertEqual(c.x2, d.x2)
            self.assertEqual(d.x1, a.x1)
            for point in interior:
                self.assertTrue(a.x1 < point.x1 < b.x1)
                self.assertTrue(d.x2 < point.x2 < a.x2)

    def test_dimensions_and_area(self):
        for t in (0, *config.SNAPSHOT_TIMES):
            width, height = self.motion.size_at(t)
            self.assertAlmostEqual(width, 4 * exp(-t**2 / 2), delta=1e-6)
            self.assertAlmostEqual(height, 4 * exp(sin(2 * t) / 2), delta=1e-6)
            area = 16 * exp((sin(2 * t) - t**2) / 2)
            self.assertAlmostEqual(width * height, area, delta=1e-6)

    def test_lookup_allows_rounding_but_not_missing_times(self):
        path = self.motion.paths[self.square.center]
        self.assertEqual(path.position_at(0.1 + 0.2), path.position_at(0.3))
        for t in (-0.01, 0.005, 1.01):
            with self.subTest(t=t), self.assertRaises(ValueError):
                self.motion.boundary_at(t)
