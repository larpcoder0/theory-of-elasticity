"""Проверка точного решения, абсолютной ошибки и наблюдаемого порядка."""

import unittest
from math import exp, log2, pi

import config
from models.point import Point
from models.trajectory import Trajectory
from operations.runge_kutta import RungeKutta
from operations.velocity_field import VelocityField
from operations.verification import SolutionCheck


class SolutionCheckTests(unittest.TestCase):
    def setUp(self):
        field = VelocityField(config.a, config.b)
        self.solver = RungeKutta(field, config.BUTCHER_TABLE)
        self.center = Point(*config.CENTER)

    def test_exact_solution_at_vertical_turn(self):
        check = SolutionCheck(Trajectory(0, self.center))
        point = check.exact_position(pi / 4)
        self.assertAlmostEqual(point.x1, -4 * exp(-pi**2 / 32))
        self.assertAlmostEqual(point.x2, -5 * exp(0.5))

    def test_distance_is_euclidean(self):
        path = Trajectory(0, Point(0, 0))
        path.add(1, Point(3, 4))
        self.assertEqual(SolutionCheck(path).errors(), [0, 5])

    def test_nonzero_initial_time(self):
        path = self.solver.integrate(Point(-6, -3), 0.2, 0.6, 40)
        check = SolutionCheck(path)
        self.assertEqual(check.exact_position(0.2), path.start)
        self.assertLess(max(check.errors()), 1e-6)

    def test_center_on_main_grid(self):
        path = self.solver.integrate(self.center, 0, 1, 100)
        errors = SolutionCheck(path).errors()
        self.assertEqual(len(errors), 101)
        self.assertEqual(errors[0], 0)
        self.assertLess(max(errors), 1e-6)
        self.assertAlmostEqual(path.end.x1, -2.426122639, places=7)
        self.assertAlmostEqual(path.end.x2, -7.878098959, places=7)

    def test_third_order_convergence(self):
        maxima = []
        for steps in (100, 200, 400):
            path = self.solver.integrate(self.center, 0, 1, steps)
            maxima.append(max(SolutionCheck(path).errors()))
        for coarse, fine in zip(maxima, maxima[1:]):
            order = log2(coarse / fine)
            self.assertAlmostEqual(order, 3, delta=0.05)
