"""Проверки поля скоростей для варианта 13."""

import unittest
from math import pi

import numpy as np

import config
from operations.velocity_field import VelocityField


class VelocityFieldTests(unittest.TestCase):
    def setUp(self):
        self.field = VelocityField(config.a, config.b)

    def test_initial_velocity_at_center(self):
        velocity = self.field.velocity(0, config.CENTER)
        np.testing.assert_allclose(velocity, [0, -5])

    def test_vertical_velocity_changes_sign(self):
        before = self.field.velocity(0.6, (-4, -5))
        at_turn = self.field.velocity(pi / 4, (-4, -5))
        after = self.field.velocity(1, (-4, -5))
        self.assertLess(before[1], 0)
        self.assertAlmostEqual(at_turn[1], 0)
        self.assertGreater(after[1], 0)

    def test_both_components_at_nonzero_time(self):
        velocity = self.field.velocity(pi / 6, (-6, -3))
        np.testing.assert_allclose(velocity, [pi, -1.5])

    def test_grid_matches_individual_positions(self):
        x1, x2 = np.meshgrid([-6, -2], [-3, -7])
        velocities = self.field.velocity(0.2, (x1, x2))
        for i, j in np.ndindex(x1.shape):
            expected = self.field.velocity(0.2, (x1[i, j], x2[i, j]))
            np.testing.assert_allclose(velocities[:, i, j], expected)
