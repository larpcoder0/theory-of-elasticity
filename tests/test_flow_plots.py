"""Проверки области, координат и масштаба графиков поля."""

import unittest

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from models.point import Point
from models.square import Square
from operations.flow_plots import FlowPlots
from operations.runge_kutta import RungeKutta
from operations.simulation import Simulation
from operations.velocity_field import VelocityField
from operations.visualization import motion_limits


class FlowPlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.square = Square(
            Point(*config.CENTER), config.SIDE_LENGTH, config.SIDE_DIVISIONS
        )
        cls.field = VelocityField(config.a, config.b)
        solver = RungeKutta(cls.field, config.BUTCHER_TABLE)
        cls.motion = Simulation(cls.square, solver, 0, 1, 100)
        cls.plots = FlowPlots(cls.field, cls.motion)

    def test_vectors_and_scale(self):
        fig = self.plots.velocity_fields(config.SNAPSHOT_TIMES)
        self.addCleanup(plt.close, fig)
        self.assertEqual(len(fig.axes), 3)
        scales = []
        for ax, t in zip(fig.axes, config.SNAPSHOT_TIMES):
            arrows = ax.collections[0]
            np.testing.assert_allclose(arrows.U, -t * arrows.X)
            np.testing.assert_allclose(arrows.V, np.cos(2 * t) * arrows.Y)
            self.assertEqual(arrows.angles, "xy")
            self.assertEqual(arrows.scale_units, "xy")
            scales.append(arrows.scale)
        self.assertEqual(len(set(scales)), 1)

    def test_common_domain_and_moving_boundary(self):
        fig = self.plots.velocity_fields(config.SNAPSHOT_TIMES)
        self.addCleanup(plt.close, fig)
        for ax, t in zip(fig.axes, config.SNAPSHOT_TIMES):
            self.assertEqual((ax.get_xlim(), ax.get_ylim()), motion_limits(self.motion))
            self.assertEqual(ax.get_aspect(), 1)
            border = self.motion.boundary_at(t)
            expected = [(p.x1, p.x2) for p in border + [border[0]]]
            np.testing.assert_allclose(ax.lines[0].get_xydata(), expected)

    def test_pair_has_same_limits_scale_and_contour(self):
        for time in config.SNAPSHOT_TIMES:
            fig = self.plots.pair(time)
            self.addCleanup(plt.close, fig)
            left, right = fig.axes
            for ax in fig.axes:
                self.assertEqual((ax.get_xlim(), ax.get_ylim()), motion_limits(self.motion))
                self.assertEqual(ax.get_aspect(), 1)
            self.assertGreater(len(right.lines), 1)
            np.testing.assert_allclose(left.lines[0].get_xydata(), right.lines[-1].get_xydata())

    def test_comparison_uses_same_particle_and_time(self):
        path = self.motion.paths[Point(*config.CENTER)]
        for time in config.SNAPSHOT_TIMES:
            fig = self.plots.comparison(path, time)
            self.addCleanup(plt.close, fig)
            p = path.position_at(time)
            expected = [(q.x1, q.x2) for _, q in path.samples]
            for ax in fig.axes:
                track, line = ax.lines
                np.testing.assert_allclose(track.get_xydata(), expected)
                x, y = line.get_data()
                self.assertTrue(np.any((x == p.x1) & (y == p.x2)))
                np.testing.assert_allclose(ax.collections[0].get_offsets(), [[p.x1, p.x2]])

    def test_tangent_and_separation_at_selected_time(self):
        path = self.motion.paths[Point(*config.CENTER)]
        t = 0.6
        fig = self.plots.comparison(path, t)
        self.addCleanup(plt.close, fig)
        p = path.position_at(t)
        before, after = path.position_at(0.59), path.position_at(0.61)
        slope = (after.x2 - before.x2) / (after.x1 - before.x1)
        v1, v2 = self.field.velocity(t, (p.x1, p.x2))
        self.assertAlmostEqual(slope, v2 / v1, delta=0.0002)
        x, y = fig.axes[0].lines[1].get_data()
        # Сравниваем высоты при одной абсциссе, независимо от параметра линии.
        height = np.interp(path.end.x1, x, y)
        exact = p.x2 * (path.end.x1 / p.x1) ** (-np.cos(2 * t) / t)
        self.assertAlmostEqual(height, exact, delta=0.0001)
        self.assertAlmostEqual(path.end.x2 - height, 1.78887, delta=0.0001)
