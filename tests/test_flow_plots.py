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
        cls.pairs = {}
        for time in config.SNAPSHOT_TIMES:
            fig = cls.plots.pair(time)
            cls.addClassCleanup(plt.close, fig)
            cls.pairs[time] = fig

    def test_vectors_and_scale(self):
        scales = []
        for t, fig in self.pairs.items():
            arrows = fig.axes[0].collections[0]
            np.testing.assert_allclose(arrows.U, -t * arrows.X)
            np.testing.assert_allclose(arrows.V, np.cos(2 * t) * arrows.Y)
            self.assertEqual(arrows.angles, "xy")
            self.assertEqual(arrows.scale_units, "xy")
            scales.append(arrows.scale)
        self.assertEqual(len(set(scales)), 1)

    def test_moving_boundary_on_both_panels(self):
        for t, fig in self.pairs.items():
            border = self.motion.boundary_at(t)
            expected = [(p.x1, p.x2) for p in border + [border[0]]]
            for ax in fig.axes:
                np.testing.assert_allclose(ax.lines[-1].get_xydata(), expected)

    def test_three_pairs_have_common_domain_and_scale(self):
        self.assertEqual(set(self.pairs), {0.2, 0.6, 1.0})
        for fig in self.pairs.values():
            self.assertEqual(len(fig.axes), 2)
            for ax in fig.axes:
                self.assertEqual((ax.get_xlim(), ax.get_ylim()), motion_limits(self.motion))
                self.assertEqual(ax.get_aspect(), 1)
            self.assertGreater(len(fig.axes[1].lines), 1)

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
