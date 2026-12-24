"""Проверки, что графики воспроизводят рассчитанные положения точек."""

import unittest

import matplotlib
import numpy as np

matplotlib.use("Agg")  # Для тестов не нужны окна с графиками.
import matplotlib.pyplot as plt

import config
from models.point import Point
from models.square import Square
from operations.runge_kutta import RungeKutta
from operations.simulation import Simulation
from operations.velocity_field import VelocityField
from operations.visualization import Visualization


class MotionPlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        square = Square(Point(*config.CENTER), config.SIDE_LENGTH, config.SIDE_DIVISIONS)
        field = VelocityField(config.a, config.b)
        solver = RungeKutta(field, config.BUTCHER_TABLE)
        cls.motion = Simulation(square, solver, 0, 1, 100)
        cls.times = (0, *config.SNAPSHOT_TIMES)
        cls.tracks = Visualization.trajectories(square, cls.motion)
        cls.forms = Visualization.deformation(cls.motion)
        cls.frames = Visualization.snapshots(cls.motion, cls.times)

    @classmethod
    def tearDownClass(cls):
        for figure in (cls.tracks, cls.forms, cls.frames):
            plt.close(figure)

    def test_same_limits_and_scale(self):
        reference = self.tracks.axes[0]
        for ax in self.tracks.axes + self.frames.axes + [self.forms.axes[0]]:
            self.assertEqual(ax.get_aspect(), 1)
            self.assertEqual(ax.get_xlim(), reference.get_xlim())
            self.assertEqual(ax.get_ylim(), reference.get_ylim())

    def test_every_path_is_drawn(self):
        selected, all_paths = self.tracks.axes
        self.assertEqual(len(selected.lines), 5)
        self.assertEqual(len(all_paths.lines), 81)
        for line, path in zip(all_paths.lines, self.motion.paths.values()):
            expected = [(p.x1, p.x2) for _, p in path.samples]
            np.testing.assert_allclose(line.get_xydata(), expected)

    def test_snapshots_use_the_correct_time(self):
        self.assertEqual(len(self.frames.axes), 4)
        for ax, t in zip(self.frames.axes, self.times):
            groups = (self.motion.boundary_at(t), self.motion.interior_at(t))
            self.assertEqual(len(ax.collections), 2)
            for markers, points in zip(ax.collections, groups):
                expected = [(p.x1, p.x2) for p in points]
                np.testing.assert_allclose(markers.get_offsets(), expected)

    def test_closed_contours_and_sizes(self):
        contours, sizes = self.forms.axes
        for line, t in zip(contours.lines, (0, 1)):
            border = self.motion.boundary_at(t)
            expected = [(p.x1, p.x2) for p in border + [border[0]]]
            np.testing.assert_allclose(line.get_xydata(), expected)
        for axis, line in enumerate(sizes.lines):
            expected = [self.motion.size_at(t)[axis] for t in self.motion.times]
            np.testing.assert_allclose(line.get_ydata(), expected)
