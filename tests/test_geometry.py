"""Проверки геометрических объектов."""

import unittest
from dataclasses import FrozenInstanceError

from models.point import Point


class PointTests(unittest.TestCase):
    def test_coordinates(self):
        point = Point(-6, -3)
        self.assertEqual(point.x1, -6)
        self.assertEqual(point.x2, -3)

    def test_position_cannot_be_overwritten(self):
        point = Point(-6, -3)
        with self.assertRaises(FrozenInstanceError):
            point.x1 = -5
