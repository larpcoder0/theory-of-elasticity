"""Проверки геометрических объектов."""

import unittest
from dataclasses import FrozenInstanceError

import config
from models.body import Body
from models.point import Point
from models.square import Square


class PointTests(unittest.TestCase):
    def test_coordinates(self):
        point = Point(-6, -3)
        self.assertEqual(point.x1, -6)
        self.assertEqual(point.x2, -3)

    def test_position_cannot_be_overwritten(self):
        point = Point(-6, -3)
        with self.assertRaises(FrozenInstanceError):
            point.x1 = -5


class SquareTests(unittest.TestCase):
    def setUp(self):
        self.square = Square(
            Point(*config.CENTER), config.SIDE_LENGTH, config.SIDE_DIVISIONS
        )

    def test_body_requires_concrete_shape(self):
        with self.assertRaises(TypeError):
            Body(Point(-4, -5))

    def test_vertices_for_variant_13(self):
        self.assertEqual(
            self.square.vertices,
            (Point(-6, -3), Point(-2, -3), Point(-2, -7), Point(-6, -7)),
        )

    def test_boundary_order_and_spacing(self):
        boundary = self.square.boundary_points()
        self.assertEqual(len(boundary), 32)
        self.assertEqual(tuple(boundary[::8]), self.square.vertices)
        for first, second in zip(boundary, boundary[1:] + boundary[:1]):
            distance = abs(first.x1 - second.x1) + abs(first.x2 - second.x2)
            self.assertEqual(distance, 0.5)

    def test_complete_grid_without_duplicates(self):
        points = self.square.boundary_points() + self.square.interior_points()
        expected = {
            Point(-6 + i / 2, -7 + j / 2) for i in range(9) for j in range(9)
        }
        self.assertEqual(len(points), 81)
        self.assertEqual(set(points), expected)

    def test_one_division_gives_only_corners(self):
        square = Square(Point(3, 5), 2, 1)
        self.assertEqual(tuple(square.boundary_points()), square.vertices)
        self.assertEqual(square.interior_points(), [])

    def test_touching_or_crossing_either_axis(self):
        for center in (Point(-2, -5), Point(-4, 2), Point(1, 4), Point(-5, 0)):
            with self.subTest(center=center), self.assertRaises(ValueError):
                Square(center, 4, 8)

    def test_invalid_dimensions(self):
        for length, divisions in ((0, 8), (-4, 8), (4, 0), (4, 1.5)):
            with self.subTest(length=length, divisions=divisions):
                with self.assertRaises(ValueError):
                    Square(Point(-4, -5), length, divisions)
