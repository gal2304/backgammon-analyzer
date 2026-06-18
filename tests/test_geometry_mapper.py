import unittest
from core import CoordinatesMapper


class TestGeometryMapper(unittest.TestCase):
    def setUp(self) -> None:
        # min_x=100, max_x=700, y_center=500
        self.mock_left_board = (400, 500, 600, 400)
        # min_x=800, max_x=1400, y_center=500
        self.mock_right_board = (1100, 500, 600, 400)
        self.mapper = CoordinatesMapper(
            self.mock_left_board, self.mock_right_board)

    def test_top_left_quarter(self) -> None:
        result = self.mapper.get_board_index(x_center=150, y_center=150)
        self.assertEqual(result, 13)

    def test_bottom_left_quarter(self) -> None:
        result = self.mapper.get_board_index(x_center=650, y_center=700)
        self.assertEqual(result, 7)

    def test_top_right_quarter(self) -> None:
        result = self.mapper.get_board_index(x_center=850, y_center=150)
        self.assertEqual(result, 19)

    def test_bottom_right_quarter(self) -> None:
        result = self.mapper.get_board_index(x_center=1350, y_center=700)
        self.assertEqual(result, 1)

    def test_bar_mapping(self) -> None:
        result = self.mapper.get_board_index(x_center=750, y_center=500)
        self.assertEqual(result, "Bar")


if __name__ == '__main__':
    unittest.main()
