from __future__ import annotations


class CoordinatesMapper:
    def __init__(self, left_board: tuple[float, float, float, float], right_board: tuple[float, float, float, float]) -> None:
        """ left board and right boards are lists of [x_center, y_center, width, height]"""
        self.left_board = left_board
        self.right_board = right_board

        self.left_board_width = left_board[2]
        self.left_board_min_x = left_board[0] - self.left_board_width / 2
        self.left_board_max_x = left_board[0] + self.left_board_width / 2

        self.right_board_width = right_board[2]
        self.right_board_min_x = right_board[0] - self.right_board_width / 2
        self.right_board_max_x = right_board[0] + self.right_board_width / 2

        self.x_min_bar = left_board[0] + self.left_board_width / 2
        self.x_max_bar = right_board[0] - self.right_board_width / 2

    @staticmethod
    def from_detections(detections: list[tuple[float, float, float, float, str]]) -> CoordinatesMapper:
        half_boards = []

        for x, y, w, h, label in detections:
            if label == "half_board":
                half_boards.append((x, y, w, h))

        if len(half_boards) == 0:
            raise ValueError(
                "Expected two half_board detections, but found none.")

        xs = [x for x, y, w, h in half_boards]
        if max(xs) - min(xs) < 0.15:
            # all detections on the same side — keep only one and mirror
            half_boards = [half_boards[0]]

        if len(half_boards) == 1:
            # Board is symmetric — mirror the detected side around x=0.5 to infer the missing half
            detected = half_boards[0]
            half_boards.append((1.0 - detected[0], detected[1], detected[2], detected[3]))

        # pick leftmost and rightmost to handle 3+ detections correctly
        left_board = min(half_boards, key=lambda b: b[0])
        right_board = max(half_boards, key=lambda b: b[0])

        return CoordinatesMapper(left_board, right_board)

    def get_board_index(self, x_center: float, y_center: float) -> int | str:
        # takes checker coordinates and return the square number (1-24)
        if self.x_min_bar < x_center < self.x_max_bar:
            return "Bar"

        if x_center < self.x_min_bar:
            if y_center < self.left_board[1]:  # left upper quarter
                quarter_start = 13
                normalized_x = (x_center - self.left_board_min_x) / \
                    (self.left_board_max_x - self.left_board_min_x)
            else:
                quarter_start = 7
                normalized_x = (self.left_board_max_x - x_center) / \
                    (self.left_board_max_x - self.left_board_min_x)
        else:
            if y_center < self.right_board[1]:  # right upper quarter
                quarter_start = 19
                normalized_x = (x_center - self.right_board_min_x) / \
                    (self.right_board_max_x - self.right_board_min_x)
            else:
                quarter_start = 1
                normalized_x = (self.right_board_max_x - x_center) / \
                    (self.right_board_max_x - self.right_board_min_x)

        # clamp to 0.9999 so int(6 * x) never reaches 6 and overflows past the quarter boundary
        normalized_x = max(0.0, min(0.9999, normalized_x))
        return quarter_start + int(6 * normalized_x)
