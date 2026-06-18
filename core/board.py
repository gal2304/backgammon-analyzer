from __future__ import annotations
from .coordinates_mapper import CoordinatesMapper


class BackgammonBoard:
    def __init__(self) -> None:
        # idx 0 = white in bar. idx 1 - 24 squares in board, idx 25 = black in bar
        self.board_list = [0] * 26

    def set_checker(self, index: int, count: int) -> None:
        # update the the checker amount in a specific index
        if 0 <= index <= 25:
            self.board_list[index] = count

    def to_gnubg_string(self) -> str:
        board_string = ""
        for pose in self.board_list:
            board_string += str(pose) + " "
        return board_string

    def get_checker(self, index: int) -> int:
        if 0 <= index <= 25:
            return self.board_list[index]
        else:
            raise IndexError("Index must be between 0 and 25 inclusive.")

    @staticmethod
    def build_board(detections: list[tuple[float, float, float, float, str]], mapper: CoordinatesMapper) -> BackgammonBoard:
        board = BackgammonBoard()
        for x_center, y_center, _, _, label in detections:
            if label not in ["checker", "white_checker"]:
                continue
            color_value = 1 if label == "white_checker" else -1
            index = mapper.get_board_index(x_center, y_center)
            if index == "Bar":
                index = 0 if label == "white_checker" else 25
            current_value = board.get_checker(index)
            board.set_checker(index, current_value + color_value)
        return board
