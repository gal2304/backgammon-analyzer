from __future__ import annotations
from .coordinates_mapper import CoordinatesMapper
from gym_backgammon.envs.backgammon import WHITE, BLACK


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

    def to_gym_state(self) -> tuple[list, list[int], list[int]]:
        """
        Converts our board_list (indices 1-24, positive=white, negative=black)
        into the three structures gym_backgammon needs to run legal move generation.
        Returns (board, bar, off) ready to be set directly on a Game instance.
        """
        gym_board = [(0, None)] * 24
        white_total = 0
        black_total = 0

        for i in range(1, 25):
            value = self.board_list[i]
            if value > 0:
                gym_board[i - 1] = (value, WHITE)
                white_total += value
            elif value < 0:
                gym_board[i - 1] = (abs(value), BLACK)
                black_total += abs(value)

        white_bar = self.board_list[0]
        black_bar = self.board_list[25]

        off = [max(0, 15 - white_total - white_bar),
               max(0, 15 - black_total - black_bar)]

        return gym_board, [white_bar, black_bar], off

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
