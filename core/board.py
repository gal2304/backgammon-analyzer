class BackgammonBoard:
    def __init__(self):
        # idx 0 = white in bar. idx 1 - 24 squares in board, idx 25 = black in bar
        self.board_list = [0] * 26

    def set_checker(self, index, count):
        # update the the checker amount in a specific index
        if 0 <= index <= 25:
            self.board_list[index] = count

    def to_gnubg_string(self) -> str:
        board_string = ""
        for pose in self.board_list:
            board_string += str(pose) + " "
        return board_string

    def get_board_state(self) -> list:
        return list(self.board_list)
