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

    def get_checker(self, index):
        if 0 <= index <= 25:
            return self.board_list[index]
        else:
            raise IndexError("Index must be between 0 and 25 inclusive.")

    @staticmethod
    def build_board(detections, mapper):
        board = BackgammonBoard()
        for x_center, y_center, label in detections:
            if label not in ["WHITE_CHECKER", "BLACK_CHECKER", "WHITE_BAR_CHECKER", "BLACK_BAR_CHECKER"]:
                continue
            index = mapper.get_board_index(x_center, y_center)
            if label in ["WHITE_CHECKER", "WHITE_BAR_CHECKER"]:
                color_value = 1
            else:
                color_value = -1
            if label == "WHITE_BAR_CHECKER":
                index = 0
            elif label == "BLACK_BAR_CHECKER":
                index = 25
            current_value = board.get_checker(index)
            new_value = current_value + color_value
            board.set_checker(index, new_value)
        return board
