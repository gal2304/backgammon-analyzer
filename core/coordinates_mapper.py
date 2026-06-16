class CoordinatesMapper:
    def __init__(self, left_board, right_board):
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

    def get_board_index(self, x_center, y_center):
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

        return quarter_start + int(6 * normalized_x)
