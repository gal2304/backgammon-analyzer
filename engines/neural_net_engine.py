import torch
# Imports the neural network module for defining layers and activation functions
import torch.nn as nn
import os  # Imports the operating system module to handle file paths dynamically
from gym_backgammon.envs.backgammon import Backgammon as Game, WHITE, BLACK
from core.board import BackgammonBoard

HIDDEN_NODES = 80  # must match the value used in train_bootstrap.py

"""Defines a 2-layer Feedforward Neural Network using a Sequential container.
    Maps 198 board features to 80 hidden nodes, then reduces to 1 output node.
    Sigmoid activations introduce non-linearity and squash the final output
    between 0.0 and 1.0 to represent White's predicted winning probability."""


class TDGammonNet(nn.Module):
    # Defines the neural network class, inheriting from PyTorch's base nn.Module
    def __init__(self, input_slots: int = 198, hidden_nodes: int = HIDDEN_NODES, output_nodes: int = 1) -> None:
        # Calls the constructor of the parent class (nn.Module)
        super(TDGammonNet, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(198, HIDDEN_NODES),
            nn.Sigmoid(),
            nn.Linear(HIDDEN_NODES, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


class BackgammonEngine:
    def __init__(self, weights_filename: str = "td_gammon_weights.pt") -> None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        weights_path = os.path.join(base_dir, "models", weights_filename)

        self.model = TDGammonNet()

        if os.path.exists(weights_path):
            self.model.load_state_dict(
                # loading the wights file
                torch.load(weights_path, weights_only=True))
            self.model.eval()  # evaluation mode not training save storage
        else:
            raise FileNotFoundError(
                f"Weights file not found at path: {weights_path}")

        self.game = Game()

    def set_board_state(self, board: BackgammonBoard) -> None:
        """Sets the gym game state from the detected board before move generation."""
        gym_board, bar, off = board.to_gym_state()
        self.game.board = gym_board
        self.game.bar = bar
        self.game.off = off
        self.game.players_positions = self.game.get_players_positions()

    def predict(self, board_vector: list[float]) -> float:
        """Returns White's win probability (0.0 – 1.0) for a 198 element board vector."""
        with torch.no_grad():
            return self.model(torch.FloatTensor(board_vector)).item()

    def get_legal_moves(self, player: int, dice: tuple[int, int]) -> set:
        """
        player : WHITE (0) or BLACK (1)
        gym_backgammon moves White in the decreasing direction, so White's dice
        must be negated before being passed to get_valid_plays.
        """
        roll = (-dice[0], -dice[1]) if player == WHITE else (dice[0], dice[1])
        return self.game.get_valid_plays(player, roll)

    def predict_best_move(self, player: int, dice: tuple[int, int]) -> tuple[tuple | None, float]:
        """
        The returned `best_move` tuple represents the optimal move sequence:
        - Regular Move: A tuple of two pairs, e.g., ((6, 2), (8, 6)) -> moves a checker from 6 to 2, and another from 8 to 6.
        - Double Move: A tuple of four pairs, e.g., ((24, 22), (22, 20), (13, 11), (13, 11)) -> executed when rolling a double.
        - No Legal Moves: Returns `None` if the player is completely blocked or trapped on the bar.
        - Special Positions: Source/Target positions use 25 or 0 to represent entering from the Bar or bearing off checkers.
        """
        legal_moves = self.get_legal_moves(player, dice)
        if not legal_moves:
            return None, 0.0

        best_move = None
        best_score = -float('inf') if player == WHITE else float('inf')

        for move in legal_moves:
            saved = self.game.save_state()
            self.game.execute_play(player, move)
            board_vector = self.game.get_board_features(player)
            self.game.restore_state(saved)

            score = self.predict(board_vector)

            if player == WHITE and score > best_score:
                best_score = score
                best_move = move
            elif player == BLACK and score < best_score:
                best_score = score
                best_move = move

        return best_move, best_score
