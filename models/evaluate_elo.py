"""
Post-training Elo tournament.

Loads all checkpoint files from models/checkpoints/, runs a round-robin
(50 games per pair), and prints a ranked Elo leaderboard.

Usage (after train_bootstrap.py has finished):
    python models/evaluate_elo.py

Expected output:
    Elo Tournament — 5 checkpoints, 50 games per pair
    ================================================
    Rank  Checkpoint     Elo
       1  ep_0500000    1721
       2  ep_0400000    1668
       3  ep_0300000    1612
       4  ep_0200000    1543
       5  ep_0100000    1456
"""

import os
import glob
import random
import torch
import torch.nn as nn

CHECKPOINT_DIR   = os.path.join(os.path.dirname(__file__), "checkpoints")
GAMES_PER_PAIR   = 50    # half played as White, half as Black
K                = 32    # Elo update factor
INITIAL_ELO      = 1500
HIDDEN_NODES     = 80    # must match train_bootstrap.py

from gym_backgammon.envs.backgammon import Backgammon as Game, WHITE, BLACK


# ── Network (must match train_bootstrap.py and neural_net_engine.py) ─────────

class TDGammonNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(198, HIDDEN_NODES),
            nn.Sigmoid(),
            nn.Linear(HIDDEN_NODES, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


# ── Game helpers ──────────────────────────────────────────────────────────────

def get_dice(player: int) -> tuple[int, int]:
    d1, d2 = random.randint(1, 6), random.randint(1, 6)
    return (-d1, -d2) if player == WHITE else (d1, d2)


def opening_roll() -> tuple[int, tuple[int, int]]:
    while True:
        d1, d2 = random.randint(1, 6), random.randint(1, 6)
        if d1 != d2:
            return (WHITE, (-d1, -d2)) if d1 > d2 else (BLACK, (d1, d2))


def greedy_move(model: TDGammonNet, game: Game, player: int, roll: tuple[int, int]) -> tuple | None:
    plays = game.get_valid_plays(player, roll)
    if not plays:
        return None
    best, best_score = None, -float('inf') if player == WHITE else float('inf')
    with torch.no_grad():
        for play in plays:
            saved = game.save_state()
            game.execute_play(player, play)
            score = model(torch.FloatTensor(
                game.get_board_features(player))).item()
            game.restore_state(saved)
            if (player == WHITE and score > best_score) or \
               (player == BLACK and score < best_score):
                best_score, best = score, play
    return best


# ── Elo helpers ───────────────────────────────────────────────────────────────

def expected(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def update_elo(ratings: dict[str, float], name_a: str, name_b: str, score_a: float) -> None:
    """Update ratings in-place after a single game. score_a=1 if A won, 0 if B won."""
    e_a = expected(ratings[name_a], ratings[name_b])
    e_b = 1.0 - e_a
    ratings[name_a] += K * (score_a - e_a)
    ratings[name_b] += K * ((1 - score_a) - e_b)


# ── Tournament ────────────────────────────────────────────────────────────────

def play_game(white_model: TDGammonNet, black_model: TDGammonNet) -> int:
    """Returns WHITE if white_model won, else BLACK."""
    game = Game()
    player, roll = opening_roll()
    for _ in range(10_000):
        model = white_model if player == WHITE else black_model
        move  = greedy_move(model, game, player, roll)
        if move:
            game.execute_play(player, move)
        winner = game.get_winner()
        if winner is not None:
            return winner
        player = game.get_opponent(player)
        roll   = get_dice(player)
    return WHITE  # fallback for runaway games (extremely rare)


def run_tournament() -> None:
    # Load all checkpoints in sorted order
    paths = sorted(glob.glob(os.path.join(CHECKPOINT_DIR, "ep_*.pt")))
    if len(paths) < 2:
        print("Not enough checkpoints found. Run train_bootstrap.py first.")
        return

    # Load models
    models = {}
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        net  = TDGammonNet()
        net.load_state_dict(torch.load(path, weights_only=True))
        net.eval()
        models[name] = net

    names   = list(models.keys())
    ratings = {name: float(INITIAL_ELO) for name in names}

    n_pairs = len(names) * (len(names) - 1) // 2
    print(f"\nElo Tournament — {len(names)} checkpoints, {GAMES_PER_PAIR} games per pair")
    print("=" * 48)
    print(f"Running {n_pairs} pairs × {GAMES_PER_PAIR} games = {n_pairs * GAMES_PER_PAIR} total games ...\n")

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            half = GAMES_PER_PAIR // 2

            # First half: A=White, B=Black
            for _ in range(half):
                winner = play_game(models[a], models[b])
                update_elo(ratings, a, b, 1.0 if winner == WHITE else 0.0)

            # Second half: B=White, A=Black
            for _ in range(half):
                winner = play_game(models[b], models[a])
                update_elo(ratings, b, a, 1.0 if winner == WHITE else 0.0)

            print(f"  {a} vs {b} — done")

    # Print leaderboard
    ranked = sorted(ratings.items(), key=lambda x: x[1], reverse=True)
    print("\nElo Tournament — Final Leaderboard")
    print("=" * 48)
    print(f"{'Rank':>4}  {'Checkpoint':<14}  {'Elo':>6}")
    for rank, (name, elo) in enumerate(ranked, 1):
        print(f"{rank:>4}  {name:<14}  {int(elo):>6}")


if __name__ == "__main__":
    run_tournament()
