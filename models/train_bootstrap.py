"""
Bootstrap TD-Gammon training.

Runs NUM_EPISODES self-play games and saves the resulting weights to
models/td_gammon_weights.pt in the state_dict format BackgammonEngine expects.

Usage:
    python -u models/train_bootstrap.py

Expected outcome (198-80-1 network with epsilon-greedy exploration):
    100k episodes  vs_prev: N/A       (first checkpoint, no baseline yet)
    200k episodes  vs_prev: ~55-65%   (model is improving over previous)
    500k episodes  vs_prev: ~52-58%   (improvements shrink as model converges)
"""

import os
import copy
import random
import torch
import torch.nn as nn
from gym_backgammon.envs.backgammon import Backgammon as Game, WHITE, BLACK

NUM_EPISODES  = 500_000
LEARNING_RATE = 0.1
EVAL_EVERY    = 100_000    # 5 checkpoints total over the full run
EVAL_GAMES    = 100        # games played vs previous checkpoint (primary metric)
EPSILON       = 0.10       # exploration rate: 10% of moves are random during training
HIDDEN_NODES  = 80         # must match engines/neural_net_engine.py
SAVE_PATH     = os.path.join(os.path.dirname(__file__), "td_gammon_weights.pt")
CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")


# ── Network (must stay identical to engines/neural_net_engine.py) ─────────────

class TDGammonNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(198, HIDDEN_NODES),
            nn.Sigmoid(),
            nn.Linear(HIDDEN_NODES, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.classifier(x)


# ── Dice helpers ──────────────────────────────────────────────────────────────

def get_dice(player):
    """Roll two dice, negate for WHITE (White moves toward lower board indices)."""
    d1, d2 = random.randint(1, 6), random.randint(1, 6)
    return (-d1, -d2) if player == WHITE else (d1, d2)


def opening_roll():
    """Keep rolling until the two dice differ; higher die goes first."""
    while True:
        d1, d2 = random.randint(1, 6), random.randint(1, 6)
        if d1 != d2:
            return (WHITE, (-d1, -d2)) if d1 > d2 else (BLACK, (d1, d2))


# ── Move selection ────────────────────────────────────────────────────────────

def greedy_move(model, game, player, roll, epsilon=0.0):
    """Pick the move that optimises White's predicted win probability."""
    plays = game.get_valid_plays(player, roll)
    if not plays:
        return None
    if epsilon > 0 and random.random() < epsilon:
        return random.choice(list(plays))  # explore: pick a random legal move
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


def random_move(game, player, roll):
    plays = list(game.get_valid_plays(player, roll))
    return random.choice(plays) if plays else None


# ── Checkpoint saving ─────────────────────────────────────────────────────────

def save_checkpoint(model, episode):
    """Saves a numbered checkpoint to models/checkpoints/ for the Elo tournament."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    path = os.path.join(CHECKPOINT_DIR, f"ep_{episode:07d}.pt")
    torch.save(model.state_dict(), path)


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(model, prev_model=None, n_games=EVAL_GAMES):
    """
    Primary metric: win rate vs previous checkpoint (current model as WHITE,
    previous model as BLACK). Stays meaningful throughout all 500k episodes.
    Secondary metric: win rate vs random (sanity check — confirms training
    hasn't collapsed).
    """
    # Win rate vs random (sanity check — confirms training hasn't collapsed)
    random_wins = 0
    for _ in range(50):
        game = Game()
        player, roll = opening_roll()
        for _ in range(10_000):
            move = greedy_move(model, game, player, roll) if player == WHITE \
                else random_move(game, player, roll)
            if move:
                game.execute_play(player, move)
            if game.get_winner() is not None:
                random_wins += game.get_winner() == WHITE
                break
            player = game.get_opponent(player)
            roll   = get_dice(player)

    # Win rate vs previous checkpoint (primary metric — measures real improvement)
    vs_prev = None
    if prev_model is not None:
        prev_wins = 0
        for _ in range(n_games):
            game = Game()
            player, roll = opening_roll()
            for _ in range(10_000):
                # Current model plays WHITE, previous model plays BLACK
                if player == WHITE:
                    move = greedy_move(model, game, player, roll)
                else:
                    move = greedy_move(prev_model, game, player, roll)
                if move:
                    game.execute_play(player, move)
                if game.get_winner() is not None:
                    prev_wins += game.get_winner() == WHITE
                    break
                player = game.get_opponent(player)
                roll   = get_dice(player)
        vs_prev = prev_wins / n_games

    return {"vs_random": random_wins / 50, "vs_prev": vs_prev}


# ── Training loop (TD-0 self-play) ────────────────────────────────────────────

def train():
    model     = TDGammonNet()
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    print(f"Training {NUM_EPISODES:,} self-play episodes → {SAVE_PATH}\n")

    prev_model = None  # tracks the model from the previous checkpoint

    for episode in range(1, NUM_EPISODES + 1):
        game   = Game()
        player, roll = opening_roll()

        for _ in range(10_000):  # safety cap on game length
            # Value of the current state — keep the graph so we can backprop.
            p_t = model(torch.FloatTensor(game.get_board_features(player)))

            move = greedy_move(model, game, player, roll, epsilon=EPSILON)
            if move:
                game.execute_play(player, move)

            winner = game.get_winner()
            if winner is not None:
                # Terminal: use the actual outcome as the TD target.
                z = torch.FloatTensor([1.0 if winner == WHITE else 0.0])
                optimizer.zero_grad()
                criterion(p_t, z).backward()
                optimizer.step()
                break

            player = game.get_opponent(player)
            roll   = get_dice(player)

            # Bootstrap: target is the model's own next-state prediction (detached).
            with torch.no_grad():
                p_next = model(torch.FloatTensor(
                    game.get_board_features(player)))

            optimizer.zero_grad()
            criterion(p_t, p_next).backward()
            optimizer.step()

        if episode % EVAL_EVERY == 0:
            results  = evaluate(model, prev_model)
            prev_str = f"{results['vs_prev'] * 100:.1f}%" if results["vs_prev"] is not None else "N/A    "
            print(
                f"Episode {episode:>7,}  →  vs_prev: {prev_str}    vs_random: {results['vs_random'] * 100:.1f}%")
            prev_model = copy.deepcopy(model)  # save current as baseline for next eval
            save_checkpoint(model, episode)
            torch.save(model.state_dict(), SAVE_PATH)

    torch.save(model.state_dict(), SAVE_PATH)
    print(f"\nDone. Weights saved to {SAVE_PATH}")


if __name__ == "__main__":
    train()
