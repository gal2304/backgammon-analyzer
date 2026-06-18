import os
import copy
import random
import torch
import torch.nn as nn
from gym_backgammon.envs.backgammon import Backgammon as Game, WHITE, BLACK

NUM_EPISODES = 500_000
LEARNING_RATE = 0.05
EVAL_EVERY = 100_000
EVAL_GAMES = 100
EPSILON = 0.10       # exploration rate: 10% of moves are random during training
HIDDEN_NODES = 80
SAVE_PATH = os.path.join(os.path.dirname(__file__), "td_gammon_weights.pt")
CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")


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


def get_dice(player: int) -> tuple[int, int]:
    """Roll two dice, negate for WHITE (White moves toward lower board indices)."""
    d1, d2 = random.randint(1, 6), random.randint(1, 6)
    return (-d1, -d2) if player == WHITE else (d1, d2)


def opening_roll() -> tuple[int, tuple[int, int]]:
    """Keep rolling until the two dice differ; highest goes first."""
    while True:
        d1, d2 = random.randint(1, 6), random.randint(1, 6)
        if d1 != d2:
            return (WHITE, (-d1, -d2)) if d1 > d2 else (BLACK, (d1, d2))


def greedy_move(model: TDGammonNet, game: Game, player: int, roll: tuple[int, int], epsilon: float = 0.0) -> tuple | None:
    """Pick the move that optimises White's predicted win probability."""
    plays = game.get_valid_plays(player, roll)
    if not plays:
        return None
    if epsilon > 0 and random.random() < epsilon:
        return random.choice(list(plays))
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


def random_move(game: Game, player: int, roll: tuple[int, int]) -> tuple | None:
    plays = list(game.get_valid_plays(player, roll))
    return random.choice(plays) if plays else None


def save_checkpoint(model: TDGammonNet, episode: int) -> None:
    """Saves a numbered checkpoint to models/checkpoints/ for the Elo tournament."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    path = os.path.join(CHECKPOINT_DIR, f"ep_{episode:07d}.pt")
    torch.save(model.state_dict(), path)


def evaluate(model: TDGammonNet, prev_model: TDGammonNet | None = None, n_games: int = EVAL_GAMES) -> dict[str, float | None]:
    """
    Primary metric: win rate vs previous checkpoint (current model as WHITE,
    previous model as BLACK). 
    Secondary metric: win rate vs random (sanity check).
    """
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
            roll = get_dice(player)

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
                roll = get_dice(player)
        vs_prev = prev_wins / n_games

    return {"vs_random": random_wins / 50, "vs_prev": vs_prev}


# Training loop
def train() -> None:
    model = TDGammonNet()
    # responsible for updating the model's weights
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    # loss function for TD learning (p_t - target)^2 (Mean Squared Error)
    criterion = nn.MSELoss()

    print(f"Training {NUM_EPISODES:,} self-play episodes → {SAVE_PATH}\n")

    prev_model = None
    for episode in range(1, NUM_EPISODES + 1):
        game = Game()
        player, roll = opening_roll()

        for _ in range(10_000):
            # Value of the current state — keep the graph so we can backprop.
            p_t = model(torch.FloatTensor(game.get_board_features(player)))

            move = greedy_move(model, game, player, roll, epsilon=EPSILON)
            if move:
                game.execute_play(player, move)

            winner = game.get_winner()
            if winner is not None:
                # Terminal: use the actual outcome as the TD target.
                z = torch.FloatTensor([1.0 if winner == WHITE else 0.0])
                optimizer.zero_grad()  # zero the gradients because PyTorch accumulates them by default
                # backward() computes loss gradients for all weights via backpropagation using MSE.
                criterion(p_t, z).backward()
                # step() updates the network weights using the formula: weight = weight - (LEARNING_RATE * gradient).
                optimizer.step()
                break

            player = game.get_opponent(player)
            roll = get_dice(player)

            # Bootstrap: target is the model's own next-state prediction (detached).
            with torch.no_grad():
                p_next = model(torch.FloatTensor(
                    game.get_board_features(player)))

            optimizer.zero_grad()
            criterion(p_t, p_next).backward()
            optimizer.step()

        if episode % EVAL_EVERY == 0:
            results = evaluate(model, prev_model)
            prev_str = f"{results['vs_prev'] * 100:.1f}%" if results["vs_prev"] is not None else "N/A    "
            print(
                f"Episode {episode:>7,}  →  vs_prev: {prev_str}    vs_random: {results['vs_random'] * 100:.1f}%")
            # save current as baseline for next eval
            prev_model = copy.deepcopy(model)
            save_checkpoint(model, episode)
            torch.save(model.state_dict(), SAVE_PATH)

    torch.save(model.state_dict(), SAVE_PATH)
    print(f"\nDone. Weights saved to {SAVE_PATH}")


if __name__ == "__main__":
    train()
