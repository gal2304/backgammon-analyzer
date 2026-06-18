from engines import BackgammonEngine
from gym_backgammon.envs.backgammon import WHITE, BLACK
import time


def run_engine_test() -> None:
    print("=============================================")
    print(" STARTING BACKGAMMON ENGINE INTEGRATION TEST")
    print("=============================================\n")

    try:
        print("Step 1: Initializing BackgammonEngine...")
        start = time.time()
        engine = BackgammonEngine()
        print(f"  Engine initialized in {time.time() - start:.2f}s\n")

        player = WHITE
        dice_roll = (4, 2)
        label = "White" if player == WHITE else "Black"
        print(f"Step 2: Simulating turn for {label} with dice {dice_roll}...")

        start = time.time()
        best_move, best_score = engine.predict_best_move(player, dice_roll)
        print(f"  Finished in {time.time() - start:.4f}s")
        print("---------------------------------------------")

        if best_move is not None:
            print("TEST RESULT: SUCCESS")
            print(f"  Best move   : {best_move}")
            print(
                f"  Win prob    : {best_score:.4f}  ({best_score * 100:.1f}% for White)")
        else:
            print("TEST RESULT: no legal moves found (player may be blocked).")

    except Exception as e:
        print("\n TEST RESULT: FAILED")
        print(f"  {type(e).__name__}: {e}")
        print("\n  Tip: run 'python train_bootstrap.py' first to generate weights.")

    print("\n=============================================")


if __name__ == "__main__":
    run_engine_test()
