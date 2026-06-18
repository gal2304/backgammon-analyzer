import sys
import os
from detectors import BoardDetector
from core import CoordinatesMapper, BackgammonBoard
from engines import BackgammonEngine
from gym_backgammon.envs.backgammon import WHITE

MODEL_PATH = os.path.join(os.path.dirname(
    __file__), "..", "models", "yolo_backgammon_v2.pt")


def run_pipeline_test(image_path: str, dice: tuple[int, int]) -> None:
    print(" STARTING END-TO-END PIPELINE TEST")

    try:
        print("Step 1: Detecting board objects...")
        detector = BoardDetector(MODEL_PATH)
        detections = detector.detect(image_path)
        print(f"  Found {len(detections)} detections\n")

        print("Step 2: Building coordinate mapper...")
        mapper = CoordinatesMapper.from_detections(detections)
        print(
            f"  Left board x={mapper.left_board[0]:.3f}  Right board x={mapper.right_board[0]:.3f}\n")

        print("Step 3: Building board state...")
        board = BackgammonBoard.build_board(detections, mapper)
        print(f"  Board: {board.to_gnubg_string()}\n")

        print("Step 4: Finding best move...")
        engine = BackgammonEngine()
        best_move, score = engine.predict_best_move(WHITE, dice)
        print(f"  Dice: {dice}")
        print(f"  Best move : {best_move}")
        print(f"  Win prob  : {score * 100:.1f}% for White\n")

        assert best_move is not None, "No best move returned"
        print("TEST RESULT: SUCCESS")

    except Exception as e:
        print("\nTEST RESULT: FAILED")
        print(f"  {type(e).__name__}: {e}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python tests/test_pipeline.py <image_path> <die1> <die2>")
        sys.exit(1)
    run_pipeline_test(sys.argv[1], (int(sys.argv[2]), int(sys.argv[3])))
