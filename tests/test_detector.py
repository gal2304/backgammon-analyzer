import sys
import os
from detectors import BoardDetector

VALID_LABELS = {"checker", "white_checker", "half_board", "bar"}
MODEL_PATH = os.path.join(os.path.dirname(
    __file__), "..", "models", "yolo_backgammon_v1.pt")


def run_detector_test(image_path: str) -> None:
    print("============================================")
    print(" STARTING BOARD DETECTOR INTEGRATION TEST")
    print("============================================\n")

    try:
        print("Step 1: Loading BoardDetector...")
        detector = BoardDetector(MODEL_PATH)
        print("  Detector loaded\n")

        print(f"Step 2: Running detection on {image_path}...")
        detections = detector.detect(image_path)
        print(f"  Found {len(detections)} detections\n")

        print("Detections:")
        for x, y, w, h, label in detections:
            print(
                f"  label={label:<15}  x={x:.3f}  y={y:.3f}  w={w:.3f}  h={h:.3f}")

        assert len(
            detections) > 0, "No detections found — model may not have loaded correctly or confidence threshold too high"
        for x, y, w, h, label in detections:
            assert label in VALID_LABELS, f"Unexpected label: {label}"
            assert 0.0 <= x <= 1.0, f"x_center out of normalized range: {x}"
            assert 0.0 <= y <= 1.0, f"y_center out of normalized range: {y}"
            assert 0.0 <= w <= 1.0, f"width out of normalized range: {w}"
            assert 0.0 <= h <= 1.0, f"height out of normalized range: {h}"

        print("\nTEST RESULT: SUCCESS")

    except Exception as e:
        print(f"\nTEST RESULT: FAILED")
        print(f"  {type(e).__name__}: {e}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tests/test_detector.py <path_to_board_image>")
        sys.exit(1)
    run_detector_test(sys.argv[1])
