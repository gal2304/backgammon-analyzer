import os
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from PIL import Image

from detectors import BoardDetector
from core import CoordinatesMapper, BackgammonBoard
from engines import BackgammonEngine
from gym_backgammon.envs.backgammon import WHITE, BLACK

# root of the server is thie current file
app = Flask(__name__, template_folder='templates',
            static_folder='static')

UPLOAD_FOLDER = 'uploads'  # define local directory
MODEL_PATH = os.path.join(os.path.dirname(
    __file__), "models", "yolo_backgammon_v5.pt")
# crete the directory if it does not exist on the disk
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# upload path into the flask global config
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

detector = BoardDetector(MODEL_PATH)
engine = BackgammonEngine()


def format_move(best_move: tuple[tuple[int, int], ...] | None) -> list[str]:
    """
    Formats the raw move sequence tuple from the gym environment into readable UI strings.
    """
    if best_move is None:
        return ["No legal moves available"]
    result = []
    for frm, to in best_move:
        frm_str = "Bar" if frm == "bar" else str(frm + 1)
        to_str = "Off" if to == "off" else str(to + 1)
        result.append(f"Move checker from {frm_str} to {to_str}")
    return result


@app.route('/')
def home() -> str:
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """
    POST endpoint that receives the board image, current turn, and dice values,
    runs the full computer vision pipeline, and returns the optimal TD-Gammon move.
    """
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file part in the request"}), 400
        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No selected file"}), 400

        player_turn = request.form.get('player_turn', 'white')
        dice_roll1 = int(request.form.get('dice_roll1', '1'))
        dice_roll2 = int(request.form.get('dice_roll2', '1'))
        player = WHITE if player_turn == 'white' else BLACK

        # Sanitize filename and save the uploaded image to the server disk
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        detections = detector.detect(file_path)
        mapper = CoordinatesMapper.from_detections(detections)
        board = BackgammonBoard.build_board(detections, mapper)

        engine.set_board_state(board)
        best_move, score = engine.predict_best_move(
            player, (dice_roll1, dice_roll2))

        return jsonify({
            "best_move": format_move(best_move),
            "win_probability": round(score * 100, 1),
        }), 200

    except Exception as e:
        import traceback
        traceback.print_exc()
        app.logger.error(f"Error processing upload: {str(e)}")
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
