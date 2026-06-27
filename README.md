# Backgammon Analyzer
An end to end computer vision and reinforcement learning system that analyzes 
a backgammon board from a phone photo and recommends the optimal move.
The pipeline runs entirely locally: a YOLOv5 object detection model identifies 
checkers and board boundaries, a coordinate mapper translates pixel positions 
to board points (1-24), and a TD-Gammon neural network evaluates all legal 
moves to return the best one with a win probability score.


## Architecture
The system is split into four layers:
  detectors/     YOLOv5 inference — loads the model, runs detection on the 
                 uploaded image, returns normalized bounding boxes per object class

  core/          Domain logic — CoordinatesMapper converts pixel coordinates to 
                 board point numbers. BackgammonBoard builds the board state from 
                 detections and converts it to gym_backgammon format

  engines/       TD-Gammon engine — wraps the gym_backgammon environment, injects 
                 the detected board state, evaluates all legal moves, and returns 
                 the best move with White win probability

  server.py      Flask server — single POST endpoint that orchestrates the full 
                 pipeline and serves the web UI

![Web UI](static/Page_Example.png)


## Neural Network
Architecture:   198 inputs -> 80 hidden nodes -> 1 output (sigmoid)
Training:       TD(0) self-play reinforcement learning, 500k episodes
Evaluation:     win rate vs previous checkpoint every 100k episodes
Weights:        models/td_gammon_weights.pt


## Object Detection
Model:          YOLOv5 custom-trained on backgammon board photos
Classes:        checker, white_checker, half_board, bar
Dataset:        90 photos not including augmentation
Confidence:     0.6 threshold

![Detection Example](static/detection_example.jpg)


## Setup
Requirements: Python 3.10+
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt


## Running the Server
python server.py
Open http://127.0.0.1:5001 in a browser or on a phone via the local network
address printed in the terminal.
Photo tips:
- Shoot from directly above, full board in frame
- Always photograph with WHITE's home board in the bottom-right corner


## Training
TD-Gammon (reinforcement learning):
  PYTHONPATH=. python models/train_bootstrap.py
  Runs 500k self-play episodes with epsilon-greedy exploration (e=0.10).
  Saves a checkpoint every 100k episodes to models/checkpoints/.
  Final weights saved to models/td_gammon_weights.pt.

YOLO (object detection):
  Training is done via Roboflow + Google Colab using a custom labeled dataset.


## License
MIT


## Running Tests
python -m pytest tests/


## Project Structure
```
backgammon_analyzer/
├── core/
│   ├── board.py                Board state representation
│   └── coordinates_mapper.py   Pixel to board point mapping
├── detectors/
│   └── board_detector.py       YOLOv5 wrapper
├── engines/
│   └── neural_net_engine.py    TD-Gammon engine
├── models/
│   ├── train_bootstrap.py      TD-Gammon training script
│   ├── td_gammon_weights.pt    Final weights
│   └── checkpoints/            Training checkpoints
├── server.py                   Flask server
├── templates/
│   └── index.html
├── static/
│   ├── css/style.css
│   └── js/app.js
└── tests/
    ├── test_detector.py
    ├── test_engine.py
    └── test_pipeline.py
```
