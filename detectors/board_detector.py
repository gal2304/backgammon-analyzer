import sys
import os
import torch
from PIL import Image
import yolov5 as _yv5

# resolve the installed yolov5 package directory so torch.hub can load the model architecture
_YOLOV5_PATH = os.path.dirname(_yv5.__file__)
sys.path.insert(0, _YOLOV5_PATH)

# yolov5's hubconf.py calls torch.load internally without weights_only=False, which
# breaks on PyTorch 2.6+ — patch torch.load to default weights_only=False before hub loads
_real_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _real_torch_load(*args, **kwargs)
torch.load = _patched_torch_load


class BoardDetector:
    def __init__(self, model_path: str) -> None:
        self.model = torch.hub.load(
            _YOLOV5_PATH,
            'custom',
            path=model_path,
            source='local',
            verbose=False
        )
        self.model.conf = 0.25

    def detect(self, image_path: str) -> list[tuple[float, float, float, float, str]]:
        # open with PIL first to avoid cv2 read failures on JPEG/HEIC files
        img = Image.open(image_path).convert('RGB')
        results = self.model(img)
        normalized_detections = []
        for *xywh, conf, cls in results.xywhn[0].tolist():
            # xywhn gives coordinates already normalized 0-1 (n = normalized)
            x_center, y_center, width, height = xywh
            label = self.model.names[int(cls)]
            normalized_detections.append((x_center, y_center, width, height, label))
        return normalized_detections
