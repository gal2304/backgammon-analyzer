import functools
import torch
import yolov5
from PIL import Image


class BoardDetector:
    def __init__(self, model_path: str) -> None:
        # Temporarily bypass PyTorch 2.6+ security restriction (weights_only=True) to allow YOLOv5 custom architecture classes to load.
        # The try/finally block safely restores the original, secure torch.load function immediately after the model is loaded.
        original_load = torch.load
        torch.load = functools.partial(original_load, weights_only=False)
        try:
            self.model = yolov5.load(model_path)
        finally:
            torch.load = original_load
        self.model.conf = 0.25  # to prevent returning of False Positives

    def detect(self, image_path: str) -> list[tuple[float, float, float, float, str]]:
        """
        Detects all objects in the given image and returns a list of tuples containing
        the normalized x_center, y_center, width, height, and label for each detection.
        """
        results = self.model(image_path)

        img_w, img_h = Image.open(image_path).size
        # xywh returns (x_center, y_center, width, height, confidence, class_id) in pixel coords
        boxes = results.xywh[0].numpy()
        normalized_detections = []
        for x_center, y_center, width, height, _, label_id in boxes:
            label = self.model.names[int(label_id)]
            normalized_detections.append((
                x_center / img_w,
                y_center / img_h,
                width / img_w,
                height / img_h,
                label
            ))

        return normalized_detections
