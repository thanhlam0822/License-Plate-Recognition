import torch
from paddleocr import TextRecognition

class ModelRegistry:
    _yolo_detect = None
    _yolo_ocr = None
    _paddle_ocr = None

    @classmethod
    def yolo_detect(cls):
        if cls._yolo_detect is None:
            cls._yolo_detect = torch.hub.load(
                'yolov5', 'custom',
                path='model/LP_detector.pt',
                source='local',
                force_reload=False
            )
        return cls._yolo_detect

    @classmethod
    def yolo_ocr(cls):
        if cls._yolo_ocr is None:
            cls._yolo_ocr = torch.hub.load(
                'yolov5', 'custom',
                path='model/LP_ocr.pt',
                source='local',
                force_reload=False
            )
            cls._yolo_ocr.conf = 0.60
        return cls._yolo_ocr

    @classmethod
    def paddle_ocr(cls):
        if cls._paddle_ocr is None:
            cls._paddle_ocr = TextRecognition()
        return cls._paddle_ocr
