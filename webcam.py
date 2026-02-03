from PIL import Image
import cv2
import torch
import math
import function.utils_rotate as utils_rotate
from IPython.display import display
import os
import time
import argparse
import function.helper as helper
import logging
import requests
import threading

SPRING_BOOT_URL = "http://localhost:8088/parking-lot-service/order/user-check-out"

logging.basicConfig(
    filename="output.log",
    level=logging.INFO,
    format="%(asctime)s - %(message)s"
)

# Load model
yolo_LP_detect = torch.hub.load('yolov5', 'custom', path='model/LP_detector_nano_61.pt', force_reload=True, source='local')
yolo_license_plate = torch.hub.load('yolov5', 'custom', path='model/LP_ocr_nano_62.pt', force_reload=True, source='local')
yolo_license_plate.conf = 0.60

prev_frame_time = 0
new_frame_time = 0
sent_cache = {}
CACHE_TTL = 5
# ================= Thread đọc frame RTSP =================
class RTSPVideoStream:
    def __init__(self, url):
        self.cap = cv2.VideoCapture(url)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # giảm buffer
        self.frame = None
        self.stopped = False
        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True
        self.cap.release()

# Khởi tạo luồng đọc RTSP
url = "rtsp://thanhlam0822:chuthanhlam@192.168.1.110:554/stream2"
vs = RTSPVideoStream(0)

# ================= Loop xử lý frame =================
while True:
    frame = vs.read()
    if frame is None:
        continue  # nếu chưa có frame, bỏ qua

    plates = yolo_LP_detect(frame, size=640)
    list_plates = plates.pandas().xyxy[0].values.tolist()
    list_read_plates = set()

    for plate in list_plates:
        flag = 0
        x = int(plate[0])  # xmin
        y = int(plate[1])  # ymin
        w = int(plate[2] - plate[0])  # xmax - xmin
        h = int(plate[3] - plate[1])  # ymax - ymin
        crop_img = frame[y:y + h, x:x + w]
        cv2.rectangle(frame, (int(plate[0]), int(plate[1])), (int(plate[2]), int(plate[3])), color=(0, 0, 225), thickness=2)

        lp = ""
        for cc in range(0, 2):
            for ct in range(0, 2):
                lp = helper.read_plate(yolo_license_plate, utils_rotate.deskew(crop_img, cc, ct))
                if lp != "unknown":
                    lp = lp.replace("-", "").replace(".", "")
                    now = time.time()
                    if lp not in sent_cache or (now - sent_cache[lp]) > CACHE_TTL:
                        payload = {"plate": lp}
                        try:
                            requests.post(SPRING_BOOT_URL, json=payload, timeout=5)
                            sent_cache[lp] = now
                        except:
                            logging.warning(f"Failed to send plate {lp} to server.")
                    list_read_plates.add(lp)
                    cv2.putText(frame, lp, (int(plate[0]), int(plate[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)
                    flag = 1
                    break
            if flag == 1:
                break

    # Tính FPS
    new_frame_time = time.time()
    fps = 1 / (new_frame_time - prev_frame_time)
    prev_frame_time = new_frame_time
    fps = int(fps)
    cv2.putText(frame, str(fps), (7, 70), cv2.FONT_HERSHEY_SIMPLEX, 3, (100, 255, 0), 3, cv2.LINE_AA)

    cv2.imshow('frame', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Giải phóng tài nguyên
vs.stop()
cv2.destroyAllWindows()
