# Tên file: demo_2_enhance.py
import cv2
import torch
import numpy as np
from ultralytics import YOLO
from core_utils import TinyEnhanceCNN, LPRNet_Base, process_plate_yolo, apply_enhance, decode, correct_plate_rules, load_clean_state_dict, DEVICE

print("🚀 Khởi động M2: Có làm nét (Enhance) nhưng KHÔNG Nắn méo...")

yolo_pose = YOLO("model/yolov8_npose_finetune.pt")
yolo_line = YOLO("model/lpr_line_detect.pt")

enhance_model = TinyEnhanceCNN().to(DEVICE).eval()
enhance_model.load_state_dict(load_clean_state_dict("model/tiny_enhance_best_v2.pth"))

model_base = LPRNet_Base().to(DEVICE).eval()
model_base.load_state_dict(load_clean_state_dict("model/lprnet_smart_flatten_best.pth"))

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    plate_data = process_plate_yolo(frame, yolo_pose, yolo_line)

    for i, data in enumerate(plate_data):
        lpr_img = data['lpr_input']
        x1, y1, x2, y2 = data['coords']

        # BƯỚC CẢI TIẾN: Làm nét bằng AI
        enhanced_img = apply_enhance(enhance_model, lpr_img)

        img_tensor = enhanced_img.astype('float32') - 127.5
        img_tensor *= 0.0078125
        img_tensor = torch.from_numpy(np.transpose(img_tensor, (2, 0, 1))).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            pred = correct_plate_rules(decode(model_base(img_tensor)))

        # Hiển thị
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2) # Viền vàng cho M2
        cv2.putText(frame, pred, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        cv2.imshow(f"Ảnh đã Enhance (M2)", cv2.resize(enhanced_img, (282, 72)))

    cv2.imshow("M2 - He thong Xoa Mo", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()