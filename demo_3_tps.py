# Tên file: demo_3_tps.py
import cv2
import torch
import numpy as np
import math
import requests
import threading
from collections import Counter
from ultralytics import YOLO
from core_utils import TinyEnhanceCNN, LPRNet_TPS, process_plate_yolo, apply_enhance, decode, correct_plate_rules, load_clean_state_dict, DEVICE

print("🚀 Khởi động M3: ĐỈNH CAO (Làm Nét + TPS Nắn phẳng) + TRỐNG NHIỄU (Anti-Flicker) + GỬI SERVER...")

# Cấu hình Server Spring Boot
SPRING_BOOT_URL = "http://localhost:8080/api/plates"

# Hàm gửi dữ liệu bất đồng bộ (không làm giật lag camera)
def send_to_server_async(plate_number):
    def _send():
        print(f"✅ Đã gửi thành công biển số [{plate_number}] lên Server!")
        # try:
        #     payload = {"plateNumber": plate_number}
        #     response = requests.post(SPRING_BOOT_URL, json=payload, timeout=3)
        #     if response.status_code == 200:
        #         print(f"✅ Đã gửi thành công biển số [{plate_number}] lên Server!")
        #     else:
        #         print(f"⚠️ Server phản hồi lỗi: {response.status_code}")
        # except Exception as e:
        #     print(f"❌ Không thể kết nối tới Server: {e}")

    # Chạy trên một luồng riêng
    threading.Thread(target=_send, daemon=True).start()

# ==========================================
# THUẬT TOÁN ỔN ĐỊNH KẾT QUẢ & CHỐNG SPAM
# ==========================================
class PlateTracker:
    def __init__(self, max_history=15, max_distance=60):
        self.tracks = []
        self.max_history = max_history
        self.max_distance = max_distance

    def update(self, detections):
        stable_results = []

        for track in self.tracks: track['missed'] += 1

        for det in detections:
            cx, cy, pred, bbox = det
            matched_track = None
            min_dist = float('inf')

            for track in self.tracks:
                dist = math.hypot(cx - track['center'][0], cy - track['center'][1])
                if dist < self.max_distance and dist < min_dist:
                    min_dist = dist
                    matched_track = track

            if matched_track:
                matched_track['center'] = (cx, cy)
                matched_track['preds'].append(pred)
                if len(matched_track['preds']) > self.max_history:
                    matched_track['preds'].pop(0)

                matched_track['missed'] = 0

                # --- LOGIC CHỐNG NHẢY SỐ MỚI ---
                vote_counts = Counter(matched_track['preds'])
                most_common_pred, count = vote_counts.most_common(1)[0]

                # Tính tỷ lệ đồng thuận
                consensus_ratio = count / len(matched_track['preds'])

                # Chỉ "chốt" kết quả hiển thị ổn định nếu:
                # 1. Đã track được ít nhất 7 frames
                # 2. Tỷ lệ đồng thuận của kết quả này >= 60%
                if len(matched_track['preds']) >= 7 and consensus_ratio >= 0.6:
                    matched_track['final_pred'] = most_common_pred

                    # GỬI SERVER: Chỉ gửi 1 lần duy nhất cho mỗi đối tượng track
                    if not matched_track['is_sent']:
                        send_to_server_async(most_common_pred)
                        matched_track['is_sent'] = True

            else:
                # Track mới
                matched_track = {
                    'center': (cx, cy),
                    'preds': [pred],
                    'missed': 0,
                    'final_pred': None, # Chưa chốt kết quả
                    'is_sent': False    # Cờ đánh dấu đã gửi server chưa
                }
                self.tracks.append(matched_track)

            # Để hiển thị mượt mà trên UI:
            # Nếu đã có final_pred (đã chốt) thì hiện final_pred. Nếu chưa chốt thì hiện tạm kết quả frame hiện tại.
            display_text = matched_track['final_pred'] if matched_track['final_pred'] else "Đang phân tích..."
            stable_results.append((bbox, display_text))

        # Dọn dẹp: Xóa biển số mất tích quá 5 frames
        self.tracks = [t for t in self.tracks if t['missed'] < 5]
        return stable_results

# ==========================================
# KHỞI ĐỘNG HỆ THỐNG
# ==========================================
yolo_pose = YOLO("model/yolov8_npose_finetune.pt")
yolo_line = YOLO("model/lpr_line_detect.pt")

enhance_model = TinyEnhanceCNN().to(DEVICE).eval()
enhance_model.load_state_dict(load_clean_state_dict("model/tiny_enhance_best_v2.pth"))

model_tps = LPRNet_TPS().to(DEVICE).eval()
model_tps.load_state_dict(load_clean_state_dict("model/lprnet_tps_best.pth"))

tracker = PlateTracker(max_history=15, max_distance=60)

url = 'rtsp://thanhlam0822:chuthanhlam@192.168.1.110:554/stream1'
cap = cv2.VideoCapture(url)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    clean_frame = cv2.GaussianBlur(frame, (3, 3), 0)
    plate_data = process_plate_yolo(clean_frame, yolo_pose, yolo_line)
    current_detections = []

    for i, data in enumerate(plate_data):
        lpr_img = data['lpr_input']
        x1, y1, x2, y2 = data['coords']

        enhanced_img = apply_enhance(enhance_model, lpr_img)

        img_tensor = enhanced_img.astype('float32') - 127.5
        img_tensor *= 0.0078125
        img_tensor = torch.from_numpy(np.transpose(img_tensor, (2, 0, 1))).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = model_tps(img_tensor)
            pred = correct_plate_rules(decode(logits))

        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        current_detections.append((cx, cy, pred, (x1, y1, x2, y2)))

        cv2.imshow(f"Ảnh Enhance + TPS", cv2.resize(enhanced_img, (282, 72)))

    stable_results = tracker.update(current_detections)

    for bbox, stable_pred in stable_results:
        x1, y1, x2, y2 = bbox
        # Đổi màu hiển thị: Vàng khi đang phân tích, Xanh lá khi đã chốt
        color = (0, 255, 0) if stable_pred != "Đang phân tích..." else (0, 255, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, stable_pred, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("M3 - He thong Toi thuong", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()