import cv2
import numpy as np
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
from ultralytics import YOLO

warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================
# 1. CẤU HÌNH PIPELINE (ĐIỀU KHIỂN LUỒNG)
# ==========================================
# 🌟 CHỌN CHẾ ĐỘ CHẠY: 'IMAGE' hoặc 'VIDEO'
MODE = 'VIDEO'

# 🌟 CHỌN MÔ HÌNH: 'CNN' hoặc 'TRANSFORMER'
MODEL_TYPE = 'CNN'

# Đường dẫn đầu vào
IMAGE_PATH = r"C:\Users\Admin\IdeaProjects\License-Plate-Recognition\test_data\test_image\119.jpg"  # Dùng cho MODE = 'IMAGE'
VIDEO_PATH = r"C:\Users\Admin\IdeaProjects\lp_dataset\video\test_1.MOV"  # Dùng cho MODE = 'VIDEO'. Điền 0 nếu muốn xài Webcam.

# Đường dẫn Models
YOLO_PATH = "model/yolov8_npose.pt"
YOLO_LINE_PATH = "model/lpr_line_detect.pt"
LPR_CNN_PATH = "model/lprnet_smart_flatten_best.pth"
LPR_VIT_PATH = "model/lprnet_transformer_smart_best.pth"

CHARS = "0123456789ABCDEFGHKLMNPSTUVXYZ"
CLASS_NUM = len(CHARS) + 1
BLANK_IDX = len(CHARS)
IMG_SIZE = (94, 24)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 2. KHAI BÁO 2 KIẾN TRÚC TỐT NHẤT (SMART FLATTEN)
# ==========================================
class SmallBasicBlock(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(SmallBasicBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch_in, ch_out // 4, kernel_size=1), nn.ReLU(),
            nn.Conv2d(ch_out // 4, ch_out // 4, kernel_size=(3, 1), padding=(1, 0)), nn.ReLU(),
            nn.Conv2d(ch_out // 4, ch_out // 4, kernel_size=(1, 3), padding=(0, 1)), nn.ReLU(),
            nn.Conv2d(ch_out // 4, ch_out, kernel_size=1),
        )

    def forward(self, x): return self.block(x)


class STNet_CNN(nn.Module):
    def __init__(self):
        super(STNet_CNN, self).__init__()
        self.localization = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3), nn.MaxPool2d(2, stride=2), nn.ReLU(True),
            nn.Conv2d(32, 32, kernel_size=5), nn.MaxPool2d(2, stride=2), nn.ReLU(True)
        )
        self.hidden_size = 32 * 3 * 21
        self.fc_loc = nn.Sequential(nn.Linear(self.hidden_size, 32), nn.ReLU(True), nn.Linear(32, 6))
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, x):
        xs = self.localization(x)
        xs = xs.view(-1, self.hidden_size)
        theta = self.fc_loc(xs).view(-1, 2, 3)
        grid = F.affine_grid(theta, x.size(), align_corners=True)
        return F.grid_sample(x, grid, align_corners=True)


class STNet_ViT(nn.Module):
    def __init__(self):
        super(STNet_ViT, self).__init__()
        self.localization = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.MaxPool2d(2, stride=2), nn.ReLU(True),
            nn.Conv2d(32, 32, kernel_size=5, padding=2), nn.MaxPool2d(2, stride=2), nn.ReLU(True)
        )
        self.hidden_size = 32 * 6 * 23
        self.fc_loc = nn.Sequential(nn.Linear(self.hidden_size, 32), nn.ReLU(True), nn.Linear(32, 6))
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, x):
        xs = self.localization(x)
        xs = xs.view(xs.size(0), -1)
        theta = self.fc_loc(xs).view(-1, 2, 3)
        grid = F.affine_grid(theta, x.size(), align_corners=True)
        return F.grid_sample(x, grid, align_corners=True)


# --- M3: CNN SMART FLATTEN ---
class LPRNet_CNN_SmartFlatten(nn.Module):
    def __init__(self, class_num, dropout_rate=0.5):
        super(LPRNet_CNN_SmartFlatten, self).__init__()
        self.stn = STNet_CNN()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(3, 1),
            SmallBasicBlock(64, 128), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(3, (2, 1)),
            SmallBasicBlock(128, 256), nn.BatchNorm2d(256), nn.ReLU(),
            SmallBasicBlock(256, 256), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(3, (2, 1))
        )
        self.channel_compressor = nn.Conv1d(1024, 256, 1)
        self.classifier = nn.Conv1d(256, class_num, 1)

    def forward(self, x):
        x = self.stn(x)
        cnn_feat = self.backbone(x)
        B, C, H, W = cnn_feat.size()
        smart_flatten = cnn_feat.view(B, C * H, W)
        compressed_feat = F.relu(self.channel_compressor(smart_flatten))
        return self.classifier(compressed_feat)


# --- M4: TRANSFORMER SMART FLATTEN ---
class LPRNet_Transformer_SmartFlatten(nn.Module):
    def __init__(self, class_num, dropout_rate=0.1):
        super(LPRNet_Transformer_SmartFlatten, self).__init__()
        self.stn = STNet_ViT()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(3, 1, padding=1),
            SmallBasicBlock(64, 128), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(3, (2, 1), padding=(1, 0)),
            SmallBasicBlock(128, 256), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(3, (2, 1), padding=(1, 0))
        )
        self.channel_compressor = nn.Conv1d(1536, 256, 1)
        encoder_layer = nn.TransformerEncoderLayer(256, 8, 512, dropout_rate, 'gelu')
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, 3)
        self.fc = nn.Linear(256, class_num)

    def forward(self, x):
        x = self.stn(x)
        cnn_feat = self.backbone(x)
        B, C, H, W = cnn_feat.size()
        smart_flatten = cnn_feat.view(B, C * H, W)
        compressed_feat = F.relu(self.channel_compressor(smart_flatten))
        transformer_input = compressed_feat.permute(2, 0, 1)
        transformer_output = self.transformer_encoder(transformer_input)
        return self.fc(transformer_output.permute(1, 0, 2)).permute(0, 2, 1)


# ==========================================
# 3. CÁC HÀM TIỆN ÍCH (DECODE, REGEX, CROP)
# ==========================================
def decode(logits):
    predicts = logits.argmax(1).cpu().numpy()[0]
    char_list = []
    for i in range(len(predicts)):
        if predicts[i] != BLANK_IDX and (i == 0 or predicts[i] != predicts[i - 1]):
            char_list.append(CHARS[predicts[i]])
    return "".join(char_list)


def correct_plate_rules(ai_text):
    if len(ai_text) < 7 or len(ai_text) > 8: return ai_text
    char_to_num = {'B': '8', 'D': '0', 'Z': '2', 'S': '5', 'T': '1', 'G': '6', 'A': '4', 'E': '3', 'O': '0'}
    num_to_char = {'8': 'B', '0': 'D', '2': 'Z', '5': 'S', '1': 'T', '6': 'G', '4': 'A', '3': 'E'}
    corrected = list(ai_text)
    for i in range(2):
        if corrected[i] in char_to_num: corrected[i] = char_to_num[corrected[i]]
    if corrected[2] in num_to_char: corrected[2] = num_to_char[corrected[2]]
    for i in range(len(corrected) - 4, len(corrected)):
        if corrected[i] in char_to_num: corrected[i] = char_to_num[corrected[i]]
    return "".join(corrected)


def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0], rect[2] = pts[np.argmin(s)], pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1], rect[3] = pts[np.argmin(diff)], pts[np.argmax(diff)]
    return rect


def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    maxWidth = max(int(np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))),
                   int(np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))))
    maxHeight = max(int(np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))),
                    int(np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))))
    dst = np.array([[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))


def process_plate_yolo(img, yolo_pose, yolo_line):
    """ Hàm này đóng gói toàn bộ quy trình từ ảnh gốc -> ảnh biển số đã căn chỉnh """
    results = yolo_pose(img, verbose=False)
    if len(results[0].boxes) == 0: return []

    plate_imgs = []
    coords = []

    for r in results[0]:
        box = r.boxes.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
        coords.append((x1, y1, x2, y2))

        if r.keypoints is not None and r.keypoints.xy.shape[1] == 4:
            kpts = r.keypoints.xy[0].cpu().numpy()
            plate_img = four_point_transform(img, kpts)
        else:
            plate_img = img[y1:y2, x1:x2]

        h_img, w_img = plate_img.shape[:2]
        if h_img == 0 or w_img == 0: continue

        line_results = yolo_line(plate_img, conf=0.5, iou=0.4, verbose=False)
        boxes = [b.cpu().numpy().astype(int) for b in line_results[0].boxes.xyxy] if len(
            line_results[0].boxes) > 0 else []
        boxes = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes]

        is_1_line = (w_img / h_img) > 2.2
        lpr_input_img = None

        if len(boxes) == 0:
            lpr_input_img = cv2.resize(plate_img, IMG_SIZE, interpolation=cv2.INTER_AREA)
        elif is_1_line:
            x_min, y_min = max(0, min(b[0] for b in boxes) - 2), max(0, min(b[1] for b in boxes) - 2)
            x_max, y_max = min(w_img, max(b[0] + b[2] for b in boxes) + 2), min(h_img,
                                                                                max(b[1] + b[3] for b in boxes) + 2)
            clean_1_line = plate_img[y_min:y_max, x_min:x_max]
            lpr_input_img = cv2.resize(clean_1_line, IMG_SIZE) if clean_1_line.size > 0 else cv2.resize(plate_img,
                                                                                                        IMG_SIZE)
        else:
            mid_y = h_img / 2
            top_boxes = [b for b in boxes if (b[1] + b[3] / 2) <= mid_y]
            bot_boxes = [b for b in boxes if (b[1] + b[3] / 2) > mid_y]
            if not top_boxes or not bot_boxes:
                lpr_input_img = cv2.resize(plate_img, IMG_SIZE, interpolation=cv2.INTER_AREA)
            else:
                tx_min, ty_min = max(0, min(b[0] for b in top_boxes) - 2), max(0, min(b[1] for b in top_boxes) - 2)
                tx_max, ty_max = min(w_img, max(b[0] + b[2] for b in top_boxes) + 2), min(h_img, max(
                    b[1] + b[3] for b in top_boxes) + 2)
                top_line = plate_img[ty_min:ty_max, tx_min:tx_max]

                bx_min, by_min = max(0, min(b[0] for b in bot_boxes) - 2), max(0, min(b[1] for b in bot_boxes) - 2)
                bx_max, by_max = min(w_img, max(b[0] + b[2] for b in bot_boxes) + 2), min(h_img, max(
                    b[1] + b[3] for b in bot_boxes) + 2)
                bot_line = plate_img[by_min:by_max, bx_min:bx_max]

                if top_line.size > 0 and bot_line.size > 0:
                    bot_line_resized = cv2.resize(bot_line, (
                    int(bot_line.shape[1] * top_line.shape[0] / bot_line.shape[0]), top_line.shape[0]))
                    stitched = np.hstack((top_line, bot_line_resized))
                    lpr_input_img = cv2.resize(stitched, IMG_SIZE, interpolation=cv2.INTER_AREA)
                else:
                    lpr_input_img = cv2.resize(plate_img, IMG_SIZE, interpolation=cv2.INTER_AREA)

        plate_imgs.append(lpr_input_img)

    return list(zip(plate_imgs, coords))


# ==========================================
# 4. CÁC HÀM THỰC THI CHÍNH
# ==========================================
def run_image_pipeline(img_path, model, yolo_pose, yolo_line):
    print(f"\n🖼️ Chế độ: ẢNH TĨNH | Model: {MODEL_TYPE}")
    img = cv2.imread(img_path)
    if img is None:
        print("❌ Lỗi: Không đọc được ảnh.")
        return

    start_total = time.time()
    plate_data = process_plate_yolo(img, yolo_pose, yolo_line)

    for plate_img, (x1, y1, x2, y2) in plate_data:
        img_tensor = plate_img.astype('float32') - 127.5
        img_tensor *= 0.0078125
        img_tensor = torch.from_numpy(np.transpose(img_tensor, (2, 0, 1))).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            raw_pred = decode(model(img_tensor))
            final_pred = correct_plate_rules(raw_pred)

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, final_pred, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        print(f"✅ Biển số: {final_pred}")

    print(f"⏱️ Tổng thời gian: {(time.time() - start_total) * 1000:.1f}ms")
    cv2.namedWindow("Result", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Result", 1280, 720)
    cv2.imshow("Result", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_video_pipeline(video_path, model, yolo_pose, yolo_line):
    print(f"\n🎥 Chế độ: REAL-TIME VIDEO | Model: {MODEL_TYPE}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Lỗi: Không thể mở video/camera.")
        return

    fps_start_time = 0
    fps = 0
    cv2.namedWindow("LPR Real-time", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("LPR Real-time", 1280, 720)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        plate_data = process_plate_yolo(frame, yolo_pose, yolo_line)

        for plate_img, (x1, y1, x2, y2) in plate_data:
            img_tensor = plate_img.astype('float32') - 127.5
            img_tensor *= 0.0078125
            img_tensor = torch.from_numpy(np.transpose(img_tensor, (2, 0, 1))).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                raw_pred = decode(model(img_tensor))
                final_pred = correct_plate_rules(raw_pred)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            # Thêm nền đen cho chữ dễ đọc
            cv2.rectangle(frame, (x1, y1 - 30), (x1 + len(final_pred) * 15, y1), (0, 0, 0), -1)
            cv2.putText(frame, final_pred, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Tính FPS
        fps_end_time = time.time()
        time_diff = fps_end_time - fps_start_time
        fps = 1 / time_diff if time_diff > 0 else 0
        fps_start_time = fps_end_time

        cv2.putText(frame, f"FPS: {fps:.1f} | Model: {MODEL_TYPE}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 255), 2)

        cv2.imshow("LPR Real-time", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ==========================================
# 5. KHỞI CHẠY HỆ THỐNG
# ==========================================
if __name__ == "__main__":
    print("🚀 Đang khởi động hệ thống...")

    yolo_pose = YOLO(YOLO_PATH)
    yolo_line = YOLO(YOLO_LINE_PATH)

    if MODEL_TYPE == 'CNN':
        model = LPRNet_CNN_SmartFlatten(CLASS_NUM).to(DEVICE)
        model_path = LPR_CNN_PATH
    else:
        model = LPRNet_Transformer_SmartFlatten(CLASS_NUM).to(DEVICE)
        model_path = LPR_VIT_PATH

    state_dict = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in state_dict.items()})
    model.eval()

    print("✅ Đã nạp thành công bộ tứ YOLO + LPRNet!")

    if MODE == 'IMAGE':
        run_image_pipeline(IMAGE_PATH, model, yolo_pose, yolo_line)
    elif MODE == 'VIDEO':
        run_video_pipeline(VIDEO_PATH, model, yolo_pose, yolo_line)
    else:
        print("❌ MODE không hợp lệ. Chọn 'IMAGE' hoặc 'VIDEO'.")
