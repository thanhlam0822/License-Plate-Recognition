import torch
import torch.nn as nn
import cv2
import os
import numpy as np
import glob
from ultralytics import YOLO
import pandas as pd

# ==========================================
# 1. CẤU HÌNH
# ==========================================
TEST_DIR = "training_dataset/yolov8_pose_test/test/images"
YOLO_PATH = "model/yolov8_npose.pt"
LPR_PATH = "model/lprnet_baseline_finetuned.pth"
OUTPUT_EXCEL = "ket_qua_test.xlsx"  # Tên file Excel đầu ra

IMG_SIZE = (94, 24)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHARS = "0123456789ABCDEFGHKLMNPSTUVXYZR"
CHAR_DICT = {char: i for i, char in enumerate(CHARS)}
CLASS_NUM = len(CHARS) + 1
BLANK_IDX = len(CHARS)

# ==========================================
# 2. CÁC HÀM XỬ LÝ ẢNH (GIỮ NGUYÊN)
# ==========================================
def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))

def split_and_stitch(image):
    h, w = image.shape[:2]
    if h / w > 0.5:
        half_h = h // 2
        top = image[0:half_h, :]
        bot = image[half_h:h, :]
        if top.shape[0] != bot.shape[0]:
            bot = cv2.resize(bot, (bot.shape[1], top.shape[0]))
        stitched = np.hstack((top, bot))
        return cv2.resize(stitched, IMG_SIZE, interpolation=cv2.INTER_AREA)
    else:
        return cv2.resize(image, IMG_SIZE, interpolation=cv2.INTER_AREA)

# ==========================================
# 3. MODEL LPRNET (GIỮ NGUYÊN)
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

class LPRNet(nn.Module):
    def __init__(self, class_num, dropout_rate=0.5):
        super(LPRNet, self).__init__()
        self.class_num = class_num
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(3, 1),
            SmallBasicBlock(64, 128), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(3, (2, 1)),
            SmallBasicBlock(128, 256), nn.BatchNorm2d(256), nn.ReLU(),
            SmallBasicBlock(256, 256), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(3, (2, 1)),
            nn.Dropout(dropout_rate),
            nn.Conv2d(256, 256, (1, 4), 1), nn.BatchNorm2d(256), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Conv2d(256, class_num, (4, 1), 1), nn.BatchNorm2d(class_num), nn.ReLU(),
        )
        self.container = nn.Sequential(nn.Conv2d(448 + self.class_num, self.class_num, (1, 1), (1, 1)))
    def forward(self, x):
        keep_features = list()
        for i, layer in enumerate(self.backbone.children()):
            x = layer(x)
            if i in [2, 6, 13, 22]: keep_features.append(x)
        global_context = list()
        for f in keep_features:
            if f.size(2) != keep_features[-1].size(2) or f.size(3) != keep_features[-1].size(3):
                f = torch.nn.functional.interpolate(f, size=(keep_features[-1].size(2), keep_features[-1].size(3)), mode='bilinear', align_corners=True)
            global_context.append(torch.div(torch.pow(f, 2), torch.mean(torch.pow(f, 2))))
        x = torch.cat(global_context, 1)
        x = self.container(x)
        return x.squeeze(2)

def decode(logits):
    predicts = logits.argmax(1).cpu().numpy()[0]
    char_list = []
    for i in range(len(predicts)):
        if predicts[i] != BLANK_IDX and (i == 0 or predicts[i] != predicts[i-1]):
            char_list.append(CHARS[predicts[i]])
    return "".join(char_list)

# ==========================================
# 4. CHẠY VÀ XUẤT EXCEL
# ==========================================
def run_and_export():
    # Load Models
    print(f"🚀 Loading YOLO: {YOLO_PATH}")
    try: yolo_model = YOLO(YOLO_PATH)
    except: print("❌ Lỗi YOLO"); return

    print(f"🚀 Loading LPRNet: {LPR_PATH}")
    lpr_model = LPRNet(CLASS_NUM).to(DEVICE)
    try: lpr_model.load_state_dict(torch.load(LPR_PATH, map_location=DEVICE))
    except: print("❌ Lỗi LPRNet"); return
    lpr_model.eval()

    image_paths = glob.glob(os.path.join(TEST_DIR, "*"))
    print(f"🔍 Đang xử lý {len(image_paths)} ảnh...")

    # Danh sách chứa kết quả
    results_data = []

    correct_count = 0
    total_count = 0

    for idx, path in enumerate(image_paths):
        filename = os.path.basename(path)
        if not filename.lower().endswith(('.jpg', '.png', '.jpeg')): continue

        # Ground Truth
        try: gt = os.path.splitext(filename)[0].split('_')[0]
        except: gt = "UNKNOWN"

        img = cv2.imread(path)
        pred = ""
        note = ""

        if img is None:
            note = "Lỗi đọc ảnh"
        else:
            # 1. YOLO
            results = yolo_model(img, verbose=False)
            if len(results[0].boxes) == 0:
                note = "YOLO không tìm thấy biển"
                pred = "N/A"
            else:
                r = results[0]
                if r.keypoints is not None and r.keypoints.xy.shape[1] == 4:
                    kpts = r.keypoints.xy[0].cpu().numpy()
                    plate_img = four_point_transform(img, kpts)
                    note = "Pose Detect OK"
                else:
                    box = r.boxes.xyxy[0].cpu().numpy().astype(int)
                    plate_img = img[box[1]:box[3], box[0]:box[2]]
                    note = "Box Detect (No Pose)"

                # 2. Preprocess & LPRNet
                lpr_input = split_and_stitch(plate_img)
                img_tensor = lpr_input.astype('float32') - 127.5
                img_tensor *= 0.0078125
                img_tensor = np.transpose(img_tensor, (2, 0, 1))
                img_tensor = torch.from_numpy(img_tensor).unsqueeze(0).to(DEVICE)

                with torch.no_grad():
                    logits = lpr_model(img_tensor)
                    pred = decode(logits)

        # Đánh giá
        is_correct = (pred == gt)
        if is_correct: correct_count += 1
        total_count += 1

        # Lưu vào list
        results_data.append({
            "STT": idx + 1,
            "Tên File": filename,
            "Biển Thực Tế (GT)": gt,
            "Máy Dự Đoán (Pred)": pred,
            "Kết Quả": "ĐÚNG" if is_correct else "SAI",
            "Ghi Chú": note
        })

        if idx % 10 == 0: print(f"⏳ Đã xử lý {idx}/{len(image_paths)}...")

    # Xuất ra Excel
    df = pd.DataFrame(results_data)
    df.to_excel(OUTPUT_EXCEL, index=False)

    print("-" * 50)
    print(f"✅ Đã lưu kết quả vào file: {OUTPUT_EXCEL}")
    print(f"📊 Độ chính xác: {correct_count}/{total_count} ({correct_count/total_count*100:.2f}%)")

if __name__ == "__main__":
    run_and_export()