import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import os
import numpy as np
import time
import warnings
from ultralytics import YOLO

# Tắt cái cảnh báo UserWarning của Transformer cho đỡ ngứa mắt
warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & THAM SỐ
# ==========================================
YOLO_PATH = "model/yolov8_npose.pt"
YOLO_LINE_PATH = "model/lpr_line_detect.pt"

# 🚨 ĐIỀN ĐƯỜNG DẪN ẢNH CẦN TEST VÀO ĐÂY
TEST_IMAGE_PATH = "test_data/test_image/119.jpg"

LPR_CNN_PATH = "model/lprnet_best.pth"
LPR_VIT_PATH = "model/lprnet_transformer_best.pth"

CHARS = "0123456789ABCDEFGHKLMNPSTUVXYZ"
CLASS_NUM = len(CHARS) + 1
BLANK_IDX = len(CHARS)

IMG_SIZE = (94, 24)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. KHAI BÁO KIẾN TRÚC MÔ HÌNH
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

# --- MODEL 1: CNN THUẦN ---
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

class LPRNet_Improved(nn.Module):
    def __init__(self, class_num, dropout_rate=0.5):
        super(LPRNet_Improved, self).__init__()
        self.class_num = class_num
        self.stn = STNet_CNN()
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
        x = self.stn(x)
        keep_features = list()
        for i, layer in enumerate(self.backbone.children()):
            x = layer(x)
            if i in [2, 6, 13, 22]: keep_features.append(x)
        global_context = list()
        for f in keep_features:
            if f.size(2) != keep_features[-1].size(2) or f.size(3) != keep_features[-1].size(3):
                f = F.interpolate(f, size=(keep_features[-1].size(2), keep_features[-1].size(3)), mode='bilinear', align_corners=True)
            global_context.append(torch.div(torch.pow(f, 2), torch.mean(torch.pow(f, 2))))
        x = torch.cat(global_context, 1)
        x = self.container(x)
        return x.squeeze(2)

# --- MODEL 2: CNN + TRANSFORMER ---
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

class LPRNet_Transformer(nn.Module):
    def __init__(self, class_num, dropout_rate=0.1):
        super(LPRNet_Transformer, self).__init__()
        self.class_num = class_num
        self.stn = STNet_ViT()
        self.cnn_backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(3, 1, padding=1),
            SmallBasicBlock(64, 128), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(3, (2, 1), padding=(1, 0)),
            SmallBasicBlock(128, 256), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(3, (2, 1), padding=(1, 0))
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, None))
        d_model = 256
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, dim_feedforward=512, dropout=dropout_rate, activation='gelu')
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.fc = nn.Linear(d_model, class_num)

    def forward(self, x):
        x = self.stn(x)
        cnn_feat = self.cnn_backbone(x)
        pooled_feat = self.adaptive_pool(cnn_feat).squeeze(2)
        transformer_input = pooled_feat.permute(2, 0, 1)
        transformer_output = self.transformer_encoder(transformer_input)
        fc_input = transformer_output.permute(1, 0, 2)
        logits = self.fc(fc_input)
        return logits.permute(0, 2, 1)

# ==========================================
# 3. CÁC HÀM TIỆN ÍCH
# ==========================================
def decode(logits):
    predicts = logits.argmax(1).cpu().numpy()[0]
    char_list = []
    for i in range(len(predicts)):
        if predicts[i] != BLANK_IDX and (i == 0 or predicts[i] != predicts[i-1]):
            char_list.append(CHARS[predicts[i]])
    return "".join(char_list)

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
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    dst = np.array([[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))

def load_weights_safe(model, path):
    state_dict = torch.load(path, map_location=DEVICE)
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict)
    model.eval()
    return model

def infer_and_time(model, img_tensor):
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    start_time = time.time()

    with torch.no_grad():
        logits = model(img_tensor)
        pred_text = decode(logits)

    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    end_time = time.time()

    exec_time_ms = (end_time - start_time) * 1000
    return pred_text, exec_time_ms

# ==========================================
# 4. HÀM XỬ LÝ ẢNH ĐƠN (CÓ VISUAL DEBUG)
# ==========================================
def predict_and_compare_single_image(image_path, yolo_pose, yolo_line, model_cnn, model_vit):
    print(f"\n🔍 Đang đọc ảnh: {image_path}")
    img = cv2.imread(image_path)
    if img is None:
        print("❌ Lỗi: Không thể đọc ảnh! Vui lòng kiểm tra lại đường dẫn.")
        return

    results = yolo_pose(img, verbose=False)
    if len(results[0].boxes) == 0:
        print("⚠️ Không tìm thấy biển số nào trong ảnh.")
        return

    print(f"🎯 Phát hiện {len(results[0].boxes)} biển số. Đang bật chế độ Soi YOLO Line...\n")

    for i in range(len(results[0].boxes)):
        r = results[0]
        box = r.boxes.xyxy[i].cpu().numpy().astype(int)
        x1, y1, x2, y2 = box[0], box[1], box[2], box[3]

        if r.keypoints is not None and r.keypoints.xy.shape[1] == 4:
            kpts = r.keypoints.xy[i].cpu().numpy()
            plate_img = four_point_transform(img, kpts)
        else:
            plate_img = img[y1:y2, x1:x2]

        h_img, w_img = plate_img.shape[:2]
        if h_img == 0 or w_img == 0: continue

        is_1_line = (w_img / h_img) > 2.2
        line_results = yolo_line(plate_img, conf=0.5, iou=0.4, verbose=False)
        boxes = []
        if len(line_results[0].boxes) > 0:
            for b in line_results[0].boxes.xyxy.cpu().numpy().astype(int):
                boxes.append([b[0], b[1], b[2]-b[0], b[3]-b[1]])

        # --- ĐOẠN DEBUG: VẼ BOX CỦA YOLO LINE ---
        debug_plate = plate_img.copy()
        for idx, (lx, ly, lw, lh) in enumerate(boxes):
            cv2.rectangle(debug_plate, (lx, ly), (lx+lw, ly+lh), (0, 0, 255), 2)
            cv2.putText(debug_plate, f"Line {idx+1}", (lx, max(15, ly-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        lpr_input_img = None
        if len(boxes) == 0:
            lpr_input_img = cv2.resize(plate_img, IMG_SIZE, interpolation=cv2.INTER_AREA)
        elif is_1_line:
            x_min, y_min = max(0, min(b[0] for b in boxes) - 2), max(0, min(b[1] for b in boxes) - 2)
            x_max, y_max = min(w_img, max(b[0]+b[2] for b in boxes) + 2), min(h_img, max(b[1]+b[3] for b in boxes) + 2)
            clean_1_line = plate_img[y_min:y_max, x_min:x_max]
            lpr_input_img = cv2.resize(clean_1_line, IMG_SIZE, interpolation=cv2.INTER_AREA) if clean_1_line.size > 0 else cv2.resize(plate_img, IMG_SIZE)
        else:
            mid_y = h_img / 2
            top_boxes = [b for b in boxes if (b[1] + b[3]/2) <= mid_y]
            bot_boxes = [b for b in boxes if (b[1] + b[3]/2) > mid_y]

            if not top_boxes or not bot_boxes:
                lpr_input_img = cv2.resize(plate_img, IMG_SIZE, interpolation=cv2.INTER_AREA)
            else:
                tx_min, ty_min = max(0, min(b[0] for b in top_boxes) - 2), max(0, min(b[1] for b in top_boxes) - 2)
                tx_max, ty_max = min(w_img, max(b[0]+b[2] for b in top_boxes) + 2), min(h_img, max(b[1]+b[3] for b in top_boxes) + 2)
                top_line = plate_img[ty_min:ty_max, tx_min:tx_max]

                bx_min, by_min = max(0, min(b[0] for b in bot_boxes) - 2), max(0, min(b[1] for b in bot_boxes) - 2)
                bx_max, by_max = min(w_img, max(b[0]+b[2] for b in bot_boxes) + 2), min(h_img, max(b[1]+b[3] for b in bot_boxes) + 2)
                bot_line = plate_img[by_min:by_max, bx_min:bx_max]

                if top_line.size > 0 and bot_line.size > 0:
                    bot_line_resized = cv2.resize(bot_line, (int(bot_line.shape[1] * top_line.shape[0] / bot_line.shape[0]), top_line.shape[0]))
                    stitched = np.hstack((top_line, bot_line_resized))
                    lpr_input_img = cv2.resize(stitched, IMG_SIZE, interpolation=cv2.INTER_AREA)
                else:
                    lpr_input_img = cv2.resize(plate_img, IMG_SIZE, interpolation=cv2.INTER_AREA)

        # --- HIỂN THỊ ẢNH DEBUG ---
        cv2.imshow(f"1. YOLO Line - Bóc tách dòng (Biển {i+1})", debug_plate)
        if lpr_input_img is not None:
            # Phóng to ảnh OCR lên 3x cho dễ nhìn bằng mắt thường
            debug_lpr_input = cv2.resize(lpr_input_img, (IMG_SIZE[0]*3, IMG_SIZE[1]*3))
            cv2.imshow(f"2. Ảnh ném vào OCR (Biển {i+1})", debug_lpr_input)

        print("👀 Cửa sổ ảnh Debug đang mở. Ông soi xem nó cắt lẹm ở đâu!")
        print("👉 Bấm phím bất kỳ (trên cửa sổ ảnh) để chạy OCR tính kết quả...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        # ---------------------------

        # Chuyển đổi Tensor
        img_tensor = lpr_input_img.astype('float32') - 127.5
        img_tensor *= 0.0078125
        img_tensor = np.transpose(img_tensor, (2, 0, 1))
        img_tensor = torch.from_numpy(img_tensor).unsqueeze(0).to(DEVICE)

        # WARM UP GPU
        if i == 0:
            with torch.no_grad():
                _ = model_cnn(img_tensor)
                _ = model_vit(img_tensor)

        # ĐO THỜI GIAN & CHẠY MODEL
        pred_cnn, time_cnn = infer_and_time(model_cnn, img_tensor)
        pred_vit, time_vit = infer_and_time(model_vit, img_tensor)

        print("=" * 60)
        print(f"🔹 KẾT QUẢ BIỂN SỐ THỨ {i+1}:")
        print(f"   [Model 1: CNN Thuần]")
        print(f"      - Kết quả : {pred_cnn}")
        print(f"      - Tốc độ  : {time_cnn:.2f} ms")
        print(f"   [Model 2: TRANSFORMER]")
        print(f"      - Kết quả : {pred_vit}")
        print(f"      - Tốc độ  : {time_vit:.2f} ms")

        diff_ratio = time_vit / time_cnn if time_cnn > 0 else 0
        print(f"   => Nhận xét: Transformer xử lý chậm hơn CNN khoảng {diff_ratio:.1f} lần.")
        print("-" * 60)

if __name__ == "__main__":
    print("🚀 Khởi động sàn đấu 1vs1 (Có Camera soi tài)...")
    try:
        yolo_pose = YOLO(YOLO_PATH)
        yolo_line = YOLO(YOLO_LINE_PATH)

        print("Đang nạp Model 1: CNN Thuần...")
        cnn_model = LPRNet_Improved(CLASS_NUM).to(DEVICE)
        cnn_model = load_weights_safe(cnn_model, LPR_CNN_PATH)

        print("Đang nạp Model 2: CNN + Transformer...")
        vit_model = LPRNet_Transformer(CLASS_NUM).to(DEVICE)
        vit_model = load_weights_safe(vit_model, LPR_VIT_PATH)

        print("✅ Models đã sẵn sàng!\n")

        if os.path.exists(TEST_IMAGE_PATH):
            predict_and_compare_single_image(TEST_IMAGE_PATH, yolo_pose, yolo_line, cnn_model, vit_model)
        else:
            print(f"❌ Không tìm thấy ảnh tại: {TEST_IMAGE_PATH}")

    except Exception as e:
        print(f"❌ Lỗi: {e}")