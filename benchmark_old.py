import cv2
import numpy as np
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
from ultralytics import YOLO
import tkinter as tk
from tkinter import filedialog
import os

warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================
# 1. CẤU HÌNH HỆ THỐNG
# ==========================================
IS_DEBUG = True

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
# 2. KIẾN TRÚC MẠNG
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

class LPRNet_CNN_SmartFlatten(nn.Module):
    def __init__(self, class_num):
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

class LPRNet_Transformer_SmartFlatten(nn.Module):
    def __init__(self, class_num):
        super(LPRNet_Transformer_SmartFlatten, self).__init__()
        self.stn = STNet_ViT()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(3, 1, padding=1),
            SmallBasicBlock(64, 128), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(3, (2, 1), padding=(1, 0)),
            SmallBasicBlock(128, 256), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(3, (2, 1), padding=(1, 0))
        )
        self.channel_compressor = nn.Conv1d(1536, 256, 1)
        encoder_layer = nn.TransformerEncoderLayer(256, 8, 512, 0.1, 'gelu')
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
# 3. HÀM TIỆN ÍCH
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
    char_to_num = {'B':'8','D':'0','Z':'2','S':'5','T':'1','G':'6','A':'4','E':'3','O':'0'}
    num_to_char = {'8':'B','0':'D','2':'Z','5':'S','1':'T','6':'G','4':'A','3':'E'}
    corrected = list(ai_text)
    for i in range(2):
        if corrected[i] in char_to_num: corrected[i] = char_to_num[corrected[i]]
    if corrected[2] in num_to_char: corrected[2] = num_to_char[corrected[2]]
    for i in range(len(corrected)-4, len(corrected)):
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
    maxWidth = max(int(np.sqrt(((br[0]-bl[0])**2)+((br[1]-bl[1])**2))), int(np.sqrt(((tr[0]-tl[0])**2)+((tr[1]-tl[1])**2))))
    maxHeight = max(int(np.sqrt(((tr[0]-br[0])**2)+((tr[1]-br[1])**2))), int(np.sqrt(((tl[0]-bl[0])**2)+((tl[1]-bl[1])**2))))
    dst = np.array([[0,0],[maxWidth-1,0],[maxWidth-1,maxHeight-1],[0,maxHeight-1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))

def select_image_file():
    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(title="CHỌN ẢNH BIỂN SỐ (Nhấn Cancel để Thoát)",
                                      filetypes=[("Images", "*.jpg *.png *.jpeg *.webp")])
    root.destroy()
    return path

def process_plate_yolo(img, yolo_pose, yolo_line):
    results = yolo_pose(img, verbose=False)
    if len(results[0].boxes) == 0: return []
    plate_results = []
    for r in results[0]:
        box = r.boxes.xyxy[0].cpu().numpy().astype(int)
        if r.keypoints is not None and r.keypoints.xy.shape[1] == 4:
            plate_img = four_point_transform(img, r.keypoints.xy[0].cpu().numpy())
        else:
            plate_img = img[box[1]:box[3], box[0]:box[2]]
        h_img, w_img = plate_img.shape[:2]
        if h_img == 0 or w_img == 0: continue
        line_results = yolo_line(plate_img, conf=0.5, verbose=False)
        boxes = [b.cpu().numpy().astype(int) for b in line_results[0].boxes.xyxy] if len(line_results[0].boxes) > 0 else []
        boxes = [[b[0], b[1], b[2]-b[0], b[3]-b[1]] for b in boxes]
        if (w_img / h_img) > 2.2 or len(boxes) == 0:            lpr_input_img = cv2.resize(plate_img, IMG_SIZE)
        else:
            mid_y = h_img / 2
            top = sorted([b for b in boxes if (b[1] + b[3]/2) <= mid_y], key=lambda x: x[0])
            bot = sorted([b for b in boxes if (b[1] + b[3]/2) > mid_y], key=lambda x: x[0])
            if top and bot:
                t_img = plate_img[max(0,min(b[1] for b in top)):max(b[1]+b[3] for b in top), max(0,min(b[0] for b in top)):max(b[0]+b[2] for b in top)]
                b_img = plate_img[max(0,min(b[1] for b in bot)):max(b[1]+b[3] for b in bot), max(0,min(b[0] for b in bot)):max(b[0]+b[2] for b in bot)]
                b_res = cv2.resize(b_img, (int(b_img.shape[1]*t_img.shape[0]/b_img.shape[0]), t_img.shape[0]))
                lpr_input_img = cv2.resize(np.hstack((t_img, b_res)), IMG_SIZE)
            else:
                lpr_input_img = cv2.resize(plate_img, IMG_SIZE)
        plate_results.append({'lpr_input': lpr_input_img, 'coords': box, 'raw_plate': plate_img})
    return plate_results

# ==========================================
# 4. CHƯƠNG TRÌNH CHÍNH
# ==========================================
if __name__ == "__main__":
    print("🚀 Đang khởi động...")
    yolo_pose = YOLO(YOLO_PATH)
    yolo_line = YOLO(YOLO_LINE_PATH)

    # Khởi tạo Model CNN
    model_cnn = LPRNet_CNN_SmartFlatten(CLASS_NUM).to(DEVICE)
    sd_cnn = torch.load(LPR_CNN_PATH, map_location=DEVICE)
    model_cnn.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd_cnn.items()})
    model_cnn.eval()

    # Khởi tạo Model Transformer
    model_trans = LPRNet_Transformer_SmartFlatten(CLASS_NUM).to(DEVICE)
    sd_trans = torch.load(LPR_VIT_PATH, map_location=DEVICE)
    model_trans.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd_trans.items()})
    model_trans.eval()

    print("✅ Đã nạp thành công cả 2 Model (CNN & Transformer)!")

    while True:
        img_path = select_image_file()
        if not img_path or not os.path.exists(img_path):
            print("👋 Đã đóng ứng dụng.")
            break

        img = cv2.imread(img_path)
        print(f"🖼️ Đang xử lý: {os.path.basename(img_path)}")
        plate_data = process_plate_yolo(img, yolo_pose, yolo_line)

        if not plate_data:
            cv2.putText(img, "No Plate Detected!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            for i, data in enumerate(plate_data):
                lpr_img = data['lpr_input']
                x1, y1, x2, y2 = data['coords']

                # Chuẩn bị Tensor
                img_t = (lpr_img.astype('float32') - 127.5) * 0.0078125
                img_t = torch.from_numpy(np.transpose(img_t, (2, 0, 1))).unsqueeze(0).to(DEVICE)

                with torch.no_grad():
                    # Predict CNN
                    res_cnn = correct_plate_rules(decode(model_cnn(img_t)))
                    # Predict Transformer
                    res_trans = correct_plate_rules(decode(model_trans(img_t)))

                # Vẽ lên ảnh chính
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2) # Khung xanh biển số

                # Hiển thị text CNN (Màu xanh lá)
                cv2.putText(img, f"CNN: {res_cnn}", (x1, y1 - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                # Hiển thị text Transformer (Màu vàng)
                cv2.putText(img, f"Trans: {res_trans}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

                print(f"   [Biển {i+1}] CNN: {res_cnn} | Trans: {res_trans}")

                if IS_DEBUG:
                    cv2.imshow(f"Raw_Plate_{i}", data['raw_plate'])
                    cv2.imshow(f"LPR_Input_{i}", cv2.resize(lpr_img, (300, 80)))

        cv2.imshow("SO SANH: CNN (Xanh la) vs Transformer (Vang)", img)
        key = cv2.waitKey(0) & 0xFF
        cv2.destroyAllWindows()

        if key == ord('q'):
            break

    cv2.destroyAllWindows()