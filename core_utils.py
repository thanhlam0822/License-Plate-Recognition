# Tên file: core_utils.py
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

CHARS = "0123456789ABCDEFGHKLMNPSTUVXYZ"
BLANK_IDX = len(CHARS)
CLASS_NUM = len(CHARS) + 1
IMG_SIZE = (94, 24)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= MẠNG TINY ENHANCE =================
class TinyEnhanceCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.relu1 = nn.PReLU()
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.relu2 = nn.PReLU()
        self.conv3 = nn.Conv2d(32, 3, 3, padding=1)
    def forward(self, x):
        out = self.relu1(self.conv1(x))
        out = self.relu2(self.conv2(out))
        return torch.clamp(self.conv3(out) + x, 0.0, 1.0)

# ================= MẠNG NẮN CHỈNH (AFFINE & TPS) =================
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

class TPSGridGenerator(nn.Module):
    def __init__(self, num_ctrl_points, target_size):
        super().__init__()
        self.num_ctrl_points = num_ctrl_points
        self.target_size = target_size
        ctrl_pts_x = np.linspace(-1.0, 1.0, int(num_ctrl_points / 2))
        ctrl_pts_y_top = np.ones(int(num_ctrl_points / 2)) * -1.0
        ctrl_pts_y_bottom = np.ones(int(num_ctrl_points / 2)) * 1.0
        target_ctrl_points = np.concatenate([np.stack([ctrl_pts_x, ctrl_pts_y_top], axis=1), np.stack([ctrl_pts_x, ctrl_pts_y_bottom], axis=1)], axis=0)
        self.register_buffer('target_ctrl_points', torch.tensor(target_ctrl_points, dtype=torch.float))
        N = num_ctrl_points
        dist = np.square(np.expand_dims(target_ctrl_points, 1) - np.expand_dims(target_ctrl_points, 0)).sum(axis=-1)
        dist = dist * np.log(dist + 1e-6)
        np.fill_diagonal(dist, 0)
        P = np.concatenate([np.ones((N, 1)), target_ctrl_points], axis=1)
        L = np.zeros((N + 3, N + 3))
        L[:N, :N] = dist; L[:N, N:] = P; L[N:, :N] = P.T
        self.register_buffer('inv_L', torch.tensor(np.linalg.pinv(L), dtype=torch.float))
        X, Y = np.meshgrid(np.linspace(-1, 1, target_size[1]), np.linspace(-1, 1, target_size[0]))
        target_pixels = np.stack([X.flatten(), Y.flatten()], axis=1)
        self.register_buffer('target_pixels', torch.tensor(target_pixels, dtype=torch.float))
        dist_pixels = np.square(np.expand_dims(target_pixels, 1) - np.expand_dims(target_ctrl_points, 0)).sum(axis=-1)
        dist_pixels = dist_pixels * np.log(dist_pixels + 1e-6)
        self.register_buffer('dist_pixels', torch.tensor(dist_pixels, dtype=torch.float))
        self.register_buffer('P_pixels', torch.tensor(np.concatenate([np.ones((target_size[0] * target_size[1], 1)), target_pixels], axis=1), dtype=torch.float))
    def forward(self, source_ctrl_points):
        batch_size = source_ctrl_points.size(0)
        Y = torch.cat([source_ctrl_points, torch.zeros(batch_size, 3, 2).to(source_ctrl_points.device)], dim=1)
        Theta = torch.bmm(self.inv_L.unsqueeze(0).repeat(batch_size, 1, 1), Y)
        W, A = Theta[:, :self.num_ctrl_points, :], Theta[:, self.num_ctrl_points:, :]
        source_pixels = torch.bmm(self.dist_pixels.unsqueeze(0).repeat(batch_size, 1, 1), W) + torch.bmm(self.P_pixels.unsqueeze(0).repeat(batch_size, 1, 1), A)
        return source_pixels.view(batch_size, self.target_size[0], self.target_size[1], 2)

class LocalizationNetwork(nn.Module):
    def __init__(self, num_ctrl_points):
        super().__init__()
        self.num_ctrl_points = num_ctrl_points
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d(2, 2)
        )
        self.fc = nn.Sequential(nn.Linear(256 * 1 * 5, 256), nn.ReLU(True), nn.Linear(256, num_ctrl_points * 2))
        self.fc[2].weight.data.zero_()
        ctrl_pts_x = np.linspace(-1.0, 1.0, int(num_ctrl_points / 2))
        initial_bias = np.concatenate([np.stack([ctrl_pts_x, np.ones(int(num_ctrl_points / 2)) * -1.0], axis=1), np.stack([ctrl_pts_x, np.ones(int(num_ctrl_points / 2)) * 1.0], axis=1)], axis=0).flatten()
        self.fc[2].bias.data.copy_(torch.tensor(initial_bias, dtype=torch.float))
    def forward(self, x):
        return self.fc(self.conv(x).view(x.size(0), -1)).view(-1, self.num_ctrl_points, 2)

class TPS_STN(nn.Module):
    def __init__(self, num_ctrl_points=14, target_size=(24, 94)):
        super().__init__()
        self.localization_net = LocalizationNetwork(num_ctrl_points)
        self.grid_generator = TPSGridGenerator(num_ctrl_points, target_size)
    def forward(self, x):
        return F.grid_sample(x, self.grid_generator(self.localization_net(x)), align_corners=True)

# ================= MẠNG ĐỌC CHỮ (LPRNET) =================
class SmallBasicBlock(nn.Module):
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch_in, ch_out // 4, kernel_size=1), nn.ReLU(),
            nn.Conv2d(ch_out // 4, ch_out // 4, kernel_size=(3, 1), padding=(1, 0)), nn.ReLU(),
            nn.Conv2d(ch_out // 4, ch_out // 4, kernel_size=(1, 3), padding=(0, 1)), nn.ReLU(),
            nn.Conv2d(ch_out // 4, ch_out, kernel_size=1),
        )
    def forward(self, x): return self.block(x)

class LPRNet_Base(nn.Module):
    def __init__(self, class_num=CLASS_NUM):
        super().__init__()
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
        cnn_feat = self.backbone(self.stn(x))
        smart_flatten = cnn_feat.view(cnn_feat.size(0), cnn_feat.size(1) * cnn_feat.size(2), cnn_feat.size(3))
        return self.classifier(F.relu(self.channel_compressor(smart_flatten)))

class LPRNet_TPS(nn.Module):
    def __init__(self, class_num=CLASS_NUM):
        super().__init__()
        self.tps = TPS_STN(num_ctrl_points=14, target_size=(24, 94))
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(3, 1),
            SmallBasicBlock(64, 128), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(3, (2, 1)),
            SmallBasicBlock(128, 256), nn.BatchNorm2d(256), nn.ReLU(),
            SmallBasicBlock(256, 256), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(3, (2, 1))
        )
        self.channel_compressor = nn.Conv1d(1024, 256, 1)
        self.classifier = nn.Conv1d(256, class_num, 1)
    def forward(self, x):
        cnn_feat = self.backbone(self.tps(x))
        smart_flatten = cnn_feat.view(cnn_feat.size(0), cnn_feat.size(1) * cnn_feat.size(2), cnn_feat.size(3))
        return self.classifier(F.relu(self.channel_compressor(smart_flatten)))

# ================= HÀM XỬ LÝ DỮ LIỆU & YOLOV8 =================
def load_clean_state_dict(model_path):
    state_dict = torch.load(model_path, map_location=DEVICE)
    return {k[7:] if k.startswith('module.') else k: v for k, v in state_dict.items()}

def decode(logits):
    predicts = logits.argmax(1).cpu().numpy()[0]
    return "".join([CHARS[predicts[i]] for i in range(len(predicts)) if predicts[i] != BLANK_IDX and (i == 0 or predicts[i] != predicts[i - 1])])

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

def apply_enhance(enhance_model, img):
    tensor_lr = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose((2, 0, 1))).float().unsqueeze(0).to(DEVICE) / 255.0
    with torch.no_grad(): enhanced_img = enhance_model(tensor_lr).squeeze(0).cpu().numpy().transpose((1, 2, 0))
    return cv2.cvtColor((enhanced_img * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

def four_point_transform(image, pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1); diff = np.diff(pts, axis=1)
    rect[0], rect[2], rect[1], rect[3] = pts[np.argmin(s)], pts[np.argmax(s)], pts[np.argmin(diff)], pts[np.argmax(diff)]
    (tl, tr, br, bl) = rect
    w = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
    h = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(rect, dst), (w, h))

def process_plate_yolo(img, yolo_pose, yolo_line):
    results = yolo_pose(img, imgsz=640, conf=0.25, verbose=False) # Chạy cam thì giảm imgsz xuống 640 cho mượt
    if len(results[0].boxes) == 0: return []
    plate_results = []

    for r in results[0]:
        box = r.boxes.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = max(0, box[0]-5), max(0, box[1]-5), min(img.shape[1], box[2]+5), min(img.shape[0], box[3]+5)
        plate_img = img[y1:y2, x1:x2]

        if r.keypoints is not None and r.keypoints.xy.shape[1] == 4:
            kpts = r.keypoints.xy[0].cpu().numpy()
            if cv2.contourArea(kpts.astype(np.float32)) > 100:
                try: plate_img = four_point_transform(img, kpts)
                except: pass

        if plate_img.size == 0: continue

        line_results = yolo_line(plate_img, conf=0.5, verbose=False)
        boxes = [b.cpu().numpy().astype(int) for b in line_results[0].boxes.xyxy]

        if not boxes:
            lpr_input_img = cv2.resize(plate_img, IMG_SIZE)
        else:
            boxes = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes]
            cys = [b[1] + (b[3] / 2) for b in boxes]
            avg_h = sum([b[3] for b in boxes]) / len(boxes)

            if (max(cys) - min(cys)) < (avg_h * 0.7):
                lpr_input_img = cv2.resize(plate_img, IMG_SIZE) # 1 dòng
            else:
                mid_y = plate_img.shape[0] / 2
                top = [b for b in boxes if (b[1] + b[3] / 2) <= mid_y]
                bot = [b for b in boxes if (b[1] + b[3] / 2) > mid_y]
                if top and bot:
                    tx_min, ty_min, tx_max, ty_max = min(b[0] for b in top), min(b[1] for b in top), max(b[0]+b[2] for b in top), max(b[1]+b[3] for b in top)
                    bx_min, by_min, bx_max, by_max = min(b[0] for b in bot), min(b[1] for b in bot), max(b[0]+b[2] for b in bot), max(b[1]+b[3] for b in bot)
                    t_img, b_img = plate_img[max(0, ty_min-2):ty_max+2, max(0, tx_min-2):tx_max+2], plate_img[max(0, by_min-2):by_max+2, max(0, bx_min-2):bx_max+2]
                    if t_img.size > 0 and b_img.size > 0:
                        b_img = cv2.resize(b_img, (int(b_img.shape[1] * t_img.shape[0] / b_img.shape[0]), t_img.shape[0]))
                        lpr_input_img = cv2.resize(np.hstack((t_img, b_img)), IMG_SIZE)
                    else: lpr_input_img = cv2.resize(plate_img, IMG_SIZE)
                else: lpr_input_img = cv2.resize(plate_img, IMG_SIZE)

        plate_results.append({'lpr_input': lpr_input_img, 'coords': (x1, y1, x2, y2), 'raw_plate': plate_img})
    return plate_results