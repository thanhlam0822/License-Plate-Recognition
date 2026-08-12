import os
import cv2
import math
import numpy as np

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import warnings
from PIL import Image

from torchvision import transforms
from tqdm import tqdm
from ultralytics import YOLO

# --- THƯ VIỆN PARSEQ ---
from strhub.models.parseq.system import PARSeq
from strhub.data.module import SceneTextDataModule

warnings.filterwarnings("ignore")

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & TỪ ĐIỂN
# ==========================================
TEST_DIR = r"C:\Users\Admin\IdeaProjects\lp_dataset\Dataset_Benchmark_EndToEnd\Hard_Geometry"

YOLO_WEIGHTS_PATH = "model/yolov11/best.pt"
NAR_WEIGHTS_PATH = "model/nar/best_nar_ocr.pth"
PARSEQ_WEIGHTS_PATH = "model/parseq/best_model.ckpt"
SVTRV2_WEIGHTS_PATH = "model/svtrv2/svtrv2_antioverfit_best.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

CHARS = "0123456789ABCDEFGHKLMNPSTUVXYZ"
PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"

VOCAB = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN] + list(CHARS)
CHAR2IDX = {char: idx for idx, char in enumerate(VOCAB)}
IDX2CHAR = {idx: char for idx, char in enumerate(VOCAB)}
NUM_CLASSES = len(VOCAB)

PAD_IDX = CHAR2IDX[PAD_TOKEN]
SOS_IDX = CHAR2IDX[SOS_TOKEN]
EOS_IDX = CHAR2IDX[EOS_TOKEN]
MAX_LEN = 15

# Từ điển 31 ký tự chuẩn cho SVTRv2
SVTR_VOCAB = "0123456789ABCDEFGHKLMNPSTUVXYZ"
SVTR_BLANK_IDX = len(SVTR_VOCAB)
SVTR_IDX2CHAR = {i: c for i, c in enumerate(SVTR_VOCAB)}

# ==========================================
# 2A. KIẾN TRÚC MẠNG CUSTOM NAR OCR
# ==========================================
class LearnedPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(self, x):
        return x + self.pos_embed[:, :x.size(1), :]


class NonAutoregressiveDecoder(nn.Module):
    def __init__(self, d_model, nhead, num_layers, max_len, num_classes, dropout=0.1):
        super().__init__()
        self.max_len = max_len
        self.position_queries = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, num_classes)

    def forward(self, memory):
        B = memory.size(0)
        queries = self.position_queries.expand(B, -1, -1)
        output = self.decoder(queries, memory)
        output = self.norm(output)
        return self.output_proj(output)


class E2E_OCR_NAR(nn.Module):
    def __init__(self, num_classes, hidden_dim=256, max_len=MAX_LEN,
                 num_encoder_layers=3, num_decoder_layers=4, nhead=8, dropout=0.15):
        super().__init__()
        self.max_len = max_len
        self.num_classes = num_classes

        mobilenet = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        self.features = mobilenet.features
        for m in self.features[13].modules():
            if isinstance(m, nn.Conv2d):
                if m.stride == (2, 2) or m.stride == 2:
                    m.stride = 1

        self.cnn_proj = nn.Sequential(
            nn.Linear(960, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout * 0.5)
        )
        self.encoder_pos = LearnedPositionalEncoding(hidden_dim, max_len=512)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim * 2,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        self.decoder = NonAutoregressiveDecoder(
            d_model=hidden_dim, nhead=nhead, num_layers=num_decoder_layers,
            max_len=max_len, num_classes=num_classes, dropout=dropout
        )

    def encode(self, src_img):
        features = self.features(src_img)
        B, C, H, W = features.size()
        features = features.view(B, C, H * W).permute(0, 2, 1)
        src = self.cnn_proj(features)
        src = self.encoder_pos(src)
        memory = self.transformer_encoder(src)
        return memory

    def forward(self, src_img):
        memory = self.encode(src_img)
        logits = self.decoder(memory)
        return logits

    @torch.inference_mode()
    def predict(self, src_img):
        logits = self.forward(src_img)
        return logits.argmax(dim=-1)


# ==========================================
# 2B. KIẾN TRÚC MẠNG SVTRv2 (ICCV 2025)
# ==========================================
class PretrainedSVTRv2AntiOverfit(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        resnet = models.resnet34(weights=None)
        resnet.layer3[0].conv1.stride = (1, 1)
        resnet.layer3[0].downsample[0].stride = (1, 1)
        resnet.layer4[0].conv1.stride = (1, 1)
        resnet.layer4[0].downsample[0].stride = (1, 1)

        self.backbone = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        )
        self.pool = nn.AdaptiveAvgPool2d((1, None))
        encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8, dim_feedforward=1024, dropout=0.3, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        features = self.pool(features).squeeze(2).permute(0, 2, 1)
        out = self.dropout(self.encoder(features))
        return self.classifier(out)


# ==========================================
# 3. TIỀN XỬ LÝ & HẬU XỬ LÝ
# ==========================================
class LetterboxPadding(object):
    def __init__(self, target_size=256):
        self.target_size = target_size

    def __call__(self, img):
        w, h = img.size
        scale = self.target_size / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        new_img = Image.new("RGB", (self.target_size, self.target_size), (0, 0, 0))
        new_img.paste(img, ((self.target_size - new_w) // 2, (self.target_size - new_h) // 2))
        return new_img

ocr_transform = transforms.Compose([
    LetterboxPadding(target_size=256),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

svtr_transform = transforms.Compose([
    transforms.Resize((48, 160)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0], rect[2] = pts[np.argmin(s)], pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1], rect[3] = pts[np.argmin(diff)], pts[np.argmax(diff)]
    return rect

def warp_perspective_plate(image, polygon_points):
    rect = order_points(polygon_points)
    (tl, tr, br, bl) = rect
    width = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
    height = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (width, height))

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

@torch.inference_mode()
def nar_decode(model, image_tensor):
    is_cuda = torch.cuda.is_available()
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=is_cuda):
        pred_indices = model.predict(image_tensor)
        return pred_indices[0]

def decode_nar_output(pred_indices):
    chars = []
    for idx in pred_indices:
        idx_val = idx.item() if torch.is_tensor(idx) else idx
        if idx_val == EOS_IDX: break
        if idx_val == PAD_IDX: continue
        if idx_val in IDX2CHAR and idx_val not in (SOS_IDX,):
            chars.append(IDX2CHAR[idx_val])
    return "".join(chars)

@torch.inference_mode()
def svtr_decode(model, image_tensor):
    logits = model(image_tensor)
    probs = F.softmax(logits, dim=-1)
    preds = torch.argmax(probs, dim=-1)[0].tolist()

    res = []
    prev = SVTR_BLANK_IDX
    for p in preds:
        if p != SVTR_BLANK_IDX and p != prev:
            res.append(SVTR_IDX2CHAR[p])
        prev = p
    return "".join(res)

def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def print_model_info(name, model):
    total, trainable = count_parameters(model)
    print(f"\n{name}")
    print(f"Total params      : {total:,}")
    print(f"Trainable params  : {trainable:,}")
    print(f"Total params (M)  : {total / 1e6:.2f} M")

# ==========================================
# 4. CHẠY BENCHMARK
# ==========================================
if __name__ == "__main__":
    print("🚀 Đang khởi động Benchmark (Custom NAR vs PARSeq vs SVTRv2)...\n")

    try:
        yolo_model = YOLO(YOLO_WEIGHTS_PATH)
        print("✅ Đã nạp YOLOv11")

        # Custom NAR
        nar_model = E2E_OCR_NAR(num_classes=NUM_CLASSES).to(DEVICE)
        nar_model.load_state_dict(torch.load(NAR_WEIGHTS_PATH, map_location=DEVICE, weights_only=True))
        nar_model.eval()
        print("✅ Đã nạp Custom OCR v2 (Non-Autoregressive)")

        # PARSeq
        parseq_model = PARSeq.load_from_checkpoint(PARSEQ_WEIGHTS_PATH).to(DEVICE)
        parseq_model.eval()
        parseq_transform = SceneTextDataModule.get_transform((32, 128))
        print("✅ Đã nạp PARSeq (Fine-tuned)")

        # SVTRv2
        svtr_model = PretrainedSVTRv2AntiOverfit(num_classes=len(SVTR_VOCAB) + 1).to(DEVICE)
        svtr_checkpoint = torch.load(SVTRV2_WEIGHTS_PATH, map_location=DEVICE)
        svtr_model.load_state_dict(svtr_checkpoint['model_state_dict'])
        svtr_model.eval()
        print("✅ Đã nạp SVTRv2 (ICCV 2025)\n")

    except Exception as e:
        print(f"❌ Lỗi nạp mô hình: {e}")
        exit()

    test_files = [f for f in os.listdir(TEST_DIR) if f.endswith(('.jpg', '.png'))]
    total = len(test_files)
    if total == 0:
        print(f"\n🛑 Không tìm thấy ảnh nào trong {TEST_DIR}.")
        exit()

    correct_nar = 0
    correct_parseq = 0
    correct_svtr = 0
    yolo_success_count = 0

    time_yolo = 0.0
    time_nar = 0.0
    time_parseq = 0.0
    time_svtr = 0.0

    print(f"🔍 Bắt đầu quét {total} ảnh (Input là ảnh gốc chụp xe có gắn biển)...\n")

    for filename in tqdm(test_files, desc="Đang đánh giá OCR"):
        img_path = os.path.join(TEST_DIR, filename)
        img = cv2.imread(img_path)
        if img is None: continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gt_text = os.path.splitext(filename)[0].split('_')[0]

        # --- BƯỚC 1: YOLO TÌM VÀ CẮT BIỂN ---
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.perf_counter()

        results = yolo_model(img_rgb, verbose=False)

        if not results or not results[0].masks:
            if torch.cuda.is_available(): torch.cuda.synchronize()
            time_yolo += (time.perf_counter() - t0)
            continue

        polygon = results[0].masks.xy[0]
        contour = np.array(polygon, dtype=np.int32)
        box_float = None

        for eps in np.linspace(0.01, 0.1, 10):
            epsilon = eps * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            if len(approx) == 4:
                box_float = approx.reshape(4, 2).astype(np.float32)
                break

        if box_float is None:
            rect = cv2.minAreaRect(contour)
            box_float = cv2.boxPoints(rect)

        box = np.int32(box_float)
        warped_plate = warp_perspective_plate(img_rgb, box)
        yolo_success_count += 1

        if torch.cuda.is_available(): torch.cuda.synchronize()
        time_yolo += (time.perf_counter() - t0)

        pil_img = Image.fromarray(warped_plate)

        # --- BƯỚC 2: CUSTOM OCR v2 (NAR) ---
        tensor_nar = ocr_transform(pil_img).unsqueeze(0).to(DEVICE)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t_nar = time.perf_counter()

        nar_pred_indices = nar_decode(nar_model, tensor_nar)
        raw_nar = decode_nar_output(nar_pred_indices)
        pred_nar = correct_plate_rules(raw_nar)

        if torch.cuda.is_available(): torch.cuda.synchronize()
        time_nar += (time.perf_counter() - t_nar)

        # --- BƯỚC 3: PARSEQ ---
        tensor_parseq = parseq_transform(pil_img).unsqueeze(0).to(DEVICE)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t_parseq = time.perf_counter()

        with torch.no_grad():
            logits = parseq_model(tensor_parseq)
            pred = logits.softmax(-1)
            label, confidence = parseq_model.tokenizer.decode(pred)
            raw_parseq = label[0]

        pred_parseq = correct_plate_rules(raw_parseq)

        if torch.cuda.is_available(): torch.cuda.synchronize()
        time_parseq += (time.perf_counter() - t_parseq)

        # --- BƯỚC 4: SVTRv2 (ICCV 2025) ---
        tensor_svtr = svtr_transform(pil_img).unsqueeze(0).to(DEVICE)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t_svtr = time.perf_counter()

        raw_svtr = svtr_decode(svtr_model, tensor_svtr)
        pred_svtr = correct_plate_rules(raw_svtr)

        if torch.cuda.is_available(): torch.cuda.synchronize()
        time_svtr += (time.perf_counter() - t_svtr)

        # --- GHI NHẬN ĐIỂM SỐ ---
        if pred_nar == gt_text: correct_nar += 1
        if pred_parseq == gt_text: correct_parseq += 1
        if pred_svtr == gt_text: correct_svtr += 1

    # ==========================================
    # 5. IN BÁO CÁO LOG TRỰC QUAN
    # ==========================================
    yolo_accuracy = (yolo_success_count / total) * 100 if total > 0 else 0

    nar_accuracy = (correct_nar / yolo_success_count) * 100 if yolo_success_count > 0 else 0
    parseq_accuracy = (correct_parseq / yolo_success_count) * 100 if yolo_success_count > 0 else 0
    svtr_accuracy = (correct_svtr / yolo_success_count) * 100 if yolo_success_count > 0 else 0

    avg_yolo_ms = (time_yolo / total) * 1000 if total > 0 else 0
    avg_nar_ms = (time_nar / yolo_success_count) * 1000 if yolo_success_count > 0 else 0
    avg_parseq_ms = (time_parseq / yolo_success_count) * 1000 if yolo_success_count > 0 else 0
    avg_svtr_ms = (time_svtr / yolo_success_count) * 1000 if yolo_success_count > 0 else 0

    print("\n")
    print("=" * 70)
    print(f"📊 KẾT QUẢ BENCHMARK HỆ THỐNG (TỔNG: {total} ẢNH)")
    print("=" * 70)

    print("\n🎯 1. ĐỘ CHÍNH XÁC (ACCURACY)")
    print("-" * 70)
    print(f"[{yolo_success_count}/{total}] YOLOv11 (Cắt biển số)              : {yolo_accuracy:.2f}%")
    print(f"[{correct_nar:4d}/{yolo_success_count}] Custom OCR v2 (NAR - Single Pass)  : {nar_accuracy:.2f}%")
    print(f"[{correct_parseq:4d}/{yolo_success_count}] PARSeq (Fine-tuned)                : {parseq_accuracy:.2f}%")
    print(f"[{correct_svtr:4d}/{yolo_success_count}] SVTRv2 (ICCV 2025)                  : {svtr_accuracy:.2f}%")

    print("\n⚡ 2. HIỆU NĂNG TỐC ĐỘ ĐỌC CROP (SPEED)")
    print("-" * 70)
    print(f"YOLOv11 (Nhận diện & Cắt)              : {avg_yolo_ms:.2f} ms / ảnh")
    print(f"Custom OCR v2 (NAR - 1 forward pass)   : {avg_nar_ms:.2f} ms / ảnh")
    print(f"PARSeq Head                            : {avg_parseq_ms:.2f} ms / ảnh")
    print(f"SVTRv2 Head (CTC)                      : {avg_svtr_ms:.2f} ms / ảnh")

    print("\n📐 3. THÔNG SỐ MÔ HÌNH (MODEL SIZE)")
    print("-" * 70)
    print_model_info("Custom OCR v2 (Non-Autoregressive)", nar_model)
    print_model_info("PARSeq", parseq_model)
    print_model_info("SVTRv2 (Pretrained ResNet34 + CTC)", svtr_model)

    # Tính speedup ratio
    if avg_parseq_ms > 0 and avg_nar_ms > 0 and avg_svtr_ms > 0:
        speedup_nar_vs_parseq = avg_parseq_ms / avg_nar_ms
        speedup_svtr_vs_parseq = avg_parseq_ms / avg_svtr_ms
        print(f"\n🚀 4. SPEEDUP RATIO SO VỚI PARSEQ")
        print(f"-" * 70)
        print(f"Custom v2 (NAR) vs PARSeq  : {speedup_nar_vs_parseq:.2f}x nhanh hơn")
        print(f"SVTRv2 (CTC) vs PARSeq     : {speedup_svtr_vs_parseq:.2f}x nhanh hơn")

    # Accuracy gap
    print(f"\n📈 5. ACCURACY GAP SO VỚI PARSEQ")
    print(f"-" * 70)
    print(f"Custom v2 (NAR) vs PARSeq : {nar_accuracy - parseq_accuracy:+.2f}%")
    print(f"SVTRv2 vs PARSeq          : {svtr_accuracy - parseq_accuracy:+.2f}%")

    # Efficiency metrics
    nar_total_params, _ = count_parameters(nar_model)
    parseq_total_params, _ = count_parameters(parseq_model)
    svtr_total_params, _ = count_parameters(svtr_model)

    if nar_total_params > 0 and parseq_total_params > 0:
        nar_eff = nar_accuracy / (nar_total_params / 1e6)
        parseq_eff = parseq_accuracy / (parseq_total_params / 1e6)
        svtr_eff = svtr_accuracy / (svtr_total_params / 1e6)

        print(f"\n💡 6. EFFICIENCY (Accuracy / Million Params)")
        print(f"-" * 70)
        print(f"Custom v2 (NAR)  : {nar_eff:.2f}% per M params")
        print(f"PARSeq           : {parseq_eff:.2f}% per M params")
        print(f"SVTRv2           : {svtr_eff:.2f}% per M params")

    print("\n" + "=" * 70)