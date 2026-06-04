import os
import cv2
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import warnings
from PIL import Image
from torchvision import transforms
import torchvision.models as models
from tqdm import tqdm
from ultralytics import YOLO

# Khai báo thư viện SOTA Baseline
from paddleocr import PaddleOCR
import logging

warnings.filterwarnings("ignore")
logging.getLogger("ppocr").setLevel(logging.ERROR)

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & TỪ ĐIỂN
# ==========================================
TEST_DIR = r"C:\Users\Admin\IdeaProjects\lp_dataset\Dataset_Benchmark_EndToEnd\Hard_Geometry"

YOLO_WEIGHTS_PATH = "model/yolov11/best.pt"
OCR_WEIGHTS_PATH = "model/yolov11/best_e2e_large.pth"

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
BEAM_WIDTH = 3


# ==========================================
# 2. KIẾN TRÚC MẠNG CUSTOM OCR (TRUE 2D TRANSFORMER)
# ==========================================
class TruePositionalEncoding2D(nn.Module):
    def __init__(self, d_model, height=16, width=16):
        super(TruePositionalEncoding2D, self).__init__()
        pe = torch.zeros(height, width, d_model)
        d_half = d_model // 2
        div_term = torch.exp(torch.arange(0, d_half, 2).float() * (-math.log(10000.0) / d_half))
        pos_y = torch.arange(0, height).unsqueeze(1)
        pe_y = torch.zeros(height, d_half)
        pe_y[:, 0::2] = torch.sin(pos_y * div_term)
        pe_y[:, 1::2] = torch.cos(pos_y * div_term)
        pos_x = torch.arange(0, width).unsqueeze(1)
        pe_x = torch.zeros(width, d_half)
        pe_x[:, 0::2] = torch.sin(pos_x * div_term)
        pe_x[:, 1::2] = torch.cos(pos_x * div_term)
        for i in range(height):
            for j in range(width):
                pe[i, j, :d_half] = pe_y[i]
                pe[i, j, d_half:] = pe_x[j]
        self.register_buffer('pe', pe.view(1, height * width, d_model))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class E2E_AttentionOCR_Large(nn.Module):
    def __init__(self, num_chars, hidden_dim=256):
        super(E2E_AttentionOCR_Large, self).__init__()
        mobilenet = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        self.features = mobilenet.features
        for m in self.features[13].modules():
            if isinstance(m, nn.Conv2d):
                if m.stride == (2, 2) or m.stride == 2: m.stride = 1
        self.cnn_proj = nn.Linear(960, hidden_dim)
        self.pos_encoder = TruePositionalEncoding2D(hidden_dim, height=16, width=16)
        self.tgt_embedding = nn.Embedding(num_chars, hidden_dim)
        self.tgt_pos_encoder = nn.Parameter(torch.randn(1, MAX_LEN + 2, hidden_dim))
        self.transformer = nn.Transformer(
            d_model=hidden_dim, nhead=8, num_encoder_layers=4, num_decoder_layers=4,
            dim_feedforward=512, dropout=0.2, batch_first=True
        )
        self.fc_out = nn.Linear(hidden_dim, num_chars)

    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        return mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))

    def forward(self, src_img, tgt_seq):
        features = self.features(src_img)
        batch_size, channels, h, w = features.size()
        features = features.view(batch_size, channels, h * w).permute(0, 2, 1)
        src = self.pos_encoder(self.cnn_proj(features))
        tgt = self.tgt_embedding(tgt_seq) + self.tgt_pos_encoder[:, :tgt_seq.size(1), :]
        tgt_mask = self.generate_square_subsequent_mask(tgt.size(1)).to(src_img.device)
        output = self.transformer(src, tgt, tgt_mask=tgt_mask, tgt_key_padding_mask=(tgt_seq == PAD_IDX))
        return self.fc_out(output)

    def encode(self, src_img):
        features = self.features(src_img)
        batch_size, channels, h, w = features.size()
        features = features.view(batch_size, channels, h * w).permute(0, 2, 1)
        src = self.pos_encoder(self.cnn_proj(features))
        return self.transformer.encoder(src)

    def decode(self, memory, tgt_seq):
        tgt = self.tgt_embedding(tgt_seq) + self.tgt_pos_encoder[:, :tgt_seq.size(1), :]
        tgt_mask = self.generate_square_subsequent_mask(tgt.size(1)).to(tgt_seq.device)
        output = self.transformer.decoder(tgt, memory, tgt_mask=tgt_mask)
        return self.fc_out(output)


# ==========================================
# 3. TIỀN XỬ LÝ (LETTERBOX & WARP) & HẬU XỬ LÝ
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
def beam_search_decode(model, image_tensor, beam_width=3):
    with torch.autocast(device_type='cuda', dtype=torch.float16):
        memory = model.encode(image_tensor)
        seq = torch.tensor([[SOS_IDX]], dtype=torch.long, device=DEVICE)
        beams = [(seq, 0.0)]
        for _ in range(MAX_LEN):
            new_beams = []
            for s, score in beams:
                if s[0, -1].item() == EOS_IDX:
                    new_beams.append((s, score))
                    continue
                logits = model.decode(memory, s)
                log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
                topk_probs, topk_idx = torch.topk(log_probs, beam_width, dim=-1)
                for i in range(beam_width):
                    new_seq = torch.cat([s, topk_idx[0, i].unsqueeze(0).unsqueeze(0)], dim=1)
                    new_beams.append((new_seq, score + topk_probs[0, i].item()))
            beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:beam_width]
            if all(b[0][0, -1].item() == EOS_IDX for b in beams): break
        return beams[0][0]


# ==========================================
# 4. CHẠY BENCHMARK TOÀN TUYẾN (E2E)
# ==========================================
if __name__ == "__main__":
    print("🚀 Đang khởi động hệ thống Benchmark E2E...\n")

    parseq_transform = transforms.Compose([
        transforms.Resize((32, 128), transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(0.5, 0.5)
    ])

    try:
        yolo_model = YOLO(YOLO_WEIGHTS_PATH)
        print("✅ Đã nạp YOLOv11-seg")

        ocr_model = E2E_AttentionOCR_Large(num_chars=NUM_CLASSES).to(DEVICE)
        ocr_model.load_state_dict(torch.load(OCR_WEIGHTS_PATH, map_location=DEVICE, weights_only=True))
        ocr_model.eval()
        print("✅ Đã nạp Custom OCR (MobileNetV3 + True 2D Transformer)")

        sota_ocr = PaddleOCR(use_angle_cls=False, lang='en', show_log=False, use_gpu=False)
        print("✅ Đã nạp SOTA Baseline (PaddleOCR)")

        print("⏳ Đang tải PARSeq từ PyTorch Hub...")
        parseq = torch.hub.load('baudm/parseq', 'parseq', pretrained=True).eval().to(DEVICE)
        print("✅ Đã nạp SOTA Baseline (PARSeq)\n")
    except Exception as e:
        print(f"❌ Lỗi nạp mô hình: {e}")
        exit()

    test_files = [f for f in os.listdir(TEST_DIR) if f.endswith(('.jpg', '.png'))]
    total = len(test_files)
    if total == 0:
        print(f"\n🛑 Không tìm thấy ảnh nào trong {TEST_DIR}.")
        exit()

    correct_custom = 0
    correct_sota = 0
    correct_parseq = 0
    yolo_miss_count = 0

    print(f"🔍 Bắt đầu quét {total} ảnh toàn cảnh...\n")

    for filename in tqdm(test_files, desc="Đang đánh giá OCR Apple-to-Apple"):
        img_path = os.path.join(TEST_DIR, filename)
        img = cv2.imread(img_path)
        if img is None: continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gt_text = os.path.splitext(filename)[0].split('_')[0]

        # --- BƯỚC 1: YOLO TÌM VÀ CẮT BIỂN ---
        results = yolo_model(img_rgb, verbose=False)

        if not results or not results[0].masks:
            yolo_miss_count += 1
            continue

        # Lấy Mask và bẻ phẳng ảnh bằng thuật toán Epsilon (True Perspective Fix)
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

        # --- BƯỚC 2: CUSTOM OCR ĐỌC ẢNH PHẲNG ---
        pil_img = Image.fromarray(warped_plate)
        tensor_img = ocr_transform(pil_img).unsqueeze(0).to(DEVICE)

        best_seq_tensor = beam_search_decode(ocr_model, tensor_img, beam_width=BEAM_WIDTH)
        pred_seq = best_seq_tensor.cpu().numpy()[0]
        raw_custom = "".join([IDX2CHAR[idx] for idx in pred_seq[1:] if idx not in (SOS_IDX, PAD_IDX, EOS_IDX)])
        pred_custom = correct_plate_rules(raw_custom)

        # --- BƯỚC 3: PADDLE-OCR ĐỌC ---
        warped_bgr = cv2.cvtColor(warped_plate, cv2.COLOR_RGB2BGR)
        sota_result = sota_ocr.ocr(warped_bgr, cls=False)

        pred_sota = "UNKNOWN"
        if sota_result and sota_result[0]:
            raw_sota = "".join([line[1][0] for line in sota_result[0]])
            pred_sota = correct_plate_rules("".join(e for e in raw_sota if e.isalnum()).upper())

        # --- BƯỚC 3.5: PARSeq ĐỌC ---
        parseq_tensor = parseq_transform(pil_img).unsqueeze(0).to(DEVICE)
        with torch.inference_mode():
            logits = parseq(parseq_tensor)
            pred = logits.softmax(-1)
            label, _ = parseq.tokenizer.decode(pred)
            raw_parseq = label[0]
            pred_parseq = correct_plate_rules("".join(e for e in raw_parseq if e.isalnum()).upper())

        # --- BƯỚC 4: GHI NHẬN ĐIỂM SỐ ---
        if pred_custom == gt_text: correct_custom += 1
        if pred_sota == gt_text: correct_sota += 1
        if pred_parseq == gt_text: correct_parseq += 1

    # ==========================================
    # 5. IN BÁO CÁO TỔNG KẾT
    # ==========================================
    print("\n\n" + "🔥" * 30)
    print("🏆 BÁO CÁO BENCHMARK TOÀN TUYẾN (END-TO-END)")
    print("🔥" * 30)
    print(f"Tổng số ảnh đưa vào        : {total} ảnh")
    print(f"Số ca YOLO trượt biển      : {yolo_miss_count} ca ({((yolo_miss_count / total) * 100):.2f}%)\n")

    valid_total = total - yolo_miss_count if (total - yolo_miss_count) > 0 else 1

    print("--- HIỆU NĂNG OCR ĐƠN THUẦN (Trừ đi số ca YOLO trượt) ---")
    print(f"Custom OCR (MobileNetV3 2D): {correct_custom}/{valid_total} ({((correct_custom / valid_total) * 100):.2f}%)")
    print(f"PARSeq OCR (ViT)           : {correct_parseq}/{valid_total} ({((correct_parseq / valid_total) * 100):.2f}%)")
    print(f"PaddleOCR                  : {correct_sota}/{valid_total} ({((correct_sota / valid_total) * 100):.2f}%)")

    print("\n--- SO SÁNH END-TO-END TỔNG THỂ (Tính trên Toàn bộ Ảnh) ---")
    print(f"Luồng Custom (YOLO + Warp) : {correct_custom}/{total} ({((correct_custom / total) * 100):.2f}%)")
    print(f"[SOTA Baseline] PARSeq     : {correct_parseq}/{total} ({((correct_parseq / total) * 100):.2f}%)")
    print(f"[SOTA Baseline] PaddleOCR  : {correct_sota}/{total} ({((correct_sota / total) * 100):.2f}%)")
    print("🔥" * 30)