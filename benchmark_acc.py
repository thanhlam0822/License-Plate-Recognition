import os
import cv2
import logging
import math
import numpy as np

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import warnings
from PIL import Image

# Thư viện SOTA
from paddleocr import TextRecognition
from torchvision import transforms
from tqdm import tqdm
from ultralytics import YOLO

# --- THÊM THƯ VIỆN PARSEQ VỪA CÀI ---
from strhub.models.parseq.system import PARSeq
from strhub.data.module import SceneTextDataModule

warnings.filterwarnings("ignore")
logging.getLogger("ppocr").setLevel(logging.ERROR)

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & TỪ ĐIỂN
# ==========================================
TEST_DIR = r"C:\Users\Admin\IdeaProjects\lp_dataset\Dataset_Benchmark_EndToEnd\Hard_Geometry"

YOLO_WEIGHTS_PATH = "model/yolov11/best.pt"
OCR_WEIGHTS_PATH = "model/yolov11/best_e2e_large.pth"
NAR_WEIGHTS_PATH = "model/nar/best_nar_ocr.pth"  # MODEL MỚI (NAR)
PARSEQ_WEIGHTS_PATH = "model/parseq/best_model.ckpt"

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

# ==========================================
# 2. KIẾN TRÚC MẠNG CUSTOM OCR CŨ (Autoregressive)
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
# 2B. KIẾN TRÚC MẠNG NAR OCR MỚI (Non-Autoregressive)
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
def greedy_decode(model, image_tensor):
    """Decode tuần tự cho model cũ (Autoregressive) - loop MAX_LEN lần"""
    is_cuda = torch.cuda.is_available()
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=is_cuda):
        memory = model.encode(image_tensor)
        seq = torch.tensor([[SOS_IDX]], dtype=torch.long, device=DEVICE)
        for _ in range(MAX_LEN):
            logits = model.decode(memory, seq)
            next_word = logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
            seq = torch.cat([seq, next_word], dim=1)
            if next_word.item() == EOS_IDX:
                break
        return seq[0]

@torch.inference_mode()
def nar_decode(model, image_tensor):
    """Decode song song cho model NAR - CHỈ 1 FORWARD PASS"""
    is_cuda = torch.cuda.is_available()
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=is_cuda):
        pred_indices = model.predict(image_tensor)  # (1, MAX_LEN)
        return pred_indices[0]  # (MAX_LEN,)

def decode_nar_output(pred_indices):
    """Giải mã output của NAR model thành chuỗi ký tự"""
    chars = []
    for idx in pred_indices:
        idx_val = idx.item() if torch.is_tensor(idx) else idx
        if idx_val == EOS_IDX:
            break
        if idx_val == PAD_IDX:
            continue
        if idx_val in IDX2CHAR and idx_val not in (SOS_IDX,):
            chars.append(IDX2CHAR[idx_val])
    return "".join(chars)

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
# 4. CHẠY BENCHMARK (4 MÔ HÌNH OCR)
# ==========================================
if __name__ == "__main__":
    print("🚀 Đang khởi động Benchmark (Custom AR vs Custom NAR vs PaddleOCR vs PARSeq)...\n")

    try:
        yolo_model = YOLO(YOLO_WEIGHTS_PATH)
        print("✅ Đã nạp YOLOv11")

        # Model cũ (Autoregressive)
        ocr_model = E2E_AttentionOCR_Large(num_chars=NUM_CLASSES).to(DEVICE)
        ocr_model.load_state_dict(torch.load(OCR_WEIGHTS_PATH, map_location=DEVICE, weights_only=True))
        ocr_model.eval()
        print("✅ Đã nạp Custom OCR v1 (Autoregressive - Greedy Decode)")

        # Model mới (Non-Autoregressive)
        nar_model = E2E_OCR_NAR(num_classes=NUM_CLASSES).to(DEVICE)
        nar_model.load_state_dict(torch.load(NAR_WEIGHTS_PATH, map_location=DEVICE, weights_only=True))
        nar_model.eval()
        print("✅ Đã nạp Custom OCR v2 (Non-Autoregressive - Single Pass)")

        # PaddleOCR
        device_str = "gpu" if torch.cuda.is_available() else "cpu"
        sota_ocr = TextRecognition(device=device_str)
        print("✅ Đã nạp SOTA Baseline (PaddleOCR)")

        # PARSeq
        parseq_model = PARSeq.load_from_checkpoint(PARSEQ_WEIGHTS_PATH).to(DEVICE)
        parseq_model.eval()
        parseq_transform = SceneTextDataModule.get_transform((32, 128))
        print("✅ Đã nạp PARSeq (Fine-tuned)\n")

    except Exception as e:
        print(f"❌ Lỗi nạp mô hình: {e}")
        exit()

    test_files = [f for f in os.listdir(TEST_DIR) if f.endswith(('.jpg', '.png'))]
    total = len(test_files)
    if total == 0:
        print(f"\n🛑 Không tìm thấy ảnh nào trong {TEST_DIR}.")
        exit()

    correct_custom = 0
    correct_nar = 0
    correct_paddle = 0
    correct_parseq = 0
    yolo_success_count = 0

    time_yolo = 0.0
    time_custom = 0.0
    time_nar = 0.0
    time_paddle = 0.0
    time_parseq = 0.0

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

        # Chuẩn bị ảnh
        pil_img = Image.fromarray(warped_plate)
        tensor_img = ocr_transform(pil_img).unsqueeze(0).to(DEVICE)

        # --- BƯỚC 2: CUSTOM OCR v1 (Autoregressive) ---
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t1 = time.perf_counter()

        best_seq_tensor = greedy_decode(ocr_model, tensor_img)
        pred_seq = best_seq_tensor.cpu().numpy()
        raw_custom = "".join([IDX2CHAR[idx] for idx in pred_seq[1:] if idx not in (SOS_IDX, PAD_IDX, EOS_IDX)])
        pred_custom = correct_plate_rules(raw_custom)

        if torch.cuda.is_available(): torch.cuda.synchronize()
        time_custom += (time.perf_counter() - t1)

        # --- BƯỚC 3: CUSTOM OCR v2 (Non-Autoregressive) ---
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t_nar = time.perf_counter()

        nar_pred_indices = nar_decode(nar_model, tensor_img)
        raw_nar = decode_nar_output(nar_pred_indices)
        pred_nar = correct_plate_rules(raw_nar)

        if torch.cuda.is_available(): torch.cuda.synchronize()
        time_nar += (time.perf_counter() - t_nar)

        # --- BƯỚC 4: PADDLE-OCR ---
        warped_bgr = cv2.cvtColor(warped_plate, cv2.COLOR_RGB2BGR)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t2 = time.perf_counter()

        sota_result = sota_ocr.predict(input=warped_bgr)
        pred_paddle = "UNKNOWN"
        if sota_result and len(sota_result) > 0:
            res = sota_result[0]
            if hasattr(res, 'rec_text'): raw_sota = res.rec_text
            elif isinstance(res, dict) and 'rec_text' in res: raw_sota = res['rec_text']
            else: raw_sota = str(res)
            pred_paddle = correct_plate_rules("".join(e for e in raw_sota if e.isalnum()).upper())

        if torch.cuda.is_available(): torch.cuda.synchronize()
        time_paddle += (time.perf_counter() - t2)

        # --- BƯỚC 5: PARSEQ ---
        tensor_parseq = parseq_transform(pil_img).unsqueeze(0).to(DEVICE)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t3 = time.perf_counter()

        with torch.no_grad():
            logits = parseq_model(tensor_parseq)
            pred = logits.softmax(-1)
            label, confidence = parseq_model.tokenizer.decode(pred)
            raw_parseq = label[0]

        pred_parseq = correct_plate_rules(raw_parseq)

        if torch.cuda.is_available(): torch.cuda.synchronize()
        time_parseq += (time.perf_counter() - t3)

        # --- GHI NHẬN ĐIỂM SỐ ---
        if pred_custom == gt_text: correct_custom += 1
        if pred_nar == gt_text: correct_nar += 1
        if pred_paddle == gt_text: correct_paddle += 1
        if pred_parseq == gt_text: correct_parseq += 1

    # ==========================================
    # 5. IN BÁO CÁO LOG TRỰC QUAN
    # ==========================================
    yolo_accuracy = (yolo_success_count / total) * 100 if total > 0 else 0

    custom_accuracy = (correct_custom / yolo_success_count) * 100 if yolo_success_count > 0 else 0
    nar_accuracy = (correct_nar / yolo_success_count) * 100 if yolo_success_count > 0 else 0
    paddle_accuracy = (correct_paddle / yolo_success_count) * 100 if yolo_success_count > 0 else 0
    parseq_accuracy = (correct_parseq / yolo_success_count) * 100 if yolo_success_count > 0 else 0

    avg_yolo_ms = (time_yolo / total) * 1000 if total > 0 else 0
    avg_custom_ms = (time_custom / yolo_success_count) * 1000 if yolo_success_count > 0 else 0
    avg_nar_ms = (time_nar / yolo_success_count) * 1000 if yolo_success_count > 0 else 0
    avg_paddle_ms = (time_paddle / yolo_success_count) * 1000 if yolo_success_count > 0 else 0
    avg_parseq_ms = (time_parseq / yolo_success_count) * 1000 if yolo_success_count > 0 else 0

    print("\n")
    print("=" * 70)
    print(f"📊 KẾT QUẢ BENCHMARK HỆ THỐNG (TỔNG: {total} ẢNH)")
    print("=" * 70)

    print("\n🎯 1. ĐỘ CHÍNH XÁC (ACCURACY)")
    print("-" * 70)
    print(f"[{yolo_success_count}/{total}] YOLOv11 (Cắt biển số)              : {yolo_accuracy:.2f}%")
    print(f"[{correct_custom:4d}/{yolo_success_count}] Custom OCR v1 (AR - Greedy)        : {custom_accuracy:.2f}%")
    print(f"[{correct_nar:4d}/{yolo_success_count}] Custom OCR v2 (NAR - Single Pass)  : {nar_accuracy:.2f}%")
    print(f"[{correct_paddle:4d}/{yolo_success_count}] PaddleOCR 3.x                      : {paddle_accuracy:.2f}%")
    print(f"[{correct_parseq:4d}/{yolo_success_count}] PARSeq (Fine-tuned)                : {parseq_accuracy:.2f}%")

    print("\n⚡ 2. HIỆU NĂNG TỐC ĐỘ ĐỌC CROP (SPEED)")
    print("-" * 70)
    print(f"YOLOv11 (Nhận diện & Cắt)              : {avg_yolo_ms:.2f} ms / ảnh")
    print(f"Custom OCR v1 (AR - Loop {MAX_LEN} steps)   : {avg_custom_ms:.2f} ms / ảnh")
    print(f"Custom OCR v2 (NAR - 1 forward pass)   : {avg_nar_ms:.2f} ms / ảnh")
    print(f"PaddleOCR Head                         : {avg_paddle_ms:.2f} ms / ảnh")
    print(f"PARSeq Head                            : {avg_parseq_ms:.2f} ms / ảnh")

    print("\n📐 3. THÔNG SỐ MÔ HÌNH (MODEL SIZE)")
    print("-" * 70)
    print_model_info("Custom OCR v1 (Autoregressive)", ocr_model)
    print_model_info("Custom OCR v2 (Non-Autoregressive)", nar_model)
    print_model_info("PARSeq", parseq_model)

    # Tính speedup ratio
    if avg_parseq_ms > 0 and avg_nar_ms > 0:
        speedup_vs_parseq = avg_parseq_ms / avg_nar_ms
        speedup_vs_ar = avg_custom_ms / avg_nar_ms
        print(f"\n🚀 4. SPEEDUP RATIO")
        print(f"-" * 70)
        print(f"NAR vs AR (model cũ)  : {speedup_vs_ar:.2f}x nhanh hơn")
        print(f"NAR vs PARSeq         : {speedup_vs_parseq:.2f}x nhanh hơn")

    # Tính accuracy gap
    print(f"\n📈 5. ACCURACY GAP SO VỚI PARSEQ")
    print(f"-" * 70)
    print(f"Custom v1 (AR) vs PARSeq  : {custom_accuracy - parseq_accuracy:+.2f}%")
    print(f"Custom v2 (NAR) vs PARSeq : {nar_accuracy - parseq_accuracy:+.2f}%")
    print(f"PaddleOCR vs PARSeq       : {paddle_accuracy - parseq_accuracy:+.2f}%")

    # Efficiency metrics
    nar_total_params, _ = count_parameters(nar_model)
    parseq_total_params, _ = count_parameters(parseq_model)
    if nar_total_params > 0 and parseq_total_params > 0:
        nar_efficiency = nar_accuracy / (nar_total_params / 1e6)  # Acc per M params
        parseq_efficiency = parseq_accuracy / (parseq_total_params / 1e6)
        print(f"\n💡 6. EFFICIENCY (Accuracy / Million Params)")
        print(f"-" * 70)
        print(f"Custom v2 (NAR)  : {nar_efficiency:.2f}% per M params")
        print(f"PARSeq           : {parseq_efficiency:.2f}% per M params")
        print(f"→ NAR hiệu quả hơn {nar_efficiency/parseq_efficiency:.2f}x so với PARSeq trên mỗi triệu tham số")

    print("\n" + "=" * 70)