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
from ultralytics import YOLO

warnings.filterwarnings("ignore")

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & THAM SỐ
# ==========================================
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
# 2. KIẾN TRÚC MẠNG CUSTOM OCR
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
        # Chạy CNN 1 lần duy nhất cho mỗi khung hình
        features = self.features(src_img)
        batch_size, channels, h, w = features.size()
        features = features.view(batch_size, channels, h * w).permute(0, 2, 1)
        src = self.pos_encoder(self.cnn_proj(features))
        # Lấy bộ nhớ đặc trưng từ Transformer Encoder
        return self.transformer.encoder(src)

    def decode(self, memory, tgt_seq):
        # Bộ giải mã chạy nhẹ nhàng bằng memory đã tính
        tgt = self.tgt_embedding(tgt_seq) + self.tgt_pos_encoder[:, :tgt_seq.size(1), :]
        tgt_mask = self.generate_square_subsequent_mask(tgt.size(1)).to(tgt_seq.device)
        output = self.transformer.decoder(tgt, memory, tgt_mask=tgt_mask)
        return self.fc_out(output)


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
    # Khởi tạo ma trận chứa 4 điểm theo thứ tự chuẩn: [TL, TR, BR, BL]
    rect = np.zeros((4, 2), dtype="float32")

    # Bước 1: Sắp xếp 4 điểm theo trục X (từ trái qua phải)
    xSorted = pts[np.argsort(pts[:, 0]), :]

    # Bước 2: Tách ra 2 điểm ngoài cùng bên trái và 2 điểm bên phải
    leftMost = xSorted[:2, :]
    rightMost = xSorted[2:, :]

    # Bước 3: Sắp xếp 2 điểm bên trái theo trục Y (từ trên xuống dưới)
    # Điểm y nhỏ hơn là Top-Left, y lớn hơn là Bottom-Left
    leftMost = leftMost[np.argsort(leftMost[:, 1]), :]
    (tl, bl) = leftMost

    # Bước 4: Tương tự với 2 điểm bên phải để tìm Top-Right và Bottom-Right
    rightMost = rightMost[np.argsort(rightMost[:, 1]), :]
    (tr, br) = rightMost

    rect[0] = tl
    rect[1] = tr
    rect[2] = br
    rect[3] = bl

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
    # --- ĐOẠN CẦN THÊM ĐỂ FIX ẢO GIÁC BIỂN 1 DÒNG ---
    # Nếu dài 9 ký tự, có mã tỉnh (chữ ở index 2) và bị dư số ở index 3
    if len(ai_text) == 9 and ai_text[2].isalpha() and ai_text[3].isdigit():
        ai_text = ai_text[:3] + ai_text[4:]

    # Nếu chuỗi quá ngắn hoặc quá dài, trả về nguyên bản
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
        # Tính đặc trưng ảnh ĐÚNG 1 LẦN
        memory = model.encode(image_tensor)

        seq = torch.tensor([[SOS_IDX]], dtype=torch.long, device=DEVICE)
        beams = [(seq, 0.0)]
        for _ in range(MAX_LEN):
            new_beams = []
            for s, score in beams:
                if s[0, -1].item() == EOS_IDX:
                    new_beams.append((s, score))
                    continue
                # CHỈ GỌI DECODE TRONG VÒNG LẶP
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
# 4. CHẠY PIPELINE TRỰC TIẾP TỪ CAMERA
# ==========================================
if __name__ == "__main__":
    print("🚀 Đang tải mô hình AI...")
    yolo_model = YOLO(YOLO_WEIGHTS_PATH)
    ocr_model = E2E_AttentionOCR_Large(num_chars=NUM_CLASSES).to(DEVICE)
    ocr_model.load_state_dict(torch.load(OCR_WEIGHTS_PATH, map_location=DEVICE, weights_only=True))
    ocr_model.eval()
    print("✅ Sẵn sàng!")

    # ---------------------------------------------------------
    # CHỌN NGUỒN VIDEO
    # ---------------------------------------------------------
    # 1. Để dùng Webcam Laptop:
    video_source = 0

    # 2. Để dùng Camera Tapo C200 (Bỏ comment dòng dưới và nhập đúng thông tin):
    # video_source = "rtsp://admin:matkhau123@192.168.1.100:554/stream1"

    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print("❌ Không thể kết nối tới Camera. Vui lòng kiểm tra lại cấu hình!")
        exit()

    print("🎥 Bắt đầu truyền phát luồng video... (Nhấn 'q' để thoát)")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Mất tín hiệu từ Camera.")
            break

        # Resize lại khung hình nếu nó quá to (để tránh giật lag khi show lên màn hình)
        # Giữ lại frame gốc để xử lý AI cho nét, chỉ dùng frame_display để vẽ
        frame_display = frame.copy()
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 1. CHẠY YOLO TÌM BIỂN SỐ
        results = yolo_model(img_rgb, verbose=False)

        if results and results[0].masks:
            # Nếu có nhiều biển số trong 1 khung hình, ta lặp qua từng biển
            masks = results[0].masks.xy
            for polygon in masks:
                if len(polygon) < 3: continue  # Bỏ qua nhiễu

                contour = np.array(polygon, dtype=np.int32)
                box_float = None

                # Quét tìm chính xác 4 đỉnh thực sự của biển số (kể cả khi bị xô lệch thành hình thang)
                for eps in np.linspace(0.01, 0.1, 10):
                    epsilon = eps * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    if len(approx) == 4:
                        box_float = approx.reshape(4, 2).astype(np.float32)
                        break

                # Nếu YOLO cắt mask quá nhiễu, không nặn ra được 4 góc thì mới dùng minAreaRect làm dự phòng
                if box_float is None:
                    rect = cv2.minAreaRect(contour)
                    box_float = cv2.boxPoints(rect)

                # Ép về int32 và giữ nguyên tên biến 'box' để các dòng code vẽ (cv2.polylines) bên dưới không bị lỗi
                box = np.int32(box_float)
                try:
                    # 2. CẮT VÀ NẮN BIỂN SỐ
                    warped_plate = warp_perspective_plate(img_rgb, box)

                    # 3. CHẠY OCR
                    pil_img = Image.fromarray(warped_plate)
                    tensor_img = ocr_transform(pil_img).unsqueeze(0).to(DEVICE)

                    best_seq_tensor = beam_search_decode(ocr_model, tensor_img, beam_width=BEAM_WIDTH)
                    pred_seq = best_seq_tensor.cpu().numpy()[0]
                    raw_custom = "".join(
                        [IDX2CHAR[idx] for idx in pred_seq[1:] if idx not in (SOS_IDX, PAD_IDX, EOS_IDX)])
                    final_text = correct_plate_rules(raw_custom)

                    # 4. VẼ LÊN KHUNG HÌNH (Bounding Box + Text)
                    cv2.polylines(frame_display, [box], isClosed=True, color=(0, 255, 0), thickness=2)

                    # Lấy tọa độ góc trên cùng để in chữ
                    text_x = min([p[0] for p in box])
                    text_y = min([p[1] for p in box]) - 10

                    # Vẽ nền đen cho chữ dễ đọc
                    (w, h), _ = cv2.getTextSize(final_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
                    cv2.rectangle(frame_display, (text_x, text_y - h - 5), (text_x + w, text_y + 5), (0, 0, 0), -1)

                    # In kết quả OCR màu xanh lam sáng
                    cv2.putText(frame_display, final_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0),
                                2, cv2.LINE_AA)

                except Exception as e:
                    # Bỏ qua lỗi nắn ảnh (nếu ma trận bị suy biến)
                    pass

        # Hiển thị kết quả Real-time
        cv2.imshow("Live LPR Pipeline (YOLO + Transformer 2D)", frame_display)

        # Nhấn phím 'q' để thoát
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Dọn dẹp bộ nhớ sau khi tắt
    cap.release()
    cv2.destroyAllWindows()
