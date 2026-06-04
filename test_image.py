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
# 1. CẤU HÌNH ĐƯỜNG DẪN & TỪ ĐIỂN
# ==========================================
# Chú ý: Đảm bảo đường dẫn file weights chính xác với máy của bạn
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

    # ... (giữ nguyên các hàm cũ của class E2E_AttentionOCR_Large)

    def forward(self, src_img, tgt_seq):
        features = self.features(src_img)
        # Xóa dòng print(features.size()) đi cho đỡ rác console nhé
        batch_size, channels, h, w = features.size()
        features = features.view(batch_size, channels, h * w).permute(0, 2, 1)
        src = self.pos_encoder(self.cnn_proj(features))
        tgt = self.tgt_embedding(tgt_seq) + self.tgt_pos_encoder[:, :tgt_seq.size(1), :]
        tgt_mask = self.generate_square_subsequent_mask(tgt.size(1)).to(src_img.device)
        output = self.transformer(src, tgt, tgt_mask=tgt_mask, tgt_key_padding_mask=(tgt_seq == PAD_IDX))
        return self.fc_out(output)

    # --- THÊM 2 HÀM NÀY ĐỂ TỐI ƯU BEAM SEARCH ---
    def encode(self, src_img):
        """Chạy CNN 1 lần duy nhất để lấy đặc trưng ảnh"""
        features = self.features(src_img)
        batch_size, channels, h, w = features.size()
        features = features.view(batch_size, channels, h * w).permute(0, 2, 1)
        src = self.pos_encoder(self.cnn_proj(features))
        return self.transformer.encoder(src)

    def decode(self, memory, tgt_seq):
        """Chỉ chạy mạng giải mã Transformer Decoder"""
        tgt = self.tgt_embedding(tgt_seq) + self.tgt_pos_encoder[:, :tgt_seq.size(1), :]
        tgt_mask = self.generate_square_subsequent_mask(tgt.size(1)).to(tgt_seq.device)
        output = self.transformer.decoder(tgt, memory, tgt_mask=tgt_mask)
        return self.fc_out(output)


# ==========================================
# 3. TIỀN XỬ LÝ & HẬU XỬ LÝ (CHỐNG BÉO/GẦY CHỮ)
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
    # --- THÊM ĐOẠN NÀY ĐỂ FIX ẢO GIÁC BIỂN 1 DÒNG ---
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


def inpaint_plate_noise(warped_rgb):
    """
    Xóa dấu gạch ngang và dấu chấm bằng thuật toán Inpainting (Nội suy).
    Giúp xóa vết đen mà không để lại đường viền (Edge) làm nhiễu mạng CNN.
    """
    # Chuyển sang ảnh xám để phân ngưỡng
    gray = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    # Tạo một mặt nạ (mask) rỗng
    mask = np.zeros(gray.shape, dtype=np.uint8)

    # Tìm các đường viền của ký tự
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = gray.shape

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)

        # Nhận diện dấu gạch ngang (-): Lùn, rộng ngang, không nằm sát mép trên/dưới
        is_dash = (h < 0.3 * h_img) and (w > 1.2 * h) and (y > 0.1 * h_img) and (y < 0.9 * h_img)

        # Nhận diện dấu chấm (.): Kích thước nhỏ, nằm ở nửa dưới biển
        is_dot = (h < 0.2 * h_img) and (w < 0.15 * w_img) and (y > 0.4 * h_img)

        if is_dash or is_dot:
            # Tô màu TRẮNG lên mask ở vị trí dấu gạch ngang (phình ra 2 pixel để bao trọn vệt đen)
            cv2.rectangle(mask, (x - 2, y - 2), (x + w + 2, y + h + 2), 255, -1)

    # Dùng thuật toán TELEA để nội suy lấp đầy vùng mask dựa trên kết cấu nền xung quanh
    cleaned_rgb = cv2.inpaint(warped_rgb, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    return cleaned_rgb


@torch.inference_mode()
def beam_search_decode(model, image_tensor, beam_width=3):
    with torch.autocast(device_type='cuda', dtype=torch.float16):
        # 1. Trích xuất đặc trưng ĐÚNG 1 LẦN
        memory = model.encode(image_tensor)

        seq = torch.tensor([[SOS_IDX]], dtype=torch.long, device=DEVICE)
        beams = [(seq, 0.0)]
        for _ in range(MAX_LEN):
            new_beams = []
            for s, score in beams:
                if s[0, -1].item() == EOS_IDX:
                    new_beams.append((s, score))
                    continue

                # 2. CHỈ GỌI BỘ DECODE BÊN TRONG VÒNG LẶP
                logits = model.decode(memory, s)

                log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
                topk_probs, topk_idx = torch.topk(log_probs, beam_width, dim=-1)
                for i in range(beam_width):
                    new_seq = torch.cat([s, topk_idx[0, i].unsqueeze(0).unsqueeze(0)], dim=1)
                    new_beams.append((new_seq, score + topk_probs[0, i].item()))
            beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:beam_width]
            if all(b[0][0, -1].item() == EOS_IDX for b in beams): break
        return beams[0][0]

def main():
    INPUT_PATH = "test_data/test_image/1.jpg"
    print("🚀 Đang tải mô hình AI vào bộ nhớ...")
    try:
        yolo_model = YOLO(YOLO_WEIGHTS_PATH)
        ocr_model = E2E_AttentionOCR_Large(num_chars=NUM_CLASSES).to(DEVICE)
        ocr_model.load_state_dict(torch.load(OCR_WEIGHTS_PATH, map_location=DEVICE, weights_only=True))
        ocr_model.eval()
        print("✅ Tải mô hình thành công!\n")
    except Exception as e:
        print(f"❌ Lỗi khi tải mô hình: {e}")
        return

    while True:
        print("-" * 50)
        img_path = INPUT_PATH.strip('"').strip("'")

        if not os.path.exists(img_path):
            print(f"❌ Không tìm thấy file ảnh tại: {img_path}")
            break

        print("🔍 Đang xử lý...")
        img = cv2.imread(img_path)

        if img is None:
            print(f"❌ Lỗi: Không thể đọc được file ảnh {img_path}.")
            break

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_display = img.copy()

        # 1. Tìm biển số bằng YOLO
        results = yolo_model(img_rgb, verbose=False)

        if not results or not results[0].masks:
            print("⚠️ YOLO không tìm thấy biển số nào trong ảnh này.")
        else:
            masks = results[0].masks.xy
            plate_count = 0

            for polygon in masks:
                if len(polygon) < 3: continue

                # --- BẮT ĐẦU ĐOẠN SĂN TÌM 4 GÓC 3D MỚI ---
                # 1. Chuyển contour về định dạng số nguyên chuẩn
                contour = np.array(polygon, dtype=np.int32)

                # 2. Thuật toán săn tìm chính xác 4 góc (True Perspective Fix)
                box = None
                # Quét thử các hệ số làm mượt từ nhỏ đến lớn để ép mask về đúng 1 tứ giác (4 đỉnh)
                for eps in np.linspace(0.01, 0.1, 10):
                    epsilon = eps * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    if len(approx) == 4:
                        box = approx.reshape(4, 2).astype(np.float32)
                        break  # Dừng lại ngay khi tìm thấy 4 góc

                # Nếu mask bị rách quá nặng không thể bóp về 4 góc, đành dùng minAreaRect làm phương án dự phòng
                if box is None:
                    rect = cv2.minAreaRect(contour)
                    box = cv2.boxPoints(rect)

                # Ép kiểu riêng 1 biến thành int32 để CHUYÊN DÙNG CHO HÀM VẼ KHUNG XANH
                box_int = np.int32(box)
                # --- KẾT THÚC ĐOẠN MỚI ---

                try:
                    # 2. Cắt và nắn phẳng biển số (Dùng box số thực để nắn)
                    warped_plate = warp_perspective_plate(img_rgb, box)

                    # 🛠 THÊM CHỨC NĂNG DEBUG CROP:
                    warped_bgr = cv2.cvtColor(warped_plate, cv2.COLOR_RGB2BGR)
                    h_c, w_c = warped_bgr.shape[:2]
                    # Phóng to một chút để dễ nhìn
                    debug_scale = 300 / max(w_c, h_c) if max(w_c, h_c) > 0 else 1
                    warped_bgr_resized = cv2.resize(warped_bgr, (int(w_c * debug_scale), int(h_c * debug_scale)))
                    cv2.imshow(f"DEBUG CROP - Bien so {plate_count + 1}", warped_bgr_resized)

                    # 3. Đọc chữ (OCR)
                    pil_img = Image.fromarray(warped_plate)
                    tensor_img = ocr_transform(pil_img).unsqueeze(0).to(DEVICE)
                    debug_tensor = tensor_img[0].cpu().clone()

                    # Un-normalize (Đảo ngược quá trình Normalize chuẩn ImageNet)
                    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                    debug_tensor = debug_tensor * std + mean

                    # Chuyển đổi định dạng từ (Channels, Height, Width) sang (Height, Width, Channels)
                    debug_numpy = debug_tensor.permute(1, 2, 0).numpy()

                    # Scale giá trị pixel về lại dải 0-255 và ép kiểu uint8
                    debug_numpy = np.clip(debug_numpy, 0, 1) * 255.0
                    debug_numpy = debug_numpy.astype(np.uint8)

                    # Chuyển từ RGB sang BGR để OpenCV hiển thị đúng màu
                    debug_bgr = cv2.cvtColor(debug_numpy, cv2.COLOR_RGB2BGR)
                    cv2.imshow(f"DEBUG MODEL INPUT - Bien so {plate_count + 1}", debug_bgr)
                    best_seq_tensor = beam_search_decode(ocr_model, tensor_img, beam_width=BEAM_WIDTH)
                    pred_seq = best_seq_tensor.cpu().numpy()[0]
                    raw_custom = "".join(
                        [IDX2CHAR[idx] for idx in pred_seq[1:] if idx not in (SOS_IDX, PAD_IDX, EOS_IDX)])
                    final_text = correct_plate_rules(raw_custom)

                    plate_count += 1
                    print(f"🎯 Biển số thứ {plate_count}: {final_text}")

                    # 4. Vẽ Bounding Box và Text (Dùng box_int số nguyên để vẽ)
                    cv2.polylines(img_display, [box_int], isClosed=True, color=(0, 255, 0), thickness=3)
                    text_x = min([p[0] for p in box_int])
                    text_y = min([p[1] for p in box_int]) - 10

                    (w, h), _ = cv2.getTextSize(final_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
                    cv2.rectangle(img_display, (text_x, text_y - h - 5), (text_x + w, text_y + 5), (0, 0, 0), -1)
                    cv2.putText(img_display, final_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255),
                                2, cv2.LINE_AA)

                except Exception as e:
                    print(f"⚠️ Lỗi khi xử lý biển số {plate_count}: {e}")

        # Tính toán lại kích thước hiển thị nếu ảnh gốc quá to
        max_display_height = 800
        if img_display.shape[0] > max_display_height:
            scale_ratio = max_display_height / img_display.shape[0]
            new_width = int(img_display.shape[1] * scale_ratio)
            img_display = cv2.resize(img_display, (new_width, max_display_height))

        # Hiển thị kết quả chính
        cv2.imshow("Ket qua Nhan dien (Nhan 'q' de thoat, phim khac de thu lai)", img_display)

        # Đợi phím bấm
        key = cv2.waitKey(0) & 0xFF
        cv2.destroyAllWindows()

        if key == ord('q') or key == ord('Q'):
            print("👋 Đã thoát chương trình.")
            break


if __name__ == "__main__":
    main()
