import torch
import torch.nn as nn
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. CẤU HÌNH & KHỞI TẠO MODEL
# ==========================================
# Lưu ý: Bộ CHARS này phải Y HỆT lúc train (có thêm R, Q)
CHARS = "0123456789ABCDEFGHKLMNPSTUVXYZRQ"
CHAR_DICT = {char: i for i, char in enumerate(CHARS)}
INDEX_DICT = {i: char for i, char in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1
IMG_SIZE = (94, 24)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- ĐỊNH NGHĨA LẠI KIẾN TRÚC MODEL (Copy y nguyên lúc train) ---
class SmallBasicBlock(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(SmallBasicBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch_in, ch_out // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(ch_out // 4, ch_out // 4, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(),
            nn.Conv2d(ch_out // 4, ch_out // 4, kernel_size=(1, 3), padding=(0, 1)),
            nn.ReLU(),
            nn.Conv2d(ch_out // 4, ch_out, kernel_size=1),
        )
    def forward(self, x): return self.block(x)

class LPRNet(nn.Module):
    def __init__(self, num_classes):
        super(LPRNet, self).__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(3, stride=(1, 1)),
            SmallBasicBlock(64, 128), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(3, stride=(2, 1)),
            SmallBasicBlock(128, 256), nn.BatchNorm2d(256), nn.ReLU(),
            SmallBasicBlock(256, 256), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(3, stride=(2, 1), padding=(0, 1)),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, (1, 4), 1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Conv2d(256, num_classes, (4, 1), 1), # Kernel 4x1
            nn.BatchNorm2d(num_classes),
            nn.ReLU(),
        )
    def forward(self, x):
        x = self.backbone(x)
        x = x.squeeze(2).permute(2, 0, 1)
        return x.log_softmax(2)

def decode(preds, char_dict):
    pred_indices = preds.argmax(2).detach().cpu().numpy()
    decoded = []
    for indices in pred_indices.T:
        raw = []
        for i, idx in enumerate(indices):
            if idx != len(char_dict) and (i == 0 or idx != indices[i-1]):
                raw.append(INDEX_DICT[idx])
        decoded.append("".join(raw))
    return decoded

# Load Model
model = LPRNet(num_classes=NUM_CLASSES).to(DEVICE)
try:
    # Sửa đường dẫn tới file .pth của bạn
    model.load_state_dict(torch.load('lprnet_vn_sgd.pth', map_location=DEVICE))
    model.eval() # Quan trọng: Chuyển sang chế độ Eval
    print("✅ Đã load model thành công!")
except Exception as e:
    print(f"❌ Lỗi load model: {e}")

# ==========================================
# 2. CÁC HÀM XỬ LÝ (SỬA LỖI & PREDICT)
# ==========================================

def fix_license_plate(text):
    """Sửa lỗi nhận diện sai số/chữ dựa trên quy luật biển VN"""
    if len(text) < 3: return text # Quá ngắn thì chịu

    # Mapping sửa lỗi
    dict_char_to_num = {'O': '0', 'I': '1', 'B': '8', 'G': '6', 'Z': '2', 'S': '5', 'D': '0', 'Q': '0'}
    dict_num_to_char = {'0': 'D', '1': 'I', '8': 'B', '5': 'S', '6': 'G', '2': 'Z', '4': 'A'}

    text = list(text)

    # 1. Hai ký tự đầu phải là SỐ (Mã tỉnh)
    for i in range(min(2, len(text))):
        if text[i] in dict_char_to_num:
            text[i] = dict_char_to_num[text[i]]

    # 2. Ký tự thứ 3 phải là CHỮ (Series)
    if len(text) > 2:
        if text[2] in dict_num_to_char:
            text[2] = dict_num_to_char[text[2]]

    # 3. Các ký tự sau thường là SỐ
    for i in range(3, len(text)):
        if text[i] in dict_char_to_num:
            text[i] = dict_char_to_num[text[i]]

    return "".join(text)

def predict_plate(image_path):
    """Hàm nhận diện 1 ảnh bất kỳ"""
    # 1. Đọc ảnh
    if isinstance(image_path, str):
        img = cv2.imread(image_path)
    else:
        img = image_path # Nếu input là numpy array sẵn

    if img is None: return "Error", None

    # 2. Xử lý biển vuông (Nếu cần)
    h, w = img.shape[:2]
    if h > w * 0.8: # Logic cắt biển vuông y hệt lúc train
        half_h = h // 2
        top = img[0:half_h, :]
        bot = img[half_h:h, :]
        if top.shape[1] != bot.shape[1]:
            bot = cv2.resize(bot, (top.shape[1], bot.shape[0]))
        if top.shape[0] != bot.shape[0]:
            bot = cv2.resize(bot, (bot.shape[1], top.shape[0]))
        img = np.concatenate((top, bot), axis=1)

    # 3. Preprocess
    img_rs = cv2.resize(img, IMG_SIZE)
    img_tensor = img_rs.astype('float32') / 255.0
    img_tensor = torch.from_numpy(img_tensor).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    # 4. Predict
    with torch.no_grad():
        logits = model(img_tensor)
        raw_text = decode(logits, CHAR_DICT)[0]

    # # 5. Fix lỗi
    # final_text = fix_license_plate(raw_text)

    return raw_text, img

# ==========================================
# 3. CHẠY THỬ
# ==========================================
if __name__ == "__main__":
    # Thay bằng đường dẫn ảnh bạn muốn test
    TEST_IMAGE_PATH = "test_image.jpg"

    # Gọi hàm dự đoán
    result, processed_img = predict_plate(TEST_IMAGE_PATH)

    print(f"🎯 KẾT QUẢ: {result}")

    # Hiển thị
    if processed_img is not None:
        plt.figure(figsize=(6, 3))
        plt.imshow(cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB))
        plt.title(f"Predicted: {result}", fontsize=15, color='blue')
        plt.axis('off')
        plt.show()