import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import random
import os
import shutil

# --- CẤU HÌNH ---
TOTAL_IMAGES = 50000
TRAIN_RATIO = 0.9
OUTPUT_ROOT = "synthetic_data_final"
FONT_PATH = "arial.ttf"     # Nhớ để file font cùng thư mục hoặc đường dẫn tuyệt đối
IMG_W, IMG_H = 94, 24

CHARS = "0123456789ABCDEFGHKLMNPSTUVXYZR"

def setup_directories():
    if os.path.exists(OUTPUT_ROOT):
        shutil.rmtree(OUTPUT_ROOT)

    os.makedirs(os.path.join(OUTPUT_ROOT, "train"))
    os.makedirs(os.path.join(OUTPUT_ROOT, "val"))
    print(f"Đã tạo thư mục: {OUTPUT_ROOT}")

def random_text():
    # Random biển số xe
    return f"{random.choice(CHARS)}{random.choice(CHARS)}{random.choice(CHARS)}{random.randint(10000, 99999)}"

def apply_distortion(image_cv):
    h, w = image_cv.shape[:2]
    limit = 12
    pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    d = [random.randint(-limit, limit) for _ in range(8)]
    pts2 = np.float32([
        [d[0], d[1]], [w+d[2], d[3]],
        [d[4], h+d[5]], [w+d[6], h+d[7]]
    ])
    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    result = cv2.warpPerspective(image_cv, matrix, (w, h), borderValue=(255,255,255))
    return result

def main():
    setup_directories()

    # Mở 2 file txt để ghi nhãn
    f_train = open(os.path.join(OUTPUT_ROOT, "train.txt"), "w")
    f_val = open(os.path.join(OUTPUT_ROOT, "val.txt"), "w")

    try:
        font = ImageFont.truetype(FONT_PATH, 45)
    except:
        print("Không tìm thấy font, dùng default.")
        font = ImageFont.load_default()

    count_train = 0
    limit_train = int(TOTAL_IMAGES * TRAIN_RATIO)

    print(f"Đang sinh dữ liệu...")

    for i in range(TOTAL_IMAGES):
        text = random_text()

        # 1. Vẽ ảnh
        temp_w, temp_h = 200, 70
        img_pil = Image.new('RGB', (temp_w, temp_h), color=(255, 255, 255))
        draw = ImageDraw.Draw(img_pil)
        bbox = draw.textbbox((0, 0), text, font=font)
        draw.text(((temp_w - (bbox[2]-bbox[0])) / 2, (temp_h - (bbox[3]-bbox[1])) / 2), text, font=font, fill=(0, 0, 0))

        # 2. Xử lý ảnh (Méo + Resize)
        img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        if random.random() < 0.8:
            img_cv = apply_distortion(img_cv)
        img_final = cv2.resize(img_cv, (IMG_W, IMG_H))

        # 3. Lưu file và ghi vào txt
        filename = f"{text}_{i}.jpg"

        if i < limit_train:
            # Lưu vào Train
            cv2.imwrite(os.path.join(OUTPUT_ROOT, "train", filename), img_final)
            # Ghi vào train.txt: đường_dẫn <tab> nhãn
            # Ví dụ: train/29A12345_0.jpg	29A12345
            line = f"train/{filename}\t{text}\n"
            f_train.write(line)
            count_train += 1
        else:
            # Lưu vào Val
            cv2.imwrite(os.path.join(OUTPUT_ROOT, "val", filename), img_final)
            line = f"val/{filename}\t{text}\n"
            f_val.write(line)

        if (i+1) % 5000 == 0:
            print(f"Tiến độ: {i+1}/{TOTAL_IMAGES}")

    # Đóng file txt
    f_train.close()
    f_val.close()

    print(f"--- XONG ---")
    print(f"File label nằm tại: {OUTPUT_ROOT}/train.txt và {OUTPUT_ROOT}/val.txt")

if __name__ == "__main__":
    main()