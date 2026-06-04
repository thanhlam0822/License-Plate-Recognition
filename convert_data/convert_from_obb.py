import os
import csv
import numpy as np
import yaml

# Lớp giải mã thứ 2 (Từ điển chuẩn của bạn)
CLASS_MAPPING = {
    0: '1', 1: '2', 2: '3', 3: '4', 4: '5', 5: '6', 6: '7', 7: '8', 8: '9',
    9: 'A', 10: 'B', 11: 'C', 12: 'D', 13: 'E', 14: 'F', 15: 'G', 16: 'H',
    17: 'K', 18: 'L', 19: 'M', 20: 'N', 21: 'P', 22: 'S', 23: 'T', 24: 'U',
    25: 'V', 26: 'X', 27: 'Y', 28: 'Z', 29: '0'
}

def convert_obb_to_ocr_csv(dataset_dir, yaml_path):
    # Bước 1: Đọc Lớp giải mã thứ 1 từ data.yaml
    print(f"📖 Đang đọc cấu trúc lớp 1 từ: {yaml_path}")
    with open(yaml_path, 'r', encoding='utf-8') as f:
        yaml_data = yaml.safe_load(f)
    yaml_names = yaml_data['names']

    splits = ['train', 'valid', 'test']

    for split in splits:
        labels_dir = os.path.join(dataset_dir, split, "labels")
        output_csv = os.path.join(dataset_dir, f"ocr_{split}_labels.csv")

        if not os.path.exists(labels_dir):
            continue

        print(f"\n⏳ Đang xử lý tập {split.upper()}...")
        results = []

        for label_file in os.listdir(labels_dir):
            if not label_file.endswith('.txt'): continue

            file_path = os.path.join(labels_dir, label_file)
            img_name = label_file.replace('.txt', '.jpg')

            boxes = []
            with open(file_path, 'r') as f:
                lines = f.readlines()

            for line in lines:
                parts = line.strip().split()
                if len(parts) < 9: continue

                class_id = int(parts[0])

                # --- GIẢI MÃ 2 LỚP ---
                # 1. Lấy ID trung gian từ YAML
                intermediate_id = int(yaml_names[class_id])
                # 2. Lấy Ký tự thật từ Mapping của bạn
                real_char = CLASS_MAPPING[intermediate_id]

                # Tính toán tọa độ OBB
                x_coords = [float(parts[i]) for i in (1, 3, 5, 7)]
                y_coords = [float(parts[i]) for i in (2, 4, 6, 8)]

                x_center = np.mean(x_coords)
                y_center = np.mean(y_coords)
                h = np.max(y_coords) - np.min(y_coords)

                boxes.append({
                    'char': real_char,
                    'x': x_center,
                    'y': y_center,
                    'h': h
                })

            if not boxes: continue

            # --- THUẬT TOÁN SẮP XẾP KHÔNG GIAN ---
            avg_h = np.mean([b['h'] for b in boxes])
            boxes = sorted(boxes, key=lambda k: k['y'])

            lines_group = []
            current_line = [boxes[0]]

            for i in range(1, len(boxes)):
                if abs(boxes[i]['y'] - current_line[-1]['y']) > avg_h * 0.5:
                    lines_group.append(current_line)
                    current_line = [boxes[i]]
                else:
                    current_line.append(boxes[i])
            lines_group.append(current_line)

            final_string = ""
            for line in lines_group:
                line = sorted(line, key=lambda k: k['x'])
                for box in line:
                    final_string += box['char']

            results.append([img_name, final_string])

        # --- XUẤT CSV ---
        if results:
            with open(output_csv, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['filename', 'label'])
                writer.writerows(results)
            print(f"✅ Đã xuất {len(results)} nhãn ra file: {output_csv}")

if __name__ == "__main__":
    # ĐIỀN ĐƯỜNG DẪN THƯ MỤC CỦA BẠN VÀO ĐÂY
    DATASET_ROOT_DIR = r"C:\Users\Admin\Downloads\License plate ocr.v1i.yolov8-obb"
    YAML_PATH = os.path.join(DATASET_ROOT_DIR, r"C:\Users\Admin\Downloads\License plate ocr.v1i.yolov8-obb\data.yaml")

    convert_obb_to_ocr_csv(DATASET_ROOT_DIR, YAML_PATH)