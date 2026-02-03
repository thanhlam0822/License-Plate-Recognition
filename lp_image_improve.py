import argparse
import cv2

from function import utils_rotate, helper
from init_models import ModelRegistry


# =============================
# Utility: OCR License Plate
# =============================

def read_plate_with_deskew(ocr_model, crop_img):
    """
    Attempt to read the license plate with 4 different deskew states.
    Returns the license plate string or "unknown".
    """
    for cc in range(2):
        for ct in range(2):
            img_rotated = utils_rotate.deskew(crop_img, cc, ct)
            lp = helper.read_plate(ocr_model, img_rotated)
            if lp != "unknown":
                return lp
    return "unknown"


# =============================
# Main Processing
# =============================

def process_image(img_path):
    # Load YOLO models
    yolo_detect = ModelRegistry.yolo_detect()
    yolo_ocr = ModelRegistry.yolo_ocr()

    # Read image
    img = cv2.imread(img_path)
    h_img, w_img = img.shape[:2]

    # Run detection
    results = yolo_detect(img, size=640)
    plates = results.pandas().xyxy[0].values.tolist()

    read_plates = set()  # Avoid duplicates

    # =============================
    # Case 1: No plates detected
    # =============================
    if not plates:
        lp = helper.read_plate(yolo_ocr, img)
        if lp == 'unknown':
            lp = using_paddle_ocr(img)
        if lp != "unknown":
            read_plates.add(lp)
            cv2.putText(img, lp, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (36, 255, 12), 2)
        return img, read_plates

    # =============================
    # Case 2: Plates detected -> OCR each crop
    # =============================yy
    for plate in plates:
        xmin, ymin, xmax, ymax = map(int, plate[:4])

        # Ensure crop boundaries do not exceed image dimensions
        xmin = max(0, xmin)
        ymin = max(0, ymin)
        xmax = min(w_img, xmax)
        ymax = min(h_img, ymax)

        # Crop license plate
        crop_img = img[ymin:ymax, xmin:xmax]
        # Draw bounding box
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 0, 225), 2)

        # OCR with deskewing
        lp = read_plate_with_deskew(yolo_ocr, crop_img)

        if lp == 'unknown':
            lp = using_paddle_ocr(crop_img)

        if lp != "unknown":
            read_plates.add(lp)
            cv2.putText(img, lp, (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

    return img, read_plates


def using_paddle_ocr(crop_img):
    model = ModelRegistry.paddle_ocr()

    try:
        result = model.predict(input=crop_img)

        if not result:
            return "unknown"

        rec = result[0]
        text = rec.get('rec_text', '')
        score = rec.get('rec_score', 0.0)

        if not text or score < 0.6:
            return "unknown"

        return text

    except Exception:
        return "unknown"


# =============================
# CLI
# =============================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--image", required=True)
    args = parser.parse_args()

    output_img, plates = process_image(args.image)

    print("Detected plates:", plates)

    cv2.imshow("Result", output_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
