import re
import cv2
import easyocr
from ultralytics import YOLO


class PlateOCR:
    ISO6346 = re.compile(r"[A-Z]{4}\d{7}")

    def __init__(self):
        self.detector = YOLO("license_plate_detector.pt")
        self.reader = easyocr.Reader(["en"], gpu=True)

    def _clean(self, texts: list[str]) -> str:
        return re.sub(r"[^A-Z0-9]", "", "".join(texts).upper())

    def _read_car_plate(self, image) -> str | None:
        boxes = self.detector(image, verbose=False)[0].boxes
        if len(boxes) == 0:
            return None
        x1, y1, x2, y2 = map(int, boxes[0].xyxy[0])
        crop = image[y1:y2, x1:x2]
        texts = [t for _, t, _ in self.reader.readtext(crop)]
        return self._clean(texts) or None

    def _read_container(self, image) -> str | None:
        results = self.reader.readtext(image)
        texts = [t for _, t, c in results if c > 0.3]
        match = self.ISO6346.search(self._clean(texts))
        return match.group(0) if match else None

    def __call__(self, image_path: str) -> tuple[str, str] | None:
        image = cv2.imread(image_path)
        if plate := self._read_car_plate(image):
            return "car", plate
        if container := self._read_container(image):
            return "container", container
        return None


if __name__ == "__main__":
    ocr = PlateOCR()
    for i, path in enumerate(
        [
            "images/car_license_plate_1.jpeg",
            "images/car_license_plate_2.jpg",
            "images/car_license_plate_3.jpg",
            "images/container_1.jpg",
        ],
        1,
    ):
        result = ocr(path)
        if result:
            kind, number = result
            print(f"{kind}: {number}")
        else:
            print(f"image{i}: не распознано")
