# ML Test Task

Тестовое задание из 3 частей: OCR номеров (машин и контейнеров), прогноз временного ряда и API-эндпоинт.

## Что сделано

- **`plate_ocr.py`** — класс `PlateOCR`: YOLO детектит автомобильный номер и EasyOCR читает его; для контейнеров — EasyOCR + regex по стандарту ISO 6346 (`[A-Z]{4}\d{7}`).
- **`forecast.py`** — синтетический ряд из 30 точек (тренд + недельная сезонность + шум), прогноз на 5 точек вперёд через `LinearRegression` с sin/cos фичами.
- **`main.py`** — FastAPI с одним эндпоинтом `POST /predict`: принимает либо картинку, либо список чисел, возвращает JSON. Корень `/` редиректит на `/docs`.

## Запуск

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

Открыть `http://127.0.0.1:5000/docs` для интерактивного теста.

## Примеры

```bash
curl -X POST http://127.0.0.1:5000/predict -F "image=@images/container_1.jpg"
# {"task": "ocr", "type": "container", "number": ["KBRU1520362"]}
```
