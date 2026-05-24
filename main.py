import tempfile
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import RedirectResponse
from sklearn.linear_model import LinearRegression
from plate_ocr import PlateOCR

app = FastAPI()
ocr = PlateOCR()


def _features(d: np.ndarray) -> np.ndarray:
    return np.column_stack([d, np.sin(2 * np.pi * d / 7), np.cos(2 * np.pi * d / 7)])


@app.get("/")
def root():
    return RedirectResponse(url="/docs")


@app.post("/predict")
async def predict(
    image: UploadFile | None = File(None), series: list[float] | None = None
):
    if image is not None:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(await image.read())
            result = ocr(tmp.name)
        if not result:
            return {"task": "ocr", "result": None}
        kind, number = result
        return {"task": "ocr", "type": kind, "number": number}

    if series and len(series) >= 7:
        y = np.array(series)
        days = np.arange(len(y))
        model = LinearRegression().fit(_features(days), y)
        future = np.arange(len(y), len(y) + 5)
        forecast = model.predict(_features(future))
        return {"task": "forecast", "forecast": np.round(forecast, 2).tolist()}

    return {"error": "send 'image' (file) or 'series' (list of >=7 floats)"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=5000)
