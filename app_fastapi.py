"""Professional serving option (Track B). Run it locally or inside Docker:

    uvicorn app_fastapi:app --host 0.0.0.0 --port 8000

Then open http://localhost:8000/docs to try it in the browser.
"""
import io
from fastapi import FastAPI, File, UploadFile
from PIL import Image

from src.predict import load_model, predict_image

app = FastAPI(title="Pneumonia X-Ray Classifier")
model = load_model()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(io.BytesIO(await file.read()))
    label, confidence = predict_image(model, image)
    return {"label": label, "confidence": confidence}
