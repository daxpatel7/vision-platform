import io

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from core.registry import get_module, list_modules
from core.utils import summarize

app = FastAPI(title="Vision Platform API")


@app.get("/")
def root():
    return {"status": "ok", "modules": list_modules()}


@app.post("/predict/{module_name}")
async def predict(module_name: str, file: UploadFile = File(...), conf: float = 0.25):
    if module_name not in list_modules():
        raise HTTPException(404, f"Module '{module_name}' nahi mila. Available: {list_modules()}")

    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "Valid image file bhejo (jpg ya png).")

    img.thumbnail((1280, 1280))
    detections = get_module(module_name).predict(img, conf=conf)
    return {
        "module": module_name,
        "image_size": list(img.size),
        "detections": detections,
        "summary": summarize(detections),
    }