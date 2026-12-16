from contextlib import asynccontextmanager
import io
import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from torchvision.models import resnet50
from pathlib import Path
from src.data_transformation.data_transformation import InferenceTransform

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB limit
device = "cuda" if torch.cuda.is_available() else "cpu"

preprocess = InferenceTransform.preprocess
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"



ml_artifacts = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    classes = ckpt["classes"]

    model = resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, len(classes)),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    ml_artifacts["model"] = model
    ml_artifacts["classes"] = classes
    yield
    ml_artifacts.clear()


app = FastAPI(title="Animal Species Classifier", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return FileResponse(BASE_DIR / "src" / "static" / "home.html")

@app.get("/health")
def health():
    return {"status": "ok", "num_classes": len(ml_artifacts["classes"])}


# Using `def` instead of `async def` lets FastAPI run PIL + PyTorch in a worker thread
@app.post("/predict")
def predict(
    file: UploadFile = File(...),
    top_k: int = Query(3, ge=1, description="Number of top predictions to return"),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload an image file.")

    raw_bytes = file.file.read(MAX_IMAGE_BYTES + 1)
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image exceeds 10 MB limit.")

    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, "Could not read the image.")

    model = ml_artifacts["model"]
    classes = ml_artifacts["classes"]

    x = preprocess(img).unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0]

    top = torch.topk(probs, k=min(top_k, len(classes)))
    return {
        "predictions": [
            {"label": classes[i], "confidence": round(p, 4)}
            for p, i in zip(top.values.tolist(), top.indices.tolist())
        ]
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )