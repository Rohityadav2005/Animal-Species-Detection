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



if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )