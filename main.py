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

