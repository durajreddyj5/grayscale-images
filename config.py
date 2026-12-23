"""Central configuration for the AI-Based Intelligent Image Processing System."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "Dataset"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"

AUDIT_JSON_PATH = DATA_DIR / "dataset_audit.json"
SPLITS_JSON_PATH = DATA_DIR / "splits.json"

EXEMPLAR_MODEL_PATH = Path(os.environ.get("EXEMPLAR_MODEL_PATH", MODELS_DIR / "exemplar_colorizer.npz"))
RIDGE_MODEL_PATH = Path(os.environ.get("RIDGE_MODEL_PATH", MODELS_DIR / "ridge_colorizer.npz"))
EVAL_RESULTS_PATH = Path(os.environ.get("EVAL_RESULTS_PATH", MODELS_DIR / "evaluation_results.json"))
TRAINING_HISTORY_PATH = Path(os.environ.get("TRAINING_HISTORY_PATH", MODELS_DIR / "training_history.json"))

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MAX_CONTENT_LENGTH = int(os.environ.get("MAX_UPLOAD_MB", "12")) * 1024 * 1024
MAX_WORKING_DIM = int(os.environ.get("MAX_WORKING_DIM", "768"))
MAX_GALLERY_PAGE_SIZE = 48
MAX_BATCH_SIZE = int(os.environ.get("MAX_BATCH_SIZE", "24"))
MAX_UPLOAD_CACHE_FILES = 40

SECRET_KEY = os.environ.get("SECRET_KEY", "dsc4019-dip-studio-dev-key-change-in-prod")
DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "5000"))

PROJECT_META = {
    "title": "AI-Based Intelligent Image Processing, Restoration & Colorization System",
    "short_title": "DIP Studio",
    "student": "Duraj Reddy",
    "program": "M.Tech Data Science",
    "course": "DSC4019 — Digital Image Processing",
    "colorization_paradigm": "Non-Deep-Learning Classical ML & Optimization-Based DIP",
    "dataset_name": "Landscape Image Colorization (theblackmamba31)",
    "dataset_url": "https://www.kaggle.com/datasets/theblackmamba31/landscape-image-colorization",
}
