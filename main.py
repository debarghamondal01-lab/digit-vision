"""Digit Vision: Hardened FastAPI backend for handwritten digit recognition."""

import base64
import io
import os
import re
import time
import warnings
from collections import defaultdict, deque

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["ABSL_LOGGING_LEVEL"] = "error"
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field
import tensorflow as tf

tf.get_logger().setLevel("ERROR")
Image.MAX_IMAGE_PIXELS = 4_000_000

ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",")
    if o.strip()
]
RATE_LIMITS: dict[str, deque[float]] = defaultdict(deque)
EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]{2,}$")

app = FastAPI(title="Digit Vision API", version="2.0.0", docs_url=None, redoc_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self' https://www.googletagmanager.com; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: https://www.google-analytics.com; "
        "connect-src 'self' https://www.google-analytics.com https://region1.google-analytics.com; "
        "object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
    )
    if request.url.scheme == "https":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


def enforce_rate_limit(request: Request, bucket: str, limit: int, window_sec: int) -> None:
    ip = request.client.host if request.client else "unknown"
    q = RATE_LIMITS[f"{bucket}:{ip}"]
    now = time.monotonic()
    while q and (now - q[0]) > window_sec:
        q.popleft()
    if len(q) >= limit:
        raise HTTPException(status_code=429, detail="Too many requests. Wait a minute and retry.")
    q.append(now)


app.mount("/assets", StaticFiles(directory="assets"), name="assets")
model = tf.keras.models.load_model("digit_cnn.h5", compile=False)


class ImageInput(BaseModel):
    image: str = Field(..., min_length=32, max_length=700_000)


class ContactInput(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    email: str = Field(..., min_length=5, max_length=120)
    subject: str = Field(..., min_length=2, max_length=120)
    message: str = Field(..., min_length=10, max_length=2000)
    website: str = ""
    elapsed_ms: int = 0
    captcha_answer: int
    captcha_expected: int


def preprocess_image(base64_string: str):
    if "," in base64_string:
        header, base64_string = base64_string.split(",", 1)
        if not header.startswith("data:image/png;base64"):
            raise HTTPException(status_code=400, detail="Only base64 PNG canvas images are accepted.")
    try:
        raw = base64.b64decode(base64_string, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image payload.")
    if len(raw) > 512_000:
        raise HTTPException(status_code=413, detail="Image payload exceeds 512 KB limit.")
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw)) as img:
            gray = img.convert("L")
    except Exception:
        raise HTTPException(status_code=400, detail="Corrupted or unsupported image data.")

    arr = 255 - np.array(gray)
    rows = np.any(arr > 40, axis=1)
    cols = np.any(arr > 40, axis=0)
    if not rows.any() or not cols.any():
        return None, None

    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    cropped = arr[y_min : y_max + 1, x_min : x_max + 1]
    h, w = cropped.shape
    if h > w:
        new_h, new_w = 20, max(1, int(round(w * 20 / h)))
    else:
        new_w, new_h = 20, max(1, int(round(h * 20 / w)))

    digit_arr = np.array(Image.fromarray(cropped).resize((new_w, new_h), Image.Resampling.LANCZOS))
    padded = np.zeros((28, 28), dtype=np.uint8)
    y_off, x_off = (28 - new_h) // 2, (28 - new_w) // 2
    padded[y_off : y_off + new_h, x_off : x_off + new_w] = digit_arr

    buf = io.BytesIO()
    Image.fromarray(padded, mode="L").save(buf, format="PNG")
    preview = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return (padded.astype(np.float32) / 255.0).reshape(1, 28, 28, 1), preview


@app.post("/predict")
def predict(data: ImageInput, request: Request):
    enforce_rate_limit(request, "predict", limit=30, window_sec=60)
    t0 = time.perf_counter()
    processed, preview = preprocess_image(data.image)
    if processed is None:
        raise HTTPException(status_code=400, detail="Canvas is blank. Draw a digit between 0 and 9.")
    preds = model.predict(processed, verbose=0)[0]
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    top_idx = np.argsort(preds)[::-1][:3]
    top_3 = [{"digit": int(i), "confidence": round(float(preds[i]) * 100, 2)} for i in top_idx]
    return {
        "predicted_digit": int(top_idx[0]),
        "confidence": round(float(preds[top_idx[0]]) * 100, 2),
        "top_3": top_3,
        "latency_ms": latency_ms,
        "processed_image": preview,
        "engine": "FastAPI + TensorFlow",
    }


@app.post("/api/contact")
def submit_contact(payload: ContactInput, request: Request):
    enforce_rate_limit(request, "contact", limit=5, window_sec=300)
    if payload.website.strip():
        raise HTTPException(status_code=400, detail="Spam check triggered.")
    if payload.elapsed_ms < 2500:
        raise HTTPException(status_code=400, detail="Submission was too fast. Wait a moment and retry.")
    if payload.captcha_answer != payload.captcha_expected:
        raise HTTPException(status_code=400, detail="Verification answer is incorrect.")
    if not EMAIL_RE.match(payload.email.strip()):
        raise HTTPException(status_code=400, detail="Enter a valid email address.")
    return {"status": "ok", "redirect": "/thank-you"}


PAGE_MAP = {
    "/": "index.html", "/index.html": "index.html",
    "/model": "model.html", "/model.html": "model.html",
    "/contact": "contact.html", "/contact.html": "contact.html",
    "/thank-you": "thank-you.html", "/thank-you.html": "thank-you.html",
    "/privacy": "privacy.html", "/privacy.html": "privacy.html",
    "/terms": "terms.html", "/terms.html": "terms.html",
    "/robots.txt": "robots.txt", "/sitemap.xml": "sitemap.xml",
}
for route_path, target_file in PAGE_MAP.items():
    def _make(path: str):
        return lambda: FileResponse(path)
    app.add_api_route(route_path, _make(target_file), methods=["GET"])


@app.exception_handler(404)
async def custom_404_handler(request: Request, exc):
    if request.url.path.startswith("/api/") or request.url.path == "/predict":
        return JSONResponse(status_code=404, content={"detail": "Endpoint not found."})
    return FileResponse("404.html", status_code=404)