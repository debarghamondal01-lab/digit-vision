import base64
import io
import json
import os
import re
import time
from collections import defaultdict, deque
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, EmailStr, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(BASE_DIR, "assets", "cnn_weights.json")

ALLOWED_ORIGINS = [
    "https://digit-vision-five.vercel.app",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]

RATE_LIMIT_WINDOW_SEC = 60
RATE_LIMIT_MAX_REQUESTS = 60
RATE_BUCKETS: Dict[str, deque] = defaultdict(deque)


def _decode_weights() -> List[dict]:
    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(f"Missing weights file: {WEIGHTS_PATH}")
    with open(WEIGHTS_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    decoded = []
    for item in raw.get("layers", []):
        arrs = []
        for w in item.get("weights", []):
            buf = base64.b64decode(w["data"])
            arrs.append(np.frombuffer(buf, dtype=np.float32).reshape(w["shape"]).copy())
        decoded.append({"class_name": item["class_name"], "weights": arrs})
    return decoded


def _conv2d_valid(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray) -> np.ndarray:
    n, h, w, c_in = x.shape
    kh, kw, _, c_out = kernel.shape
    out_h = h - kh + 1
    out_w = w - kw + 1
    out = np.zeros((n, out_h, out_w, c_out), dtype=np.float32)
    for dy in range(kh):
        for dx in range(kw):
            patch = x[:, dy : dy + out_h, dx : dx + out_w, :]
            k_slice = kernel[dy, dx, :, :]
            out += np.tensordot(patch, k_slice, axes=([-1], [0]))
    out += bias.astype(np.float32)
    return np.maximum(0.0, out)


def _maxpool2d(x: np.ndarray, pool_size: int = 2, stride: int = 2) -> np.ndarray:
    n, h, w, c = x.shape
    out_h = (h - pool_size) // stride + 1
    out_w = (w - pool_size) // stride + 1
    trimmed = x[:, : out_h * stride, : out_w * stride, :]
    reshaped = trimmed.reshape(n, out_h, stride, out_w, stride, c)
    return reshaped.max(axis=(2, 4))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _predict_cnn(tensor_4d: np.ndarray, layers: List[dict]) -> np.ndarray:
    cur = tensor_4d.astype(np.float32)
    dense_layers = [l for l in layers if l["class_name"] == "Dense" and len(l["weights"]) >= 2]
    last_dense_id = id(dense_layers[-1]) if dense_layers else -1

    for layer in layers:
        cls = layer["class_name"]
        w_list = layer["weights"]
        if cls == "Conv2D" and len(w_list) >= 2:
            cur = _conv2d_valid(cur, w_list[0], w_list[1])
        elif cls == "MaxPooling2D":
            cur = _maxpool2d(cur, pool_size=2, stride=2)
        elif cls == "Flatten":
            cur = cur.reshape(cur.shape[0], -1)
        elif cls == "Dense" and len(w_list) >= 2:
            if cur.shape[1] != w_list[0].shape[0]:
                w_mat = np.resize(w_list[0], (cur.shape[1], w_list[0].shape[1])).astype(np.float32)
            else:
                w_mat = w_list[0]
            z = cur @ w_mat + w_list[1]
            if id(layer) == last_dense_id:
                cur = _softmax(z)
            else:
                cur = np.maximum(0.0, z)
    return cur[0]


try:
    LOADED_LAYERS = _decode_weights()
    MODEL_LOAD_ERROR: Optional[str] = None
except Exception as exc:
    LOADED_LAYERS = []
    MODEL_LOAD_ERROR = str(exc)

app = FastAPI(title="Digit Vision API", docs_url=None, redoc_url=None, openapi_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


class PredictRequest(BaseModel):
    image: str = Field(..., min_length=32, max_length=2_500_000)


class ContactRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    email: EmailStr
    subject: str = Field(..., min_length=2, max_length=120)
    message: str = Field(..., min_length=10, max_length=2000)
    website: Optional[str] = Field(default="", max_length=200)
    captcha_a: int = Field(..., ge=1, le=20)
    captcha_b: int = Field(..., ge=1, le=20)
    captcha_answer: int = Field(..., ge=-50, le=100)
    elapsed_ms: int = Field(..., ge=0, le=86_400_000)


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.middleware("http")
async def security_and_rate_limit(request: Request, call_next):
    ip = _client_ip(request)
    now = time.time()
    bucket = RATE_BUCKETS[ip]
    while bucket and now - bucket[0] > RATE_LIMIT_WINDOW_SEC:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_MAX_REQUESTS:
        return JSONResponse(status_code=429, content={"detail": "Too many requests. Please wait a moment."})
    bucket.append(now)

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
        "font-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
    )
    return response


def _html_file(filename: str) -> FileResponse:
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Page not found")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@app.get("/", include_in_schema=False)
async def home():
    return _html_file("index.html")


@app.get("/model", include_in_schema=False)
async def model_page():
    return _html_file("model.html")


@app.get("/contact", include_in_schema=False)
async def contact_page():
    return _html_file("contact.html")


@app.get("/thank-you", include_in_schema=False)
async def thank_you_page():
    return _html_file("thank-you.html")


@app.get("/privacy", include_in_schema=False)
async def privacy_page():
    return _html_file("privacy.html")


@app.get("/terms", include_in_schema=False)
async def terms_page():
    return _html_file("terms.html")


@app.get("/robots.txt", include_in_schema=False)
async def robots_txt():
    return FileResponse(os.path.join(BASE_DIR, "robots.txt"), media_type="text/plain; charset=utf-8")


@app.get("/sitemap.xml", include_in_schema=False)
async def sitemap_xml():
    return FileResponse(os.path.join(BASE_DIR, "sitemap.xml"), media_type="application/xml; charset=utf-8")


@app.get("/health")
@app.get("/api/health")
async def health():
    return {"status": "ok", "model_loaded": bool(LOADED_LAYERS), "error": MODEL_LOAD_ERROR}


def _preprocess_canvas_data_url(data_url: str):
    match = re.match(r"^data:image/(?:png|jpeg|jpg);base64,([A-Za-z0-9+/=\s]+)$", data_url.strip())
    if not match:
        raise ValueError("Invalid image format. Expected a PNG or JPEG data URL.")
    raw_bytes = base64.b64decode(re.sub(r"\s+", "", match.group(1)), validate=True)
    if len(raw_bytes) > 1_800_000:
        raise ValueError("Encoded image exceeds maximum allowed size.")

    with Image.open(io.BytesIO(raw_bytes)) as img:
        img.verify()
    with Image.open(io.BytesIO(raw_bytes)) as img:
        gray = img.convert("L")

    inverted = ImageOps.invert(gray)
    arr = np.asarray(inverted, dtype=np.uint8)
    mask = arr > 30
    if not np.any(mask):
        raise ValueError("No digit stroke detected on the canvas.")

    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cropped = Image.fromarray(arr[y0:y1, x0:x1], mode="L")

    w, h = cropped.size
    if w >= h:
        new_w = 20
        new_h = max(1, int(round(h * (20.0 / w))))
    else:
        new_h = 20
        new_w = max(1, int(round(w * (20.0 / h))))

    resized = cropped.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas_28 = Image.new("L", (28, 28), color=0)
    paste_x = (28 - new_w) // 2
    paste_y = (28 - new_h) // 2
    canvas_28.paste(resized, (paste_x, paste_y))

    norm_arr = np.asarray(canvas_28, dtype=np.float32) / 255.0
    tensor_4d = norm_arr.reshape(1, 28, 28, 1)

    buf = io.BytesIO()
    canvas_28.resize((112, 112), Image.Resampling.NEAREST).save(buf, format="PNG")
    preview_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return tensor_4d, f"data:image/png;base64,{preview_b64}"


@app.post("/predict")
@app.post("/api/predict")
async def predict(payload: PredictRequest):
    if not LOADED_LAYERS:
        raise HTTPException(status_code=503, detail=f"Model weights unavailable: {MODEL_LOAD_ERROR}")
    try:
        tensor_4d, preview_url = _preprocess_canvas_data_url(payload.image)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        t0 = time.perf_counter()
        probs = _predict_cnn(tensor_4d, LOADED_LAYERS)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    order = np.argsort(probs)[::-1]
    top_digit = int(order[0])
    top_conf = round(float(probs[top_digit]) * 100.0, 2)
    top_3 = [
        {"digit": int(idx), "confidence": round(float(probs[idx]) * 100.0, 2)}
        for idx in order[:3]
    ]

    return {
        "predicted_digit": top_digit,
        "confidence": top_conf,
        "top_3": top_3,
        "latency_ms": latency_ms,
        "processed_image": preview_url,
        "engine": "CNN (MNIST Weights)",
    }


@app.post("/api/contact")
async def submit_contact(payload: ContactRequest):
    if payload.website and payload.website.strip():
        raise HTTPException(status_code=400, detail="Submission rejected.")
    if payload.elapsed_ms < 2500:
        raise HTTPException(status_code=400, detail="Please take a moment before submitting.")
    if payload.captcha_answer != (payload.captcha_a + payload.captcha_b):
        raise HTTPException(status_code=400, detail="Incorrect spam-check answer.")
    return {"status": "accepted", "redirect": "/thank-you"}


@app.exception_handler(404)
async def custom_404_handler(request: Request, exc):
    path_404 = os.path.join(BASE_DIR, "404.html")
    if os.path.exists(path_404):
        with open(path_404, "r", encoding="utf-8") as f:
            content = f.read()
        return Response(content=content, status_code=404, media_type="text/html; charset=utf-8")
    return JSONResponse(status_code=404, content={"detail": "Not found"})


assets_dir = os.path.join(BASE_DIR, "assets")
if os.path.isdir(assets_dir):
    app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")