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
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(BASE_DIR, "assets", "cnn_weights.json")

ALLOWED_ORIGINS = [
    "https://digit-vision-five.vercel.app",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]

RATE_LIMIT_WINDOW_SEC = 60
RATE_LIMIT_MAX_REQUESTS = 80
RATE_BUCKETS: Dict[str, deque] = defaultdict(deque)
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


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
        decoded.append({
            "class_name": item["class_name"],
            "config": item.get("config", {}),
            "weights": arrs,
        })
    return decoded


def _apply_activation(x: np.ndarray, name: Optional[str]) -> np.ndarray:
    if name == "relu":
        return np.maximum(0.0, x)
    if name == "softmax":
        shifted = x - np.max(x, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=-1, keepdims=True)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    if name == "tanh":
        return np.tanh(x)
    return x


def _conv2d(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray, cfg: dict) -> np.ndarray:
    n, h, w, _ = x.shape
    kh, kw, _, c_out = kernel.shape
    strides = cfg.get("strides", [1, 1])
    sh, sw = int(strides[0]), int(strides[1])
    padding = str(cfg.get("padding", "valid")).lower()

    if padding == "same":
        out_h = (h + sh - 1) // sh
        out_w = (w + sw - 1) // sw
        pad_h = max((out_h - 1) * sh + kh - h, 0)
        pad_w = max((out_w - 1) * sw + kw - w, 0)
        pt, pb = pad_h // 2, pad_h - pad_h // 2
        pl, pr = pad_w // 2, pad_w - pad_w // 2
        x = np.pad(x, ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode="constant")
    else:
        out_h = (h - kh) // sh + 1
        out_w = (w - kw) // sw + 1

    out = np.zeros((n, out_h, out_w, c_out), dtype=np.float32)
    for dy in range(kh):
        for dx in range(kw):
            patch = x[:, dy : dy + out_h * sh : sh, dx : dx + out_w * sw : sw, :]
            out += np.tensordot(patch, kernel[dy, dx, :, :], axes=([-1], [0]))
    out += bias.astype(np.float32)
    return _apply_activation(out, cfg.get("activation"))


def _maxpool2d(x: np.ndarray, cfg: dict) -> np.ndarray:
    n, h, w, c = x.shape
    pool = cfg.get("pool_size", [2, 2])
    ph, pw = int(pool[0]), int(pool[1])
    strides = cfg.get("strides") or pool
    sh, sw = int(strides[0]), int(strides[1])
    out_h = (h - ph) // sh + 1
    out_w = (w - pw) // sw + 1
    out = np.full((n, out_h, out_w, c), -np.inf, dtype=np.float32)
    for dy in range(ph):
        for dx in range(pw):
            patch = x[:, dy : dy + out_h * sh : sh, dx : dx + out_w * sw : sw, :]
            out = np.maximum(out, patch)
    return out


def _predict_cnn(tensor_4d: np.ndarray, layers: List[dict]) -> np.ndarray:
    cur = tensor_4d.astype(np.float32)
    dense_layers = [l for l in layers if l["class_name"] == "Dense" and len(l["weights"]) >= 2]
    last_dense_id = id(dense_layers[-1]) if dense_layers else -1

    for layer in layers:
        cls = layer["class_name"]
        cfg = layer.get("config", {})
        w_list = layer["weights"]
        if cls == "Conv2D" and len(w_list) >= 2:
            cur = _conv2d(cur, w_list[0], w_list[1], cfg)
        elif cls == "MaxPooling2D":
            cur = _maxpool2d(cur, cfg)
        elif cls == "BatchNormalization" and len(w_list) >= 4:
            gamma, beta, mean, var = w_list[:4]
            eps = float(cfg.get("epsilon", 1e-3))
            cur = gamma * (cur - mean) / np.sqrt(var + eps) + beta
        elif cls == "Activation":
            cur = _apply_activation(cur, cfg.get("activation"))
        elif cls == "Flatten":
            cur = cur.reshape(cur.shape[0], -1)
        elif cls == "Dense" and len(w_list) >= 2:
            if cur.ndim > 2:
                cur = cur.reshape(cur.shape[0], -1)
            z = cur @ w_list[0] + w_list[1]
            act = cfg.get("activation")
            if not act and id(layer) == last_dense_id:
                act = "softmax"
            cur = _apply_activation(z, act)

    probs = cur[0]
    if probs.min() < 0 or abs(float(probs.sum()) - 1.0) > 1e-2:
        probs = _apply_activation(probs, "softmax")
    return probs


try:
    LOADED_LAYERS = _decode_weights()
    MODEL_LOAD_ERROR: Optional[str] = None
except Exception as exc:
    LOADED_LAYERS = []
    MODEL_LOAD_ERROR = str(exc)

MIN_CONFIDENCE_PCT = 75.0
MIN_MARGIN_PCT = 25.0

def _has_non_digit_shape(tensor_4d) -> bool:
    # Inspect the 28x28 normalized grayscale tensor (1, 28, 28, 1)
    try:
        arr = tensor_4d[0, :, :, 0]
    except Exception:
        return False

    active = arr > 0.20
    rows_idx, cols_idx = active.nonzero()
    if rows_idx.size == 0 or cols_idx.size == 0:
        return False

    r_min, r_max = int(rows_idx.min()), int(rows_idx.max())
    c_min, c_max = int(cols_idx.min()), int(cols_idx.max())
    bbox_h = r_max - r_min + 1
    bbox_w = c_max - c_min + 1
    if bbox_h < 6 or bbox_w < 4:
        return False

    # 1. Detect >= 3 disconnected horizontal ink segments across >= 2 rows (e.g., A/E/H/M/W)
    multi_run_rows = 0
    for r in range(r_min + 1, r_max):
        row_active = active[r]
        runs = 0
        in_run = False
        for val in row_active:
            if val and not in_run:
                runs += 1
                in_run = True
            elif not val and in_run:
                in_run = False
        if runs >= 3:
            multi_run_rows += 1

    if multi_run_rows >= 2:
        return True

    # 2. Detect A-like triangular two-leg + crossbar shape:
    # Narrow peak near top, wide base near bottom, and wide horizontal span in middle band
    top_end = min(r_max + 1, r_min + max(2, bbox_h // 5))
    bot_start = max(r_min, r_max - max(2, bbox_h // 5) + 1)
    mid_start = min(r_max, r_min + max(2, bbox_h // 4))
    mid_end = max(mid_start + 1, r_max - max(2, bbox_h // 5) + 1)

    top_cols = active[r_min:top_end].any(axis=0).nonzero()[0]
    bot_cols = active[bot_start:r_max + 1].any(axis=0).nonzero()[0]
    mid_cols = active[mid_start:mid_end].any(axis=0).nonzero()[0]

    top_span = int(top_cols.max() - top_cols.min() + 1) if top_cols.size > 0 else 0
    bot_span = int(bot_cols.max() - bot_cols.min() + 1) if bot_cols.size > 0 else 0
    mid_span = int(mid_cols.max() - mid_cols.min() + 1) if mid_cols.size > 0 else 0

    if bbox_w >= 10 and top_span <= max(4, int(bbox_w * 0.25)) and bot_span >= max(8, int(bbox_w * 0.70)) and mid_span >= max(7, int(bbox_w * 0.65)):
        return True

# 3. Enclosed upper triangle + two splayed lower legs (catches wide-apex A)
    # Check if middle band has a continuous crossbar while lower band splits into 2 separate legs
    mid_r = r_min + int(bbox_h * 0.55)
    low_r = r_min + int(bbox_h * 0.80)
    if r_min < mid_r < low_r <= r_max:
        def count_runs(row_bool):
            runs, in_run = 0, False
            for v in row_bool:
                if v and not in_run:
                    runs += 1
                    in_run = True
                elif not v and in_run:
                    in_run = False
            return runs

        mid_runs = count_runs(active[mid_r])
        low_runs = count_runs(active[low_r])
        upper_gap_rows = sum(1 for r in range(r_min + 2, mid_r) if count_runs(active[r]) == 2)
        if mid_runs == 1 and low_runs == 2 and upper_gap_rows >= 2 and bot_span >= max(8, int(bbox_w * 0.65)):
            return True

    return False

def check_digit_input(top_conf_pct: float, top_3: list[dict], tensor_4d=None) -> tuple[bool, str]:
    if tensor_4d is not None and _has_non_digit_shape(tensor_4d):
        return False, "Invalid input: please draw digits 0 to 9."
    second_conf_pct = float(top_3[1]["confidence"]) if len(top_3) > 1 else 0.0
    margin_pct = float(top_conf_pct) - second_conf_pct
    if float(top_conf_pct) < MIN_CONFIDENCE_PCT or margin_pct < MIN_MARGIN_PCT:
        return False, "Invalid input: please draw digits 0 to 9."
    return True, ""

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
    email: str = Field(..., min_length=5, max_length=120)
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
@app.get("/api")
async def health():
    return {
        "status": "ok",
        "model_loaded": bool(LOADED_LAYERS),
        "layer_count": len(LOADED_LAYERS),
        "error": MODEL_LOAD_ERROR,
    }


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
@app.post("/api")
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

    is_valid_digit, invalid_msg = check_digit_input(top_conf, top_3, tensor_4d)
    return {
        "is_valid": is_valid_digit,
        "validation_message": invalid_msg,
        "predicted_digit": top_digit,
        "confidence": top_conf,
        "top_3": top_3,
        "latency_ms": latency_ms,
        "processed_image": preview_url,
        "engine": "CNN (MNIST Weights)",
    }


@app.post("/api/contact")
@app.post("/contact")
async def submit_contact(payload: ContactRequest):
    if not EMAIL_RE.match(payload.email.strip()):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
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