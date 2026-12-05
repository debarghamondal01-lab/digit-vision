# Digit Vision: 3D Handwritten Digit Recognition Platform

A full-stack Machine Learning web application that classifies handwritten digits (0 to 9) drawn on an HTML5 canvas using a Convolutional Neural Network (CNN) trained on MNIST, paired with a real-time Three.js WebGL 3D neural network and voxel visualizer.

## Features

- **Real-Time CNN Inference:** Draw any digit (0-9) with mouse, trackpad, or touch to get Top-1 prediction, Top-3 Softmax probabilities, measured latency (ms), and the exact 28x28 preprocessed MNIST tensor preview.
- **Interactive 3D WebGL Viewport (Three.js r187):**
  - **3D CNN Layers Mode:** Rotating 3D layer stack with animated forward-pass signal pulses and highlighted output class pillars (0-9).
  - **3D Digit Voxel Mode:** Extrudes your drawn 28x28 digit into lit 3D cubes scaled by pixel intensity.
  - **360-Degree Inspection:** Click and drag (or touch-drag) to orbit around the 3D scene, plus pause/resume controls.
- **Live 3D Architectural Background:** Subtle Three.js WebGL perspective grid and drifting neural nodes synced with Dark and Light themes.
- **Hardened FastAPI Backend:** Strict Content Security Policy (CSP), X-Frame-Options, X-Content-Type-Options, CORS restriction, PNG payload validation, IP rate limiting, and honeypot + arithmetic spam protection on /api/contact.
- **Self-Contained Vendor Assets:** Three.js is bundled locally under ssets/vendor/ for offline reliability and strict CSP compliance.

## Model Summary

| Metric | Value |
| --- | --- |
| Architecture | 2x Conv2D + 2x MaxPooling2D + Flatten + Dense(128) + Dropout(0.5) + Dense(10) |
| Dataset | MNIST (70,000 grayscale 28x28 images) |
| Training Accuracy | 98.38% |
| Validation Accuracy | 99.12% |
| Total Parameters | 225,034 |
| Framework | TensorFlow 2.21 / Keras |
| 3D Engine | Three.js r187 (WebGL) |

## Project Structure

- main.py — Hardened FastAPI server, MNIST preprocessing pipeline, TensorFlow inference, and routing.
- digit_cnn.h5 — Pre-trained Keras CNN model weights.
- index.html, model.html, contact.html, 	hank-you.html, privacy.html, 	erms.html, 404.html — Multi-page frontend with SEO metadata and Open Graph tags.
- ssets/bg3d.js & ssets/scene3d.js — Three.js WebGL background and interactive 3D CNN/Voxel engine.
- ssets/script.js, ssets/site.js, ssets/contact.js, ssets/style.css — Canvas drawing, theme switching, form validation, and styling.
- ssets/vendor/ — Local Three.js r187 ES module files.

## Run Locally

```bash
git clone https://github.com/debarghamondal01-lab/digit-vision.git
cd digit-vision
python -m pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in your browser.

## Author

**Debargha Mondal** | GitHub: [@debarghamondal01-lab](https://github.com/debarghamondal01-lab)

## License

Released under the [MIT License](LICENSE).