(function initClassifier() {
    const canvas = document.getElementById("drawCanvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const clearBtn = document.getElementById("clearBtn");
    const predictBtn = document.getElementById("predictBtn");
    const predictedDigitEl = document.getElementById("predictedDigit");
    const confidenceTextEl = document.getElementById("confidenceText");
    const top3ListEl = document.getElementById("top3List");
    const tensorPreviewEl = document.getElementById("tensorPreview");
    const runtimeEngineEl = document.getElementById("runtimeEngine");
    const runtimeLatencyEl = document.getElementById("runtimeLatency");
    const BLANK = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcCAAAAABXZoBIAAAAFklEQVR4nGNgGAWjYBSMglEwCkYPAAADQAABkX3M8QAAAABJRU5ErkJggg==";

    let isDrawing = false, hasStroke = false, lastX = 0, lastY = 0;

    function resetCanvas() {
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.strokeStyle = "#000000";
        ctx.lineWidth = 18;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        hasStroke = false;
    }
    resetCanvas();

    function getCoords(e) {
        const r = canvas.getBoundingClientRect();
        const pt = (e.touches && e.touches.length > 0) ? e.touches[0] : e;
        return {
            x: (pt.clientX - r.left) * (canvas.width / r.width),
            y: (pt.clientY - r.top) * (canvas.height / r.height)
        };
    }

    function startDrawing(e) {
        e.preventDefault();
        isDrawing = true;
        hasStroke = true;
        const { x, y } = getCoords(e);
        lastX = x;
        lastY = y;
        ctx.beginPath();
        ctx.arc(x, y, ctx.lineWidth / 2, 0, Math.PI * 2);
        ctx.fillStyle = "#000000";
        ctx.fill();
    }

    function draw(e) {
        if (!isDrawing) return;
        e.preventDefault();
        const { x, y } = getCoords(e);
        ctx.beginPath();
        ctx.moveTo(lastX, lastY);
        ctx.lineTo(x, y);
        ctx.stroke();
        lastX = x;
        lastY = y;
    }

    function stopDrawing(e) {
        if (e) e.preventDefault();
        isDrawing = false;
    }

    canvas.addEventListener("mousedown", startDrawing);
    canvas.addEventListener("mousemove", draw);
    canvas.addEventListener("mouseup", stopDrawing);
    canvas.addEventListener("mouseleave", stopDrawing);
    canvas.addEventListener("touchstart", startDrawing, { passive: false });
    canvas.addEventListener("touchmove", draw, { passive: false });
    canvas.addEventListener("touchend", stopDrawing, { passive: false });
    canvas.addEventListener("touchcancel", stopDrawing, { passive: false });

    clearBtn.addEventListener("click", () => {
        resetCanvas();
        predictedDigitEl.classList.remove("is-invalid");
        predictedDigitEl.textContent = "-";
        confidenceTextEl.classList.remove("status-error");
        confidenceTextEl.textContent = "Draw a digit between 0 and 9, then click Predict.";
        top3ListEl.innerHTML = '<p class="helper-note">No prediction run yet.</p>';
        tensorPreviewEl.src = BLANK;
        runtimeLatencyEl.textContent = "Inference: -";
        if (window.DigitVision3D) window.DigitVision3D.reset();
    });

    predictBtn.addEventListener("click", async () => {
        if (!hasStroke) {
            confidenceTextEl.classList.add("status-error");
            confidenceTextEl.textContent = "Canvas is blank. Draw a digit between 0 and 9.";
            return;
        }
        predictBtn.disabled = true;
        predictBtn.textContent = "Running...";
        try {
            const res = await fetch("/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ image: canvas.toDataURL("image/png") })
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) throw new Error(data.detail || "Prediction failed.");

            const top3Arr = Array.isArray(data.top_3) ? data.top_3 : [];
            const secondConf = top3Arr.length > 1 ? Number(top3Arr[1].confidence) : 0;
            const top1Conf = Number(data.confidence);
            const isValid = typeof data.is_valid === "boolean"
                ? data.is_valid
                : (top1Conf >= 75.0 && (top1Conf - secondConf) >= 25.0);
            const invalidMessage = data.validation_message || "Invalid input: please draw digits 0 to 9.";

            tensorPreviewEl.src = data.processed_image || BLANK;
            if (data.engine) runtimeEngineEl.textContent = `Runtime: ${data.engine}`;
            if (typeof data.latency_ms !== "undefined") runtimeLatencyEl.textContent = `Inference: ${data.latency_ms} ms`;

            if (!isValid) {
                predictedDigitEl.textContent = "!";
                predictedDigitEl.classList.add("is-invalid");
                predictedDigitEl.classList.remove("digit-flip");
                confidenceTextEl.classList.add("status-error");
                confidenceTextEl.textContent = invalidMessage;
                top3ListEl.innerHTML = `<p class="helper-note invalid-note">${invalidMessage}</p>`;
                if (window.DigitVision3D && typeof window.DigitVision3D.reset === "function") {
                    window.DigitVision3D.reset();
                }
            } else {
                predictedDigitEl.classList.remove("is-invalid");
                predictedDigitEl.textContent = String(data.predicted_digit);
                predictedDigitEl.classList.remove("digit-flip");
                void predictedDigitEl.offsetWidth;
                predictedDigitEl.classList.add("digit-flip");
                confidenceTextEl.classList.remove("status-error");
                confidenceTextEl.textContent = `Top-1 confidence: ${data.confidence}%`;

                top3ListEl.innerHTML = "";
                top3Arr.forEach((item) => {
                    const row = document.createElement("div");
                    row.className = "top3-row";
                    row.innerHTML = `<span class="top3-digit mono">${item.digit}</span><div class="top3-bar"><div class="top3-bar-fill" style="width:${item.confidence}%"></div></div><span class="top3-confidence mono">${Number(item.confidence).toFixed(2)}%</span>`;
                    top3ListEl.appendChild(row);
                });

                if (window.DigitVision3D) {
                    window.DigitVision3D.updateFromPrediction(data.processed_image, data.predicted_digit);
                }
                if (typeof window.trackEvent === "function") {
                    window.trackEvent("digit_predicted", { predicted_digit: data.predicted_digit });
                }
            }
        } catch (err) {
            predictedDigitEl.textContent = "-";
            confidenceTextEl.classList.add("status-error");
            confidenceTextEl.textContent = err.message || "Could not reach server.";
        } finally {
            predictBtn.disabled = false;
            predictBtn.textContent = "Predict";
        }
    });
})();