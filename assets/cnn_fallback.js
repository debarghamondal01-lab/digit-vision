(function installCnnFallback() {
    let cachedLayers = null;

    function decodeFloat32(b64) {
        const bin = atob(b64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        return new Float32Array(bytes.buffer);
    }

    async function loadLayers() {
        if (cachedLayers) return cachedLayers;
        const res = await origFetch("/assets/cnn_weights.json");
        if (!res.ok) throw new Error("Unable to load CNN weights.");
        const raw = await res.json();
        cachedLayers = (raw.layers || []).map((l) => ({
            class_name: l.class_name,
            config: l.config || {},
            weights: (l.weights || []).map((w) => ({
                shape: w.shape,
                data: decodeFloat32(w.data)
            }))
        }));
        return cachedLayers;
    }

    function applyAct(arr, name) {
        if (name === "relu") {
            for (let i = 0; i < arr.length; i++) if (arr[i] < 0) arr[i] = 0;
        } else if (name === "softmax") {
            let max = -Infinity;
            for (let i = 0; i < arr.length; i++) if (arr[i] > max) max = arr[i];
            let sum = 0;
            for (let i = 0; i < arr.length; i++) {
                arr[i] = Math.exp(arr[i] - max);
                sum += arr[i];
            }
            for (let i = 0; i < arr.length; i++) arr[i] /= sum;
        } else if (name === "sigmoid") {
            for (let i = 0; i < arr.length; i++) arr[i] = 1 / (1 + Math.exp(-arr[i]));
        } else if (name === "tanh") {
            for (let i = 0; i < arr.length; i++) arr[i] = Math.tanh(arr[i]);
        }
        return arr;
    }

    function runCnn(tensor28, layers) {
        let data = tensor28;
        let shape = [28, 28, 1];
        const denseLayers = layers.filter((l) => l.class_name === "Dense" && l.weights.length >= 2);
        const lastDense = denseLayers[denseLayers.length - 1];

        for (const layer of layers) {
            const cls = layer.class_name;
            const cfg = layer.config || {};
            if (cls === "Conv2D" && layer.weights.length >= 2) {
                const [H, W, cIn] = shape;
                const [kH, kW, , cOut] = layer.weights[0].shape;
                const k = layer.weights[0].data;
                const b = layer.weights[1].data;
                const [sh, sw] = cfg.strides || [1, 1];
                const same = String(cfg.padding || "valid").toLowerCase() === "same";
                const outH = same ? Math.ceil(H / sh) : Math.floor((H - kH) / sh) + 1;
                const outW = same ? Math.ceil(W / sw) : Math.floor((W - kW) / sw) + 1;
                const padH = same ? Math.max((outH - 1) * sh + kH - H, 0) : 0;
                const padW = same ? Math.max((outW - 1) * sw + kW - W, 0) : 0;
                const pt = Math.floor(padH / 2), pl = Math.floor(padW / 2);
                const out = new Float32Array(outH * outW * cOut);

                for (let oy = 0; oy < outH; oy++) {
                    for (let ox = 0; ox < outW; ox++) {
                        const outBase = (oy * outW + ox) * cOut;
                        for (let co = 0; co < cOut; co++) out[outBase + co] = b[co];
                        for (let ky = 0; ky < kH; ky++) {
                            const iy = oy * sh + ky - pt;
                            if (iy < 0 || iy >= H) continue;
                            for (let kx = 0; kx < kW; kx++) {
                                const ix = ox * sw + kx - pl;
                                if (ix < 0 || ix >= W) continue;
                                const inBase = (iy * W + ix) * cIn;
                                for (let ci = 0; ci < cIn; ci++) {
                                    const xVal = data[inBase + ci];
                                    if (xVal === 0) continue;
                                    const kBase = ((ky * kW + kx) * cIn + ci) * cOut;
                                    for (let co = 0; co < cOut; co++) {
                                        out[outBase + co] += xVal * k[kBase + co];
                                    }
                                }
                            }
                        }
                    }
                }
                data = applyAct(out, cfg.activation);
                shape = [outH, outW, cOut];
            } else if (cls === "MaxPooling2D") {
                const [H, W, C] = shape;
                const [ph, pw] = cfg.pool_size || [2, 2];
                const [sh, sw] = cfg.strides || [ph, pw];
                const outH = Math.floor((H - ph) / sh) + 1;
                const outW = Math.floor((W - pw) / sw) + 1;
                const out = new Float32Array(outH * outW * C);
                out.fill(-Infinity);
                for (let oy = 0; oy < outH; oy++) {
                    for (let ox = 0; ox < outW; ox++) {
                        const outBase = (oy * outW + ox) * C;
                        for (let py = 0; py < ph; py++) {
                            const iy = oy * sh + py;
                            for (let px = 0; px < pw; px++) {
                                const ix = ox * sw + px;
                                const inBase = (iy * W + ix) * C;
                                for (let c = 0; c < C; c++) {
                                    const v = data[inBase + c];
                                    if (v > out[outBase + c]) out[outBase + c] = v;
                                }
                            }
                        }
                    }
                }
                data = out;
                shape = [outH, outW, C];
            } else if (cls === "BatchNormalization" && layer.weights.length >= 4) {
                const gamma = layer.weights[0].data;
                const beta = layer.weights[1].data;
                const mean = layer.weights[2].data;
                const vari = layer.weights[3].data;
                const eps = cfg.epsilon || 1e-3;
                const C = gamma.length;
                const out = new Float32Array(data.length);
                for (let i = 0; i < data.length; i++) {
                    const c = i % C;
                    out[i] = gamma[c] * (data[i] - mean[c]) / Math.sqrt(vari[c] + eps) + beta[c];
                }
                data = out;
            } else if (cls === "Activation") {
                data = applyAct(data, cfg.activation);
            } else if (cls === "Flatten") {
                shape = [data.length];
            } else if (cls === "Dense" && layer.weights.length >= 2) {
                const [inDim, outDim] = layer.weights[0].shape;
                const Wmat = layer.weights[0].data;
                const b = layer.weights[1].data;
                const out = new Float32Array(outDim);
                for (let j = 0; j < outDim; j++) out[j] = b[j];
                for (let i = 0; i < inDim; i++) {
                    const xv = data[i];
                    if (xv === 0) continue;
                    const wBase = i * outDim;
                    for (let j = 0; j < outDim; j++) out[j] += xv * Wmat[wBase + j];
                }
                let act = cfg.activation;
                if (!act && layer === lastDense) act = "softmax";
                data = applyAct(out, act);
                shape = [outDim];
            }
        }
        return data;
    }

    function preprocessDataUrl(dataUrl) {
        return new Promise((resolve, reject) => {
            const img = new Image();
            img.onload = () => {
                const src = document.createElement("canvas");
                src.width = img.width;
                src.height = img.height;
                const sctx = src.getContext("2d");
                sctx.fillStyle = "#ffffff";
                sctx.fillRect(0, 0, src.width, src.height);
                sctx.drawImage(img, 0, 0);
                const px = sctx.getImageData(0, 0, src.width, src.height).data;

                let minX = src.width, minY = src.height, maxX = -1, maxY = -1;
                const inv = new Uint8ClampedArray(src.width * src.height);
                for (let y = 0; y < src.height; y++) {
                    for (let x = 0; x < src.width; x++) {
                        const i = (y * src.width + x) * 4;
                        const gray = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
                        const v = Math.round(255 - gray);
                        inv[y * src.width + x] = v;
                        if (v > 30) {
                            if (x < minX) minX = x;
                            if (x > maxX) maxX = x;
                            if (y < minY) minY = y;
                            if (y > maxY) maxY = y;
                        }
                    }
                }
                if (maxX < minX || maxY < minY) {
                    reject(new Error("No digit stroke detected on the canvas."));
                    return;
                }

                const cw = maxX - minX + 1;
                const ch = maxY - minY + 1;
                const crop = document.createElement("canvas");
                crop.width = cw;
                crop.height = ch;
                const cctx = crop.getContext("2d");
                const cimg = cctx.createImageData(cw, ch);
                for (let y = 0; y < ch; y++) {
                    for (let x = 0; x < cw; x++) {
                        const v = inv[(minY + y) * src.width + (minX + x)];
                        const o = (y * cw + x) * 4;
                        cimg.data[o] = v; cimg.data[o + 1] = v; cimg.data[o + 2] = v; cimg.data[o + 3] = 255;
                    }
                }
                cctx.putImageData(cimg, 0, 0);

                let nw, nh;
                if (cw >= ch) { nw = 20; nh = Math.max(1, Math.round(ch * (20 / cw))); }
                else { nh = 20; nw = Math.max(1, Math.round(cw * (20 / ch))); }

                const box = document.createElement("canvas");
                box.width = 28;
                box.height = 28;
                const bctx = box.getContext("2d");
                bctx.fillStyle = "#000000";
                bctx.fillRect(0, 0, 28, 28);
                bctx.drawImage(crop, Math.floor((28 - nw) / 2), Math.floor((28 - nh) / 2), nw, nh);

                const bpx = bctx.getImageData(0, 0, 28, 28).data;
                const tensor = new Float32Array(28 * 28);
                for (let i = 0; i < 28 * 28; i++) tensor[i] = bpx[i * 4] / 255.0;

                const prev = document.createElement("canvas");
                prev.width = 112;
                prev.height = 112;
                const pctx = prev.getContext("2d");
                pctx.imageSmoothingEnabled = false;
                pctx.drawImage(box, 0, 0, 112, 112);

                resolve({ tensor, previewUrl: prev.toDataURL("image/png") });
            };
            img.onerror = () => reject(new Error("Invalid image data."));
            img.src = dataUrl;
        });
    }

    async function predictClientSide(dataUrl) {
        const layers = await loadLayers();
        const { tensor, previewUrl } = await preprocessDataUrl(dataUrl);
        const t0 = performance.now();
        const probs = runCnn(tensor, layers);
        const latencyMs = Math.round((performance.now() - t0) * 100) / 100;

        const indices = Array.from({ length: probs.length }, (_, i) => i).sort((a, b) => probs[b] - probs[a]);
        const topDigit = indices[0];
        const topConf = Math.round(probs[topDigit] * 10000) / 100;
        const top3 = indices.slice(0, 3).map((d) => ({
            digit: d,
            confidence: Math.round(probs[d] * 10000) / 100
        }));

        return {
            predicted_digit: topDigit,
            confidence: topConf,
            top_3: top3,
            latency_ms: latencyMs,
            processed_image: previewUrl,
            engine: "CNN (MNIST Weights)"
        };
    }

    const origFetch = window.fetch.bind(window);
    window.fetch = async function (input, init) {
        const url = typeof input === "string" ? input : (input && input.url) || "";
        const method = ((init && init.method) || "GET").toUpperCase();
        if (method === "POST" && /\/predict(?:\?.*)?$/.test(url)) {
            try {
                const resp = await origFetch(input, init);
                if (resp.ok) return resp;
            } catch (_) {}
            try {
                const body = JSON.parse((init && init.body) || "{}");
                const result = await predictClientSide(body.image);
                return new Response(JSON.stringify(result), {
                    status: 200,
                    headers: { "Content-Type": "application/json" }
                });
            } catch (err) {
                return new Response(JSON.stringify({ detail: err.message || "Prediction failed." }), {
                    status: 400,
                    headers: { "Content-Type": "application/json" }
                });
            }
        }
        return origFetch(input, init);
    };
})();