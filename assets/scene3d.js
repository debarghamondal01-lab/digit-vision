(function initInteractive3DScene() {
    const canvas = document.getElementById("scene3dCanvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");

    let mode = canvas.dataset.defaultMode || "cnn";
    let paused = false;
    let predictedClass = -1;
    let pulse = 0;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    // Interactive 3D camera orbit & zoom
    let rotY = -0.58;
    let rotX = 0.28;
    let zoom = 1.0;
    let dragging = false;
    let lastX = 0;
    let lastY = 0;

    function makeDefaultVoxels() {
        const pattern = [
            "00000000000000", "00111111111000", "00111111111000",
            "00000000110000", "00000001100000", "00000011000000",
            "00000110000000", "00000110000000", "00001100000000",
            "00001100000000", "00011000000000", "00011000000000",
            "00000000000000", "00000000000000"
        ];
        const pts = [];
        for (let r = 0; r < 14; r++) {
            for (let c = 0; c < 14; c++) {
                if (pattern[r][c] === "1") pts.push({ x: c - 6.5, y: r - 6.5, v: 0.9 });
            }
        }
        return pts;
    }

    let voxels = makeDefaultVoxels();

    function resize() {
        dpr = Math.min(window.devicePixelRatio || 1, 2);
        const rect = canvas.getBoundingClientRect();
        const w = Math.max(300, Math.floor(rect.width || 720));
        const h = Math.max(280, Math.floor(rect.height || 360));
        canvas.width = w * dpr;
        canvas.height = h * dpr;
    }
    resize();
    window.addEventListener("resize", resize);

    function project(x, y, z, w, h) {
        const cy = Math.cos(rotY), sy = Math.sin(rotY);
        const cx = Math.cos(rotX), sx = Math.sin(rotX);
        const x1 = x * cy - z * sy;
        const z1 = x * sy + z * cy;
        const y2 = y * cx - z1 * sx;
        const z2 = y * sx + z1 * cx;
        const dist = 7.4;
        const fov = Math.min(w, h) * 1.18 * zoom;
        const scale = fov / Math.max(1.5, dist + z2);
        return { x: w * 0.5 + x1 * scale, y: h * 0.5 + y2 * scale, z: z2 };
    }

    function draw3DBox(cx, cy, cz, sx, sy, sz, colors, w, h) {
        const hx = sx / 2, hy = sy / 2, hz = sz / 2;
        const v = [
            project(cx - hx, cy - hy, cz - hz, w, h),
            project(cx + hx, cy - hy, cz - hz, w, h),
            project(cx + hx, cy + hy, cz - hz, w, h),
            project(cx - hx, cy + hy, cz - hz, w, h),
            project(cx - hx, cy - hy, cz + hz, w, h),
            project(cx + hx, cy - hy, cz + hz, w, h),
            project(cx + hx, cy + hy, cz + hz, w, h),
            project(cx - hx, cy + hy, cz + hz, w, h)
        ];
        const faces = [
            { idx: [0, 1, 2, 3], fill: colors.back },
            { idx: [4, 5, 6, 7], fill: colors.front },
            { idx: [0, 1, 5, 4], fill: colors.top },
            { idx: [2, 3, 7, 6], fill: colors.bottom },
            { idx: [1, 2, 6, 5], fill: colors.right },
            { idx: [0, 3, 7, 4], fill: colors.left }
        ];
        faces.sort((a, b) => {
            const za = a.idx.reduce((s, i) => s + v[i].z, 0);
            const zb = b.idx.reduce((s, i) => s + v[i].z, 0);
            return zb - za;
        });
        for (let i = 3; i < 6; i++) {
            const f = faces[i];
            ctx.beginPath();
            ctx.moveTo(v[f.idx[0]].x, v[f.idx[0]].y);
            for (let k = 1; k < 4; k++) ctx.lineTo(v[f.idx[k]].x, v[f.idx[k]].y);
            ctx.closePath();
            ctx.fillStyle = f.fill;
            ctx.fill();
            ctx.strokeStyle = colors.edge;
            ctx.lineWidth = 0.9 * dpr;
            ctx.stroke();
        }
    }

    function getThemeColors() {
        const light = document.documentElement.getAttribute("data-theme") === "light";
        return light ? {
            bg: "#dbe4ee",
            grid: "rgba(15, 23, 42, 0.25)",
            text: "#0b1120",
            muted: "#1e293b",
            slab: { front: "rgba(29,78,216,0.58)", back: "rgba(30,58,138,0.45)", top: "rgba(37,99,235,0.72)", bottom: "rgba(30,64,175,0.5)", left: "rgba(29,78,216,0.62)", right: "rgba(37,99,235,0.62)", edge: "#0b1120" },
            slabActive: { front: "rgba(4,120,87,0.72)", back: "rgba(6,95,70,0.55)", top: "rgba(5,150,105,0.84)", bottom: "rgba(6,78,59,0.6)", left: "rgba(4,120,87,0.72)", right: "rgba(5,150,105,0.72)", edge: "#064e3b" },
            voxel: { front: "#1d4ed8", back: "#0b1120", top: "#2563eb", bottom: "#1e3a8a", left: "#1e40af", right: "#1d4ed8", edge: "#0b1120" },
            win: { front: "#047857", back: "#064e3b", top: "#059669", bottom: "#064e3b", left: "#047857", right: "#059669", edge: "#0b1120" }
        } : {
            bg: "#0b0e14",
            grid: "rgba(148, 163, 184, 0.12)",
            text: "#e6ebf2",
            muted: "#93a1b7",
            slab: { front: "rgba(59,130,246,0.22)", back: "rgba(30,58,138,0.18)", top: "rgba(96,165,250,0.28)", bottom: "rgba(23,37,84,0.22)", left: "rgba(37,99,235,0.24)", right: "rgba(59,130,246,0.24)", edge: "#3b82f6" },
            slabActive: { front: "rgba(16,185,129,0.35)", back: "rgba(6,95,70,0.25)", top: "rgba(110,231,183,0.42)", bottom: "rgba(6,78,59,0.3)", left: "rgba(5,150,105,0.32)", right: "rgba(52,211,153,0.32)", edge: "#10b981" },
            voxel: { front: "#3b82f6", back: "#1e3a8a", top: "#93c5fd", bottom: "#172554", left: "#2563eb", right: "#60a5fa", edge: "#0b0e14" },
            win: { front: "#10b981", back: "#065f46", top: "#6ee7b7", bottom: "#064e3b", left: "#059669", right: "#34d399", edge: "#0b0e14" }
        };
    }

    function drawFloor(pal, w, h) {
        ctx.strokeStyle = pal.grid;
        ctx.lineWidth = 1 * dpr;
        for (let i = -4; i <= 4; i++) {
            const a = project(i * 0.85, 1.55, -2.8, w, h);
            const b = project(i * 0.85, 1.55, 2.8, w, h);
            ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
        }
        for (let j = -3; j <= 3; j++) {
            const a = project(-3.4, 1.55, j * 0.9, w, h);
            const b = project(3.4, 1.55, j * 0.9, w, h);
            ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
        }
    }

    function renderCNN(pal, w, h) {
        drawFloor(pal, w, h);
        const layers = [
            { x: -2.6, count: 1, size: 1.75, name: "Input 28x28" },
            { x: -1.55, count: 3, size: 1.4, name: "Conv2D 32" },
            { x: -0.4, count: 4, size: 1.08, name: "Conv2D 64" },
            { x: 0.7, count: 1, size: 0.68, name: "Flatten" },
            { x: 1.55, count: 1, size: 0.54, name: "Dense 128" }
        ];

        const items = [];
        layers.forEach((L, li) => {
            const active = Math.abs(pulse * 5 - li) < 0.65;
            for (let i = 0; i < L.count; i++) {
                const px = L.x + (i - (L.count - 1) / 2) * 0.16;
                const p = project(px, 0, 0, w, h);
                items.push({
                    z: p.z,
                    draw: () => draw3DBox(px, 0, 0, 0.08, L.size, L.size, active ? pal.slabActive : pal.slab, w, h)
                });
            }
        });

        for (let d = 0; d < 10; d++) {
            const cy = (d - 4.5) * 0.23;
            const win = d === predictedClass;
            const p = project(2.55, cy, 0, w, h);
            items.push({
                z: p.z,
                draw: () => draw3DBox(2.55, cy, 0, win ? 0.42 : 0.2, 0.16, 0.24, win ? pal.win : pal.voxel, w, h)
            });
        }

        items.sort((a, b) => b.z - a.z);
        items.forEach((it) => it.draw());

        // Forward-pass glowing beam & traveling signal sphere
        const targetY = predictedClass >= 0 ? (predictedClass - 4.5) * 0.23 : 0;
        const p0 = project(-2.6, 0, 0, w, h);
        const p1 = project(2.55, targetY, 0, w, h);
        ctx.strokeStyle = "#10b981";
        ctx.globalAlpha = 0.45;
        ctx.lineWidth = 2 * dpr;
        ctx.beginPath(); ctx.moveTo(p0.x, p0.y); ctx.lineTo(p1.x, p1.y); ctx.stroke();
        ctx.globalAlpha = 1;

        const bx = -2.6 + pulse * 5.15;
        const by = targetY * Math.max(0, (pulse - 0.72) / 0.28);
        const bp = project(bx, by, 0, w, h);
        ctx.fillStyle = "#10b981";
        ctx.beginPath(); ctx.arc(bp.x, bp.y, 5 * dpr, 0, Math.PI * 2); ctx.fill();

        // Layer captions
        ctx.font = `${11 * dpr}px Consolas, monospace`;
        ctx.fillStyle = pal.text;
        ctx.textAlign = "center";
        layers.forEach((L) => {
            const lp = project(L.x, 1.38, 0, w, h);
            ctx.fillText(L.name, lp.x, lp.y);
        });
        const op = project(2.55, 1.38, 0, w, h);
        ctx.fillText(predictedClass >= 0 ? `Class: ${predictedClass}` : "Output 0-9", op.x, op.y);
    }

    function renderVoxels(pal, w, h) {
        drawFloor(pal, w, h);
        const step = 0.19;
        const list = voxels.map((pt) => {
            const wx = pt.x * step;
            const wy = pt.y * step;
            const sz = 0.22 + pt.v * 0.52;
            const p = project(wx, wy, 0, w, h);
            return { wx, wy, sz, z: p.z };
        });
        list.sort((a, b) => b.z - a.z);
        for (const c of list) {
            draw3DBox(c.wx, c.wy, 0, step * 0.92, step * 0.92, c.sz, pal.voxel, w, h);
        }
    }

    function frame() {
        const w = canvas.width, h = canvas.height;
        const pal = getThemeColors();
        ctx.fillStyle = pal.bg;
        ctx.fillRect(0, 0, w, h);

        if (!paused) {
            if (!dragging) rotY += mode === "voxel" ? 0.011 : 0.005;
            pulse = (pulse + 0.009) % 1;
        }

        if (mode === "voxel") renderVoxels(pal, w, h);
        else renderCNN(pal, w, h);

        // Top-left interactive hint badge
        ctx.font = `${11 * dpr}px Consolas, monospace`;
        ctx.fillStyle = pal.muted;
        ctx.textAlign = "left";
        ctx.fillText("Drag to rotate 360 deg | Scroll to zoom", 14 * dpr, 22 * dpr);

        requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);

    // Mouse + Touch 360-degree drag orbit + wheel zoom
    function startDrag(x, y) { dragging = true; lastX = x; lastY = y; }
    function moveDrag(x, y) {
        if (!dragging) return;
        rotY += (x - lastX) * 0.009;
        rotX = Math.max(-1.05, Math.min(1.05, rotX + (y - lastY) * 0.007));
        lastX = x; lastY = y;
    }
    function endDrag() { dragging = false; }

    canvas.addEventListener("mousedown", (e) => startDrag(e.clientX, e.clientY));
    window.addEventListener("mousemove", (e) => moveDrag(e.clientX, e.clientY));
    window.addEventListener("mouseup", endDrag);
    canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        zoom = Math.max(0.65, Math.min(1.75, zoom + (e.deltaY < 0 ? 0.08 : -0.08)));
    }, { passive: false });
    canvas.addEventListener("touchstart", (e) => {
        if (e.touches.length === 1) startDrag(e.touches[0].clientX, e.touches[0].clientY);
    }, { passive: true });
    canvas.addEventListener("touchmove", (e) => {
        if (dragging && e.touches.length === 1) moveDrag(e.touches[0].clientX, e.touches[0].clientY);
    }, { passive: true });
    window.addEventListener("touchend", endDrag);

    const modeCnnBtn = document.getElementById("modeCnnBtn");
    const modeVoxelBtn = document.getElementById("modeVoxelBtn");
    const pause3dBtn = document.getElementById("pause3dBtn");

    function syncBtns() {
        if (modeCnnBtn) modeCnnBtn.classList.toggle("btn-primary", mode === "cnn");
        if (modeVoxelBtn) modeVoxelBtn.classList.toggle("btn-primary", mode === "voxel");
    }
    syncBtns();

    if (modeCnnBtn) modeCnnBtn.addEventListener("click", () => { mode = "cnn"; syncBtns(); });
    if (modeVoxelBtn) modeVoxelBtn.addEventListener("click", () => { mode = "voxel"; syncBtns(); });
    if (pause3dBtn) {
        pause3dBtn.addEventListener("click", () => {
            paused = !paused;
            pause3dBtn.textContent = paused ? "Resume 3D" : "Pause 3D";
        });
    }

    window.DigitVision3D = {
        updateFromPrediction(dataUrl, digit) {
            predictedClass = typeof digit === "number" ? digit : -1;
            pulse = 0;
            if (!dataUrl) return;
            const img = new Image();
            img.onload = () => {
                const off = document.createElement("canvas");
                off.width = 14; off.height = 14;
                const octx = off.getContext("2d");
                octx.drawImage(img, 0, 0, 14, 14);
                const px = octx.getImageData(0, 0, 14, 14).data;
                const next = [];
                for (let r = 0; r < 14; r++) {
                    for (let c = 0; c < 14; c++) {
                        const v = px[(r * 14 + c) * 4] / 255;
                        if (v > 0.14) next.push({ x: c - 6.5, y: r - 6.5, v });
                    }
                }
                if (next.length > 0) voxels = next;
            };
            img.src = dataUrl;
        },
        reset() {
            predictedClass = -1;
            voxels = makeDefaultVoxels();
        }
    };
})();