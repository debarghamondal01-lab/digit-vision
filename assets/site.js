window.DIGIT_VISION_CONFIG = {
    gaMeasurementId: ""
};

(function initThemeAndGlassShatter() {
    const saved = localStorage.getItem("digit-vision-theme") || "dark";
    document.documentElement.setAttribute("data-theme", saved);
    let animating = false;

    function buildVoronoiLikeShards(cols, rows, w, h) {
        const pts = [];
        for (let r = 0; r <= rows; r++) {
            const rowPts = [];
            for (let c = 0; c <= cols; c++) {
                let x = (c / cols) * w;
                let y = (r / rows) * h;
                if (c > 0 && c < cols) x += (Math.random() - 0.5) * (w / cols) * 0.65;
                if (r > 0 && r < rows) y += (Math.random() - 0.5) * (h / rows) * 0.65;
                rowPts.push({ x, y });
            }
            pts.push(rowPts);
        }

        const shards = [];
        const cx0 = w * 0.52;
        const cy0 = h * 0.46;

        for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
                const p00 = pts[r][c];
                const p10 = pts[r][c + 1];
                const p11 = pts[r + 1][c + 1];
                const p01 = pts[r + 1][c];
                const quads = [
                    [p00, p10, p11],
                    [p00, p11, p01]
                ];
                for (const poly of quads) {
                    const mx = (poly[0].x + poly[1].x + poly[2].x) / 3;
                    const my = (poly[0].y + poly[1].y + poly[2].y) / 3;
                    const dx = mx - cx0;
                    const dy = my - cy0;
                    const dist = Math.hypot(dx, dy) + 1;
                    const nx = dx / dist;
                    const ny = dy / dist;
                    const delay = Math.min(0.22, (dist / Math.max(w, h)) * 0.25);

                    shards.push({
                        poly,
                        mx,
                        my,
                        vx: nx * (360 + Math.random() * 260) + (Math.random() - 0.5) * 90,
                        vy: ny * (240 + Math.random() * 220) + 320 + Math.random() * 180,
                        vz: -180 - Math.random() * 240,
                        rx: (Math.random() - 0.5) * 3.2,
                        ry: (Math.random() - 0.5) * 3.2,
                        rz: (Math.random() - 0.5) * 2.4,
                        thickness: 6 + Math.random() * 6,
                        delay
                    });
                }
            }
        }
        return shards;
    }

    function runGlassCrackTransition(fromTheme, toTheme) {
        if (animating) return;
        animating = true;

        const w = window.innerWidth;
        const h = window.innerHeight;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);

        const overlay = document.createElement("div");
        overlay.id = "glassShatterOverlay";
        overlay.setAttribute("aria-hidden", "true");

        const canvas = document.createElement("canvas");
        canvas.id = "glassShatterCanvas";
        canvas.width = Math.floor(w * dpr);
        canvas.height = Math.floor(h * dpr);
        overlay.appendChild(canvas);
        document.body.appendChild(overlay);

        // Switch theme underneath immediately so shards reveal the new theme as they shatter
        document.documentElement.setAttribute("data-theme", toTheme);
        localStorage.setItem("digit-vision-theme", toTheme);
        window.dispatchEvent(new CustomEvent("dv-theme-change", { detail: toTheme }));

        const ctx = canvas.getContext("2d");
        const shards = buildVoronoiLikeShards(7, 5, w, h);
        const isDarkOld = fromTheme !== "light";
        const baseColor = isDarkOld ? "#0b0e14" : "#eef2f6";
        const edgeStroke = isDarkOld ? "rgba(226, 232, 240, 0.72)" : "rgba(15, 23, 42, 0.65)";
        const glowColor = isDarkOld ? "rgba(59, 130, 246, 0.55)" : "rgba(29, 78, 216, 0.45)";

        const start = performance.now();
        const duration = 920;

        function step(now) {
            const elapsed = now - start;
            const t = Math.min(1, elapsed / duration);
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            ctx.clearRect(0, 0, w, h);

            // Brief impact glow + RGB color split pulse at start of shatter
            if (t < 0.45) {
                const pulse = 1 - t / 0.45;
                ctx.save();
                ctx.globalAlpha = pulse * 0.45;
                ctx.fillStyle = glowColor;
                ctx.fillRect(0, 0, w, h);
                ctx.restore();
            }

            const rgbOffset = t < 0.5 ? Math.sin((t / 0.5) * Math.PI) * 7 : 0;

            for (const s of shards) {
                const localT = Math.max(0, (elapsed - s.delay * 1000) / (duration - s.delay * 1000));
                if (localT >= 1) continue;
                const ease = localT * localT;
                const alpha = Math.max(0, 1 - Math.pow(localT, 1.4));
                const scale = Math.max(0.25, 1 + (s.vz / 900) * ease);
                const ox = s.mx + s.vx * ease;
                const oy = s.my + s.vy * ease + 0.5 * 680 * ease * ease * 0.35;
                const rot = s.rz * ease;

                ctx.save();
                ctx.globalAlpha = alpha;
                ctx.translate(ox, oy);
                ctx.rotate(rot);
                ctx.scale(scale, scale);

                // Extruded 3D glass edge depth
                ctx.beginPath();
                s.poly.forEach((pt, idx) => {
                    const px = (pt.x - s.mx) + s.rx * 8 * ease;
                    const py = (pt.y - s.my) + s.ry * 8 * ease + s.thickness * ease;
                    if (idx === 0) ctx.moveTo(px, py);
                    else ctx.lineTo(px, py);
                });
                ctx.closePath();
                ctx.fillStyle = isDarkOld ? "#1e293b" : "#94a3b8";
                ctx.fill();

                // Main shard face
                ctx.beginPath();
                s.poly.forEach((pt, idx) => {
                    const px = pt.x - s.mx;
                    const py = pt.y - s.my;
                    if (idx === 0) ctx.moveTo(px, py);
                    else ctx.lineTo(px, py);
                });
                ctx.closePath();
                ctx.fillStyle = baseColor;
                ctx.fill();

                // Subtle RGB split rim highlights
                if (rgbOffset > 0.2) {
                    ctx.strokeStyle = `rgba(239, 68, 68, ${0.55 * (rgbOffset / 7)})`;
                    ctx.lineWidth = 1.4;
                    ctx.stroke();
                    ctx.save();
                    ctx.translate(rgbOffset * 0.5, 0);
                    ctx.strokeStyle = `rgba(59, 130, 246, ${0.65 * (rgbOffset / 7)})`;
                    ctx.stroke();
                    ctx.restore();
                }

                ctx.strokeStyle = edgeStroke;
                ctx.lineWidth = 1.1;
                ctx.stroke();
                ctx.restore();
            }

            if (t < 1) {
                requestAnimationFrame(step);
            } else {
                overlay.remove();
                animating = false;
            }
        }

        requestAnimationFrame(step);
    }

    function syncButton(btn, theme) {
        if (!btn) return;
        const label = btn.querySelector(".theme-label");
        if (label) label.textContent = theme === "light" ? "Dark Mode" : "Light Mode";
        btn.setAttribute("aria-pressed", theme === "light" ? "true" : "false");
    }

    document.addEventListener("DOMContentLoaded", () => {
        const toggle = document.getElementById("themeToggle");
        const current = document.documentElement.getAttribute("data-theme") || "dark";
        syncButton(toggle, current);
        if (!toggle) return;

        toggle.addEventListener("click", () => {
            const prev = document.documentElement.getAttribute("data-theme") || "dark";
            const next = prev === "light" ? "dark" : "light";
            syncButton(toggle, next);
            runGlassCrackTransition(prev, next);
        });
    });
})();