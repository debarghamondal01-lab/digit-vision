(function initFullPage3D() {
    let canvas = document.getElementById("bg3dCanvas");
    if (!canvas) {
        canvas = document.createElement("canvas");
        canvas.id = "bg3dCanvas";
        canvas.setAttribute("aria-hidden", "true");
        document.body.prepend(canvas);
    }
    const ctx = canvas.getContext("2d");
    let dpr = Math.min(window.devicePixelRatio || 1, 2);
    let rotY = 0.25;

    const nodes = Array.from({ length: 42 }, () => ({
        x: (Math.random() - 0.5) * 16,
        y: (Math.random() - 0.5) * 8,
        z: (Math.random() - 0.5) * 10,
        vx: (Math.random() - 0.5) * 0.008,
        vy: (Math.random() - 0.5) * 0.006,
        vz: (Math.random() - 0.5) * 0.008
    }));

    function resize() {
        dpr = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = Math.floor(window.innerWidth * dpr);
        canvas.height = Math.floor(window.innerHeight * dpr);
    }
    resize();
    window.addEventListener("resize", resize);

    function proj(x, y, z, w, h) {
        const cy = Math.cos(rotY), sy = Math.sin(rotY);
        const cx = Math.cos(0.28), sx = Math.sin(0.28);
        const x1 = x * cy - z * sy;
        const z1 = x * sy + z * cy;
        const y2 = y * cx - z1 * sx;
        const z2 = y * sx + z1 * cx;
        const scale = (Math.min(w, h) * 0.95) / (12 + z2);
        return { x: w * 0.5 + x1 * scale, y: h * 0.52 + y2 * scale, z: z2 };
    }

    function frame() {
        const w = canvas.width, h = canvas.height;
        const light = document.documentElement.getAttribute("data-theme") === "light";
        ctx.clearRect(0, 0, w, h);
        rotY += 0.0012;

        // 3D Perspective Floor Grid
        ctx.strokeStyle = light ? "rgba(29, 78, 216, 0.12)" : "rgba(59, 130, 246, 0.14)";
        ctx.lineWidth = 1 * dpr;
        for (let i = -8; i <= 8; i += 2) {
            const a = proj(i, 3.6, -8, w, h), b = proj(i, 3.6, 8, w, h);
            ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
            const c = proj(-8, 3.6, i, w, h), d = proj(8, 3.6, i, w, h);
            ctx.beginPath(); ctx.moveTo(c.x, c.y); ctx.lineTo(d.x, d.y); ctx.stroke();
        }

        // Drifting 3D Neural Network Graph
        const projected = nodes.map((n) => {
            n.x += n.vx; n.y += n.vy; n.z += n.vz;
            if (Math.abs(n.x) > 8) n.vx *= -1;
            if (Math.abs(n.y) > 4) n.vy *= -1;
            if (Math.abs(n.z) > 5) n.vz *= -1;
            return proj(n.x, n.y, n.z, w, h);
        });

        ctx.strokeStyle = light ? "rgba(100, 116, 139, 0.2)" : "rgba(148, 163, 184, 0.18)";
        for (let i = 0; i < projected.length; i++) {
            for (let j = i + 1; j < projected.length; j++) {
                const dx = nodes[i].x - nodes[j].x;
                const dy = nodes[i].y - nodes[j].y;
                const dz = nodes[i].z - nodes[j].z;
                if (dx * dx + dy * dy + dz * dz < 14) {
                    ctx.beginPath();
                    ctx.moveTo(projected[i].x, projected[i].y);
                    ctx.lineTo(projected[j].x, projected[j].y);
                    ctx.stroke();
                }
            }
        }

        ctx.fillStyle = light ? "rgba(29, 78, 216, 0.55)" : "rgba(59, 130, 246, 0.65)";
        for (const p of projected) {
            ctx.beginPath();
            ctx.arc(p.x, p.y, 2.4 * dpr, 0, Math.PI * 2);
            ctx.fill();
        }

        requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);

    // Interactive 3D tilt on metric boxes & panels (non-canvas panels)
    document.querySelectorAll(".metric-box").forEach((card) => {
        card.addEventListener("mousemove", (e) => {
            const r = card.getBoundingClientRect();
            const nx = (e.clientX - r.left) / r.width - 0.5;
            const ny = (e.clientY - r.top) / r.height - 0.5;
            card.style.transform = `perspective(700px) rotateX(${(-ny * 10).toFixed(2)}deg) rotateY(${(nx * 12).toFixed(2)}deg) translateY(-2px)`;
        });
        card.addEventListener("mouseleave", () => {
            card.style.transform = "";
        });
    });
})();