(function initContactForm() {
    const form = document.getElementById("contactForm");
    if (!form) return;
    const statusEl = document.getElementById("formStatus");
    const submitBtn = document.getElementById("contactSubmitBtn");
    const captchaPromptEl = document.getElementById("captchaPrompt");
    const captchaInputEl = document.getElementById("captchaAnswer");
    const loadedAt = Date.now();
    const numA = Math.floor(Math.random() * 7) + 2;
    const numB = Math.floor(Math.random() * 8) + 1;
    const expectedSum = numA + numB;
    captchaPromptEl.textContent = `Spam check: What is ${numA} + ${numB}?`;

    function showError(msg) {
        statusEl.hidden = false;
        statusEl.className = "form-alert error";
        statusEl.textContent = msg;
    }

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        statusEl.hidden = true;
        const honeypot = (document.getElementById("website").value || "").trim();
        const name = (document.getElementById("name").value || "").trim();
        const email = (document.getElementById("email").value || "").trim();
        const subject = (document.getElementById("subject").value || "").trim();
        const message = (document.getElementById("message").value || "").trim();
        const captchaVal = parseInt(captchaInputEl.value, 10);
        const elapsedMs = Date.now() - loadedAt;

        if (honeypot !== "") return showError("Spam check triggered.");
        if (elapsedMs < 2500) return showError("Submission was too fast. Wait a moment and retry.");
        if (captchaVal !== expectedSum) return showError("Incorrect arithmetic answer. Try again.");
        if (name.length < 2 || subject.length < 2 || message.length < 10) {
            return showError("Complete all required fields (message must be at least 10 characters).");
        }

        submitBtn.disabled = true;
        submitBtn.textContent = "Sending...";
        try {
            const res = await fetch("/api/contact", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ name, email, subject, message, website: honeypot, elapsed_ms: elapsedMs, captcha_answer: captchaVal, captcha_expected: expectedSum })
            });
            const body = await res.json().catch(() => ({}));
            if (!res.ok) throw new Error(body.detail || "Could not submit message.");
            if (typeof window.trackEvent === "function") window.trackEvent("contact_submitted");
            window.location.href = "/thank-you";
        } catch (err) {
            showError(err.message || "Submission failed.");
            submitBtn.disabled = false;
            submitBtn.textContent = "Send Message";
        }
    });
})();