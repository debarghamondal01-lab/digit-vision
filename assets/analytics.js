(function initAnalytics() {
    const id = ((window.DIGIT_VISION_CONFIG || {}).gaMeasurementId || "").trim();
    window.dataLayer = window.dataLayer || [];
    window.gtag = function () { window.dataLayer.push(arguments); };
    window.trackEvent = function (name, params) {
        if (id && id.startsWith("G-")) window.gtag("event", name, params || {});
    };
    if (!id || !id.startsWith("G-")) return;
    const s = document.createElement("script");
    s.async = true;
    s.src = "https://www.googletagmanager.com/gtag/js?id=" + encodeURIComponent(id);
    document.head.appendChild(s);
    window.gtag("js", new Date());
    window.gtag("config", id, { anonymize_ip: true });
})();