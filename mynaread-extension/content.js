(() => {
    if (window.__mynareadContentLoaded) return;
    window.__mynareadContentLoaded = true;

    let activeMedia = null;
    let lastSig = '';
    let lastHeartbeatAt = 0;
    const abortCtrl = new AbortController();
    let tickTimer = null;

    function findMedia() {
        const els = Array.from(document.querySelectorAll('audio, video'));
        if (!els.length) return null;
        const playing = els.find((el) => !el.paused && !el.ended && (el.readyState > 0 || el.currentTime > 0));
        if (playing) return playing;
        if (activeMedia && els.includes(activeMedia)) return activeMedia;
        return els.find((el) => el.currentSrc || el.src || el.duration > 0 || el.readyState > 0) || els[0];
    }

    function getPageKey() {
        try {
            return `${location.origin}${location.pathname}${location.search}`;
        } catch (_) {
            return location.href || '';
        }
    }

    function sendTelemetry(eventName = 'tick', el = null) {
        const media = el || findMedia();
        if (!media) return;
        activeMedia = media;

        const now = Date.now();
        const time = Number(media.currentTime) || 0;
        const duration = Number.isFinite(media.duration) ? Number(media.duration) : 0;
        const rate = Number(media.playbackRate) || 1.0;
        const paused = Boolean(media.paused || media.ended);
        const src = String(media.currentSrc || media.src || '');
        const page = getPageKey();
        const title = String(document.title || '').slice(0, 120);

        if (eventName === 'tick') {
            const sig = `${paused}|${Math.round(time * 2)}|${Math.round(duration)}|${rate}|${src}|${page}`;
            if (sig === lastSig && now - lastHeartbeatAt < 2000) return;
            lastSig = sig;
        }
        lastHeartbeatAt = now;

        try {
            chrome.runtime.sendMessage({
                type: 'player_telemetry',
                event: eventName,
                time,
                duration,
                rate,
                paused,
                src,
                page,
                title,
            }).catch(() => { });
        } catch (_) {
            // Extension reloaded/unloaded
        }
    }

    function handleMediaCmd(cmd) {
        const media = findMedia();
        if (!media) return false;
        activeMedia = media;

        if (cmd.type === 'toggle') {
            if (media.paused) media.play().catch(() => { });
            else media.pause();
            return true;
        }
        if (cmd.type === 'seek') {
            const delta = Number(cmd.delta) || 0;
            const target = Math.max(0, (media.currentTime || 0) + delta);
            media.currentTime = Number.isFinite(media.duration) ? Math.min(media.duration, target) : target;
            return true;
        }
        if (cmd.type === 'seek_to') {
            const raw = Math.max(0, Number(cmd.time) || 0);
            media.currentTime = Number.isFinite(media.duration) ? Math.min(media.duration, raw) : raw;
            return true;
        }
        if (cmd.type === 'set_rate') {
            const rate = Math.max(0.5, Math.min(3.0, Number(cmd.rate) || 1.0));
            media.playbackRate = rate;
            return true;
        }
        return false;
    }

    chrome.runtime.onMessage.addListener((msg) => {
        if (!msg) return;
        if (msg.type === 'media_cmd' && msg.cmd) {
            handleMediaCmd(msg.cmd);
        } else if (msg.type === 'release') {
            if (tickTimer !== null) {
                clearInterval(tickTimer);
                tickTimer = null;
            }
            abortCtrl.abort();
            activeMedia = null;
            window.__mynareadContentLoaded = false;
        }
    });

    for (const ev of ['play', 'pause', 'seeked', 'ratechange', 'loadedmetadata', 'ended']) {
        document.addEventListener(
            ev,
            (e) => {
                const t = e.target;
                if (t && (t.tagName === 'AUDIO' || t.tagName === 'VIDEO')) {
                    sendTelemetry(ev, t);
                }
            },
            { capture: true, signal: abortCtrl.signal }
        );
    }

    tickTimer = setInterval(() => sendTelemetry('tick'), 500);
})();