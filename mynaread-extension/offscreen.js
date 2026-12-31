let mediaStream = null;
let audioCtx = null;
let workletNode = null;
let sourceNode = null;

let serverPort = 8765;
let isCapturing = false;

let audioWs = null;
let controlWs = null;
let audioReconnectTimer = null;
let controlReconnectTimer = null;

function clearTimers() {
    if (audioReconnectTimer) { clearTimeout(audioReconnectTimer); audioReconnectTimer = null; }
    if (controlReconnectTimer) { clearTimeout(controlReconnectTimer); controlReconnectTimer = null; }
}

function connectAudioWs() {
    if (!isCapturing) return;
    if (audioWs && (audioWs.readyState === WebSocket.OPEN || audioWs.readyState === WebSocket.CONNECTING)) return;

    const ws = new WebSocket(`ws://127.0.0.1:${serverPort}/ws/tab_audio`);
    ws.binaryType = 'arraybuffer';
    audioWs = ws;

    ws.onopen = () => {
        ws.send(JSON.stringify({
            type: 'config',
            sample_rate: audioCtx ? audioCtx.sampleRate : 48000,
            channels: 2,
        }));
    };
    ws.onclose = () => {
        if (audioWs === ws) audioWs = null;
        if (isCapturing) audioReconnectTimer = setTimeout(connectAudioWs, 1500);
    };
    ws.onerror = () => { /* reconnect handled by onclose */ };
}

function connectControlWs() {
    if (!isCapturing) return;
    if (controlWs && (controlWs.readyState === WebSocket.OPEN || controlWs.readyState === WebSocket.CONNECTING)) return;

    const ws = new WebSocket(`ws://127.0.0.1:${serverPort}/ws/bridge`);
    controlWs = ws;

    ws.onmessage = (ev) => {
        try {
            const cmd = JSON.parse(String(ev.data || ''));
            if (cmd && ['seek', 'seek_to', 'toggle', 'set_rate'].includes(cmd.type)) {
                chrome.runtime.sendMessage({
                    target: 'background',
                    type: 'media_cmd',
                    cmd,
                }).catch(() => { });
            }
        } catch (_) { }
    };
    ws.onclose = () => {
        if (controlWs === ws) controlWs = null;
        if (isCapturing) controlReconnectTimer = setTimeout(connectControlWs, 1500);
    };
    ws.onerror = () => { /* reconnect handled by onclose */ };
}

async function stopAudio() {
    isCapturing = false;
    clearTimers();

    if (audioWs) { try { audioWs.close(); } catch (_) { } audioWs = null; }
    if (controlWs) { try { controlWs.close(); } catch (_) { } controlWs = null; }
    if (workletNode) { try { workletNode.disconnect(); } catch (_) { } workletNode = null; }
    if (sourceNode) { try { sourceNode.disconnect(); } catch (_) { } sourceNode = null; }
    if (audioCtx) { try { await audioCtx.close(); } catch (_) { } audioCtx = null; }
    if (mediaStream) {
        for (const track of mediaStream.getTracks()) track.stop();
        mediaStream = null;
    }
}

async function startAudio(streamId, port) {
    await stopAudio();
    serverPort = Number(port) || 8765;
    isCapturing = true;

    mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
            mandatory: {
                chromeMediaSource: 'tab',
                chromeMediaSourceId: streamId,
            },
        },
        video: false,
    });

    // Do NOT connect to audioCtx.destination; tabCapture auto-mutes the tab
    // and MynaRead's Python server plays delayed audio on PC speakers/phone.
    audioCtx = new AudioContext({ sampleRate: 48000 });
    await audioCtx.audioWorklet.addModule('pcm-worklet.js');

    sourceNode = audioCtx.createMediaStreamSource(mediaStream);
    workletNode = new AudioWorkletNode(audioCtx, 'pcm-worklet', {
        numberOfInputs: 1,
        numberOfOutputs: 0,
        channelCount: 2,
    });

    workletNode.port.onmessage = (ev) => {
        if (audioWs && audioWs.readyState === WebSocket.OPEN) {
            audioWs.send(ev.data);
        }
    };

    sourceNode.connect(workletNode);
    connectAudioWs();
    connectControlWs();
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || msg.target !== 'offscreen') return;

    if (msg.type === 'start_audio') {
        startAudio(msg.streamId, msg.port)
            .then(() => sendResponse({ ok: true }))
            .catch((err) => {
                console.error('[MynaRead Offscreen] Failed to start capture:', err);
                sendResponse({ ok: false, error: String(err?.message || err) });
            });
        return true;
    } else if (msg.type === 'stop_audio') {
        stopAudio()
            .then(() => sendResponse({ ok: true }))
            .catch(() => sendResponse({ ok: false }));
        return true;
    } else if (msg.type === 'update_port') {
        serverPort = Number(msg.port) || 8765;
        clearTimers();
        if (audioWs) { try { audioWs.close(); } catch (_) { } audioWs = null; }
        if (controlWs) { try { controlWs.close(); } catch (_) { } controlWs = null; }
        if (isCapturing) {
            connectAudioWs();
            connectControlWs();
        }
    } else if (msg.type === 'player_telemetry') {
        if (controlWs && controlWs.readyState === WebSocket.OPEN) {
            controlWs.send(JSON.stringify({
                type: 'player_telemetry',
                ...msg.data,
            }));
        }
    }
});