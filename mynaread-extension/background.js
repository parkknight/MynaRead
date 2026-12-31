const DEFAULT_PORT = 8765;
const OFFSCREEN_URL = 'offscreen.html';
const WAITING_URL = 'waiting.html';
const NATIVE_HOST_NAME = 'com.mynaread.launcher';

let capturedTabId = null;
let capturedFrameId = 0;
let lastPlayingByTab = new Map();
let popupWindowId = null;
let serverStartPendingUntil = 0;

async function getCapturedTabId() {
    if (capturedTabId !== null) return capturedTabId;
    try {
        const data = await chrome.storage.session.get({ capturedTabId: null });
        capturedTabId = typeof data.capturedTabId === 'number' ? data.capturedTabId : null;
    } catch (_) { }
    return capturedTabId;
}

async function setCapturedTabId(tabId) {
    capturedTabId = tabId;
    try {
        await chrome.storage.session.set({ capturedTabId: tabId });
    } catch (_) { }
}

async function getPopupWindowId() {
    if (popupWindowId !== null) return popupWindowId;
    try {
        const data = await chrome.storage.session.get({ popupWindowId: null });
        popupWindowId = typeof data.popupWindowId === 'number' ? data.popupWindowId : null;
    } catch (_) { }
    return popupWindowId;
}

async function setPopupWindowId(windowId) {
    popupWindowId = windowId;
    try {
        await chrome.storage.session.set({ popupWindowId: windowId });
    } catch (_) { }
}

async function getPort() {
    const data = await chrome.storage.local.get({ port: DEFAULT_PORT });
    const p = Number(data.port);
    return Number.isInteger(p) && p >= 1024 && p <= 65535 ? p : DEFAULT_PORT;
}

async function getServerHealth(port) {
    try {
        const ctrl = new AbortController();
        const timer = setTimeout(() => ctrl.abort(), 1200);
        const resp = await fetch(`http://127.0.0.1:${port}/health`, {
            cache: 'no-store',
            signal: ctrl.signal,
        });
        clearTimeout(timer);
        if (!resp.ok) return null;
        return await resp.json();
    } catch (_) {
        return null;
    }
}

async function isServerUp(port) {
    return (await getServerHealth(port)) !== null;
}

function startServerViaNativeHost() {
    return new Promise((resolve) => {
        chrome.runtime.sendNativeMessage(NATIVE_HOST_NAME, { action: 'start' }, (resp) => {
            if (chrome.runtime.lastError) {
                const msg = chrome.runtime.lastError.message || 'Native host unavailable';
                resolve({ ok: false, notInstalled: /not found/i.test(msg), error: msg });
                return;
            }
            if (resp && resp.ok && resp.started) {
                serverStartPendingUntil = Date.now() + 8000;
            }
            resolve(resp || { ok: false, error: 'No response from launcher' });
        });
    });
}

async function ensureOffscreen() {
    if (chrome.runtime.getContexts) {
        const contexts = await chrome.runtime.getContexts({
            contextTypes: ['OFFSCREEN_DOCUMENT'],
            documentUrls: [chrome.runtime.getURL(OFFSCREEN_URL)],
        });
        if (contexts.length > 0) return;
    } else if (chrome.offscreen.hasDocument && (await chrome.offscreen.hasDocument())) {
        return;
    }

    await chrome.offscreen.createDocument({
        url: OFFSCREEN_URL,
        reasons: ['USER_MEDIA'],
        justification: 'Capture audio from the selected tab and stream it locally to MynaRead.',
    });
}

async function closeOffscreen() {
    try {
        if (chrome.offscreen.hasDocument && !(await chrome.offscreen.hasDocument())) return;
        await chrome.offscreen.closeDocument();
    } catch (_) { }
}

async function injectContentScript(tabId) {
    try {
        await chrome.scripting.executeScript({
            target: { tabId, allFrames: true },
            files: ['content.js'],
        });
    } catch (err) {
        // Fails on chrome:// pages or after cross-origin navigation without host permission
        console.warn('[MynaRead] Could not inject content.js:', err?.message || err);
    }
}

async function openOrFocusMynaReadWindow() {
    const port = await getPort();
    const appUrl = `http://127.0.0.1:${port}/?host=desktop`;
    const waitUrl = chrome.runtime.getURL(WAITING_URL);

    // Focus existing MynaRead or Waiting window if already open
    const tabs = await chrome.tabs.query({});
    const existing = tabs.find(
        (t) => t.url && (t.url.startsWith(`http://127.0.0.1:${port}/`) || t.url.startsWith(waitUrl))
    );
    if (existing) {
        try {
            const win = await chrome.windows.get(existing.windowId);
            if (win && win.type === 'popup') {
                await setPopupWindowId(existing.windowId);
            }
        } catch (_) { }
        await chrome.windows.update(existing.windowId, { focused: true });
        await chrome.tabs.update(existing.id, { active: true });
        return;
    }

    const up = await isServerUp(port);
    const created = await chrome.windows.create({
        url: up ? appUrl : waitUrl,
        type: 'popup',
        width: 460,
        height: 760,
    });
    if (created && typeof created.id === 'number') {
        await setPopupWindowId(created.id);
    }
}

async function startCapture(tabId, streamId) {
    const prevTabId = await getCapturedTabId();
    if (prevTabId !== null && prevTabId !== tabId) {
        await stopCapture();
    }
    const port = await getPort();
    await setCapturedTabId(tabId);
    capturedFrameId = 0;

    await injectContentScript(tabId);
    await ensureOffscreen();
    await chrome.runtime.sendMessage({
        target: 'offscreen',
        type: 'start_audio',
        streamId,
        port,
    });
}

async function stopCapture() {
    const tabId = await getCapturedTabId();
    await setCapturedTabId(null);
    capturedFrameId = 0;
    lastPlayingByTab.clear();

    if (tabId !== null) {
        chrome.tabs.sendMessage(tabId, { type: 'release' }).catch(() => { });
    }

    try {
        await chrome.runtime.sendMessage({ target: 'offscreen', type: 'stop_audio' });
    } catch (_) { }
    await closeOffscreen();
}

async function stopServer() {
    await stopCapture();
    const port = await getPort();
    try {
        const resp = await fetch(`http://127.0.0.1:${port}/api/shutdown`, {
            method: 'POST',
            cache: 'no-store',
        });
        if (!resp.ok) {
            return { ok: false, error: `Server returned ${resp.status}` };
        }
        return { ok: true };
    } catch (_) {
        return { ok: true, already_stopped: true };
    }
}

chrome.windows.onRemoved.addListener(async (windowId) => {
    const trackedId = await getPopupWindowId();
    if (trackedId === null || windowId !== trackedId) return;
    await setPopupWindowId(null);

    const port = await getPort();
    let health = await getServerHealth(port);
    if (!health && Date.now() < serverStartPendingUntil) {
        await new Promise((r) => setTimeout(r, 2000));
        if ((await getPopupWindowId()) !== null) return;
        health = await getServerHealth(port);
    }

    if (health && health.keep_server_running) {
        return;
    }

    await stopServer();
});

chrome.tabs.onRemoved.addListener(async (tabId) => {
    if (tabId === (await getCapturedTabId())) stopCapture();
});

// Re-inject content.js after same-origin full page reloads on the captured tab
chrome.tabs.onUpdated.addListener(async (tabId, changeInfo, tab) => {
    if (
        tabId === (await getCapturedTabId())
        && changeInfo.status === 'complete'
        && tab.url
        && /^https?:\/\//i.test(tab.url)
    ) {
        injectContentScript(tabId);
    }
});

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    if (!msg) return;

    // Telemetry coming from content.js
    if (msg.type === 'player_telemetry' && sender.tab) {
        getCapturedTabId().then((activeCap) => {
            if (sender.tab.id !== activeCap) return;
            const isPlaying = !msg.paused;
            lastPlayingByTab.set(sender.frameId || 0, isPlaying);
            if (isPlaying || capturedFrameId === 0) {
                capturedFrameId = sender.frameId || 0;
            }
            chrome.runtime.sendMessage({
                target: 'offscreen',
                type: 'player_telemetry',
                data: msg,
            }).catch(() => { });
        });
        return;
    }

    if (msg.target !== 'background') return;

    (async () => {
        if (msg.type === 'get_state') {
            const port = await getPort();
            const serverUp = await isServerUp(port);
            const activeCap = await getCapturedTabId();
            sendResponse({ capturedTabId: activeCap, port, serverUp });
        } else if (msg.type === 'start_capture') {
            await startCapture(msg.tabId, msg.streamId);
            sendResponse({ ok: true, capturedTabId });
        } else if (msg.type === 'stop_capture') {
            await stopCapture();
            sendResponse({ ok: true });
        } else if (msg.type === 'stop_server') {
            const res = await stopServer();
            sendResponse(res);
        } else if (msg.type === 'open_window') {
            await openOrFocusMynaReadWindow();
            sendResponse({ ok: true });
        } else if (msg.type === 'set_port') {
            const p = Number(msg.port);
            if (Number.isInteger(p) && p >= 1024 && p <= 65535) {
                await chrome.storage.local.set({ port: p });
                if (capturedTabId !== null) {
                    chrome.runtime.sendMessage({
                        target: 'offscreen',
                        type: 'update_port',
                        port: p,
                    }).catch(() => { });
                }
                sendResponse({ ok: true, port: p });
            } else {
                sendResponse({ ok: false, error: 'Port must be 1024–65535' });
            }
        } else if (msg.type === 'start_server') {
            const res = await startServerViaNativeHost();
            sendResponse(res);
        } else if (msg.type === 'media_cmd') {
            const activeCap = await getCapturedTabId();
            if (activeCap !== null) {
                try {
                    await chrome.tabs.sendMessage(
                        activeCap,
                        { type: 'media_cmd', cmd: msg.cmd },
                        { frameId: capturedFrameId }
                    );
                } catch (_) {
                    chrome.tabs.sendMessage(activeCap, { type: 'media_cmd', cmd: msg.cmd }).catch(() => { });
                }
            }
            sendResponse({ ok: true });
        }
    })().catch((err) => sendResponse({ ok: false, error: String(err?.message || err) }));

    return true; // keep sendResponse channel open for async work
});

function registerContextMenus() {
    chrome.contextMenus.removeAll(() => {
        chrome.contextMenus.create({
            id: 'mynaread-root',
            title: 'MynaRead',
            contexts: ['page', 'audio', 'video'],
        });
        chrome.contextMenus.create({
            id: 'mynaread-capture',
            parentId: 'mynaread-root',
            title: 'Capture This Tab',
            contexts: ['page', 'audio', 'video'],
        });
        chrome.contextMenus.create({
            id: 'mynaread-stop',
            parentId: 'mynaread-root',
            title: 'Stop Capturing',
            contexts: ['page', 'audio', 'video'],
        });
        chrome.contextMenus.create({
            id: 'mynaread-open',
            parentId: 'mynaread-root',
            title: 'Open MynaRead Window',
            contexts: ['page', 'audio', 'video'],
        });
    });
}

chrome.runtime.onInstalled.addListener(registerContextMenus);
chrome.runtime.onStartup.addListener(registerContextMenus);

chrome.contextMenus.onClicked.addListener((info, tab) => {
    if (info.menuItemId === 'mynaread-capture') {
        if (!tab || typeof tab.id !== 'number') return;
        const tabId = tab.id;
        // Call getMediaStreamId immediately inside onClicked to preserve the user gesture
        chrome.tabCapture.getMediaStreamId({ targetTabId: tabId }, async (streamId) => {
            if (chrome.runtime.lastError || !streamId) {
                console.warn('[MynaRead] Context capture failed:', chrome.runtime.lastError?.message);
                return;
            }
            await startCapture(tabId, streamId);
            const port = await getPort();
            if (!(await isServerUp(port))) {
                await startServerViaNativeHost();
            }
            await openOrFocusMynaReadWindow();
        });
    } else if (info.menuItemId === 'mynaread-stop') {
        stopCapture();
    } else if (info.menuItemId === 'mynaread-open') {
        openOrFocusMynaReadWindow();
    }
});