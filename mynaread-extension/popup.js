const DEFAULT_PORT = 8765;

const serverDot = document.getElementById('serverDot');
const serverTxt = document.getElementById('serverTxt');
const captureBtn = document.getElementById('captureBtn');
const openWinBtn = document.getElementById('openWinBtn');
const stopServerBtn = document.getElementById('stopServerBtn');
const portInput = document.getElementById('portInput');
const savePortBtn = document.getElementById('savePortBtn');
const resetPortBtn = document.getElementById('resetPortBtn');
const msgTxt = document.getElementById('msgTxt');

let activeTabId = null;
let capturedTabId = null;

function render() {
    const isCapturingThisTab = activeTabId !== null && capturedTabId === activeTabId;
    if (isCapturingThisTab) {
        captureBtn.textContent = 'Stop Capturing Tab';
        captureBtn.classList.add('active');
    } else if (capturedTabId !== null) {
        captureBtn.textContent = 'Switch Capture to This Tab';
        captureBtn.classList.remove('active');
    } else {
        captureBtn.textContent = 'Capture This Tab';
        captureBtn.classList.remove('active');
    }
}

async function refresh() {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    activeTabId = tab?.id ?? null;

    const state = await chrome.runtime.sendMessage({ target: 'background', type: 'get_state' });
    capturedTabId = state?.capturedTabId ?? null;
    portInput.value = String(state?.port ?? 8765);

    const up = Boolean(state?.serverUp);
    serverDot.classList.toggle('ok', up);
    serverTxt.textContent = up ? 'Server Ready' : 'Server Offline';
    stopServerBtn.disabled = !up;
    render();
}

captureBtn.addEventListener('click', async () => {
    msgTxt.textContent = '';
    if (activeTabId === null) return;

    if (capturedTabId === activeTabId) {
        await chrome.runtime.sendMessage({ target: 'background', type: 'stop_capture' });
        capturedTabId = null;
        render();
        return;
    }

    try {
        const streamId = await new Promise((resolve, reject) => {
            chrome.tabCapture.getMediaStreamId({ targetTabId: activeTabId }, (id) => {
                if (chrome.runtime.lastError || !id) {
                    reject(new Error(chrome.runtime.lastError?.message || 'Could not capture tab'));
                } else {
                    resolve(id);
                }
            });
        });

        const res = await chrome.runtime.sendMessage({
            target: 'background',
            type: 'start_capture',
            tabId: activeTabId,
            streamId,
        });
        if (!res?.ok) throw new Error(res?.error || 'Failed to start capture');
        capturedTabId = activeTabId;
        render();

        // Silently attempt 1-click start if the server isn't running yet
        const st = await chrome.runtime.sendMessage({ target: 'background', type: 'get_state' });
        if (!st?.serverUp) {
            await chrome.runtime.sendMessage({ target: 'background', type: 'start_server' });
        }

        // Automatically open/focus the MynaRead popup window
        await chrome.runtime.sendMessage({ target: 'background', type: 'open_window' });
    } catch (err) {
        msgTxt.textContent = err?.message || 'Capture failed';
    }
});

openWinBtn.addEventListener('click', async () => {
    await chrome.runtime.sendMessage({ target: 'background', type: 'open_window' });
    window.close();
});

stopServerBtn.addEventListener('click', async () => {
    msgTxt.textContent = '';
    stopServerBtn.disabled = true;
    stopServerBtn.textContent = 'Stopping...';
    try {
        const res = await chrome.runtime.sendMessage({
            target: 'background',
            type: 'stop_server',
        });
        if (!res?.ok) {
            msgTxt.textContent = res?.error || 'Could not stop server';
        }
        capturedTabId = null;
        render();
        setTimeout(refresh, 700);
    } catch (err) {
        msgTxt.textContent = err?.message || 'Failed to stop server';
    } finally {
        stopServerBtn.textContent = 'Stop Server';
    }
});

savePortBtn.addEventListener('click', async () => {
    msgTxt.textContent = '';
    const res = await chrome.runtime.sendMessage({
        target: 'background',
        type: 'set_port',
        port: Number(portInput.value),
    });
    if (!res?.ok) {
        msgTxt.textContent = res?.error || 'Invalid port';
        return;
    }
    await refresh();
});

resetPortBtn.addEventListener('click', async () => {
    msgTxt.textContent = '';
    portInput.value = String(DEFAULT_PORT);
    const res = await chrome.runtime.sendMessage({
        target: 'background',
        type: 'set_port',
        port: DEFAULT_PORT,
    });
    if (!res?.ok) {
        msgTxt.textContent = res?.error || 'Could not reset port';
        return;
    }
    await refresh();
});

refresh();