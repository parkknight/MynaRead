const DEFAULT_PORT = 8765;

const statusEl = document.getElementById('statusHint');
const portInput = document.getElementById('portInput');
const savePortBtn = document.getElementById('savePortBtn');
const resetPortBtn = document.getElementById('resetPortBtn');
const portErr = document.getElementById('portErr');
const startServerBtn = document.getElementById('startServerBtn');

if (startServerBtn) {
    startServerBtn.addEventListener('click', async () => {
        if (portErr) portErr.textContent = '';
        if (statusEl) statusEl.textContent = 'Starting MynaRead server...';
        startServerBtn.disabled = true;

        try {
            const res = await chrome.runtime.sendMessage({
                target: 'background',
                type: 'start_server',
            });
            if (!res?.ok) {
                if (res?.notInstalled) {
                    if (portErr) {
                        const isWin = /Win/i.test(navigator.platform || navigator.userAgent || '');
                        portErr.textContent = isWin
                            ? 'Run setup.bat once to install MynaRead and enable 1-click launch.'
                            : 'Run ./setup.sh once to install MynaRead and enable 1-click launch.';
                    }
                } else if (portErr) {
                    portErr.textContent = res?.error || 'Could not start server.';
                }
                if (statusEl) statusEl.textContent = `Waiting for MynaRead server on port ${activePort}...`;
                return;
            }
            if (statusEl) statusEl.textContent = 'Launching server — connecting shortly...';
            checkAndRedirect();
        } catch (_) {
            if (portErr) portErr.textContent = 'Reload this window from the extension icon.';
        } finally {
            startServerBtn.disabled = false;
        }
    });
}

let activePort = DEFAULT_PORT;

function isValidPort(val) {
    return Number.isInteger(val) && val >= 1024 && val <= 65535;
}

async function loadSavedPort() {
    try {
        const data = await chrome.storage.local.get({ port: DEFAULT_PORT });
        const p = Number(data.port);
        if (isValidPort(p)) activePort = p;
    } catch (_) { }
    if (portInput && document.activeElement !== portInput) {
        portInput.value = String(activePort);
    }
}

async function applyPort(rawPort) {
    const p = Number(rawPort);
    if (!isValidPort(p)) {
        if (portErr) portErr.textContent = 'Port must be a whole number (1024–65535).';
        return;
    }
    if (portErr) portErr.textContent = '';

    activePort = p;
    if (portInput) portInput.value = String(p);

    if (typeof chrome !== 'undefined' && chrome.storage && chrome.storage.local) {
        try {
            await chrome.storage.local.set({ port: p });
        } catch (_) {
            if (portErr) portErr.textContent = 'Reload this window from the extension icon.';
        }
    }

    if (typeof chrome !== 'undefined' && chrome.runtime && chrome.runtime.sendMessage) {
        chrome.runtime.sendMessage({
            target: 'background',
            type: 'set_port',
            port: p,
        }).catch(() => { });
    }

    checkAndRedirect();
}

async function checkAndRedirect() {
    const port = activePort;
    try {
        const resp = await fetch(`http://127.0.0.1:${port}/health`, { cache: 'no-store' });
        if (resp.ok) {
            location.replace(`http://127.0.0.1:${port}/?host=desktop`);
            return;
        }
    } catch (_) { }

    if (statusEl) {
        statusEl.textContent = `Waiting for MynaRead server on port ${port}...`;
    }
}

if (savePortBtn) {
    savePortBtn.addEventListener('click', () => applyPort(portInput.value));
}
if (resetPortBtn) {
    resetPortBtn.addEventListener('click', () => applyPort(DEFAULT_PORT));
}
if (portInput) {
    portInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') applyPort(portInput.value);
    });
}

// Keep in sync if port is changed from popup.html while this page is open
chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== 'local' || !changes.port) return;
    const next = Number(changes.port.newValue);
    if (isValidPort(next)) {
        activePort = next;
        if (portInput && document.activeElement !== portInput) {
            portInput.value = String(next);
        }
        checkAndRedirect();
    }
});

(async () => {
    await loadSavedPort();
    checkAndRedirect();
    setInterval(checkAndRedirect, 1500);
})();

