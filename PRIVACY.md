# Privacy Policy — MynaRead / MynaRead Bridge

**Effective date:** December 30, 2026

This privacy policy describes how the **MynaRead Bridge** Chrome extension and its companion local desktop application (**MynaRead**) handle user data.

## Summary

- **100% local by default.** MynaRead Bridge does **not** collect, store on remote servers, sell, or transmit your personal data, browsing history, or audio to the developer or any third party.
- **User-initiated only.** The extension only accesses a browser tab when you explicitly click **Capture This Tab** (in the toolbar popup or right-click menu).
- **No analytics, ads, or tracking.** Neither the extension nor the desktop server includes advertising SDKs, analytics, or telemetry sent to external servers.

## What Data the Chrome Extension Processes (Locally Only)

When you explicitly capture a browser tab, **MynaRead Bridge** processes the following data solely to deliver synchronized captions and playback controls between that tab and your local MynaRead desktop server:

- **Tab audio stream (`tabCapture` / `offscreen`):** Converted to PCM audio in a temporary offscreen document (`offscreen.html`) and streamed exclusively over WebSocket to `ws://127.0.0.1:<port>/ws/tab_audio` on your own computer.
- **Media playback telemetry (`activeTab` / `scripting`):** While capture is active, `content.js` reads HTML5 `<audio>` / `<video>` state from the captured tab—playback position (`currentTime`), duration, playback rate, paused/ended state, media source URL (`currentSrc`/`src`), page URL (`origin + pathname + search`), and page title (`document.title`, truncated to 120 characters)—and sends it exclusively to `ws://127.0.0.1:<port>/ws/bridge` on your own computer for caption timestamping and chapter tracking.
- **Local extension storage (`storage`):**
  - `chrome.storage.local` stores only your configured local server port (default `8765`).
  - `chrome.storage.session` temporarily stores active runtime IDs (`capturedTabId` and `popupWindowId`) while the browser session is running.
- **Native Messaging (`nativeMessaging`):** Sends only local `start` and `status` messages to the user-installed `com.mynaread.launcher` host on your computer to start or check the local MynaRead Python server.

The Chrome extension itself only ever communicates with `127.0.0.1` (your own machine)—it never sends data to remote servers, the developer, or third parties. The data only leaves `127.0.0.1` if **you** explicitly enable **Phone Access** in the MynaRead desktop app, in which case the desktop server streams generated captions (and, if selected, delayed audio) directly to your own paired device over your local Wi-Fi or Tailscale network.

## Companion Desktop Application (Optional Network Features)

The **MynaRead** Python desktop server (`mynaread.py`) runs locally on your computer and binds strictly to `127.0.0.1` by default. It makes outbound network requests only when needed for these user-controlled features:

- **Model downloads:** Downloading speech recognition, voice activity detection (VAD), or optional vocal-separation models from Hugging Face or GitHub Releases.
- **Dictionary Hub (optional):** Browsing or downloading community dictionaries from GitHub (`mynaspace/mynaread-dict`) when you open the Dictionary Hub.
- **Phone / Companion Device Access (optional, off by default):** If you explicitly enable LAN or Tailscale access in Options (or via CLI flags), the server serves synced captions and optional delayed audio over your chosen private network, protected by a 6-digit PIN with rate limiting.

## Data Storage, Retention, and Deletion

- **In the browser:** Audio capture stops and the offscreen document closes as soon as you stop capturing, close the captured tab, or close the MynaRead popup window. Session IDs clear automatically when the browser closes. Uninstalling the extension removes its stored port preference.
- **On your computer:** Transcripts, custom dictionaries, downloaded models, logs, and settings (`settings.json`) are stored strictly on your local disk in your MynaRead folder. You can delete them at any time. Running `setup.bat --uninstall` (Windows) or `./setup.sh --uninstall` (macOS/Linux) removes the virtual environment and native messaging host registration.

## Data Sharing and Sale

MynaRead and MynaRead Bridge do not sell, rent, trade, or transfer user data to third parties, and do not use user data for advertising, profiling, creditworthiness, or lending purposes.

## Permissions Overview

All Chrome extension permissions (`tabCapture`, `offscreen`, `activeTab`, `scripting`, `storage`, `nativeMessaging`, `contextMenus`) and loopback host permissions (`http://127.0.0.1/*`, `ws://127.0.0.1/*`) are used solely for the local functionality described above. The extension does not request broad website host permissions (`<all_urls>`).

## Changes to This Policy

If this policy changes in a future release, the updated version and effective date will be posted in the project repository.

## Contact

For privacy questions or issues, please open an issue at: `https://github.com/parkknight/MynaRead/issues`.
