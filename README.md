# MynaRead

<p align="center">
  <img src="images/Screenshot_1.png" alt="Image 1" width="500" />
</p>

## TL;DR
Traditional live captioning always lags behind audio, so MynaRead delays the audio stream itself to sync with the caption.<bR>
- Great for audio-only content like **audiobooks, podcasts, and lectures** (zero-lag caption!) <br>
- So-so for music (word error rate for lyrics is somewhat high). <br>
- Not so good for audio-visual content like Youtube (the video will not sync with the audio). <br>
  <br>
  
MynaRead captures audio from any Chrome browser tab or local audio file, transcribes it on your computer, and streams the captions in sync with delayed audio to your desktop or phone.<br>
<br>
(Note: This program runs locally, so even if you want only want to read the caption on your phone, you need to keep the program running on your computer.)<bR>
<br>
This program requires installing the `MynaRead Bridge` companion app. Either download from the [Chrome Web Store](https://chromewebstore.google.com/detail/mynaread-bridge/bpokcgkfgidpcabgifnlhkcjimeimloj) (recommended) or install manually from `chrome://extensions/`.<bR>

  
---

<p align="center">
  <img src="mynaread-extension/iconfull.png" alt="App Logo">
</p>

## Table of Contents
  
- [What MynaRead Does](#what-mynaread-does)
- [How It Works](#how-it-works)
- [Installation](#installation) <br>
  - [1. Install the Chrome Extension](#1-install-the-chrome-extension) <br>
  - [2. Download MynaRead](#2-download-mynaread) <br>
  - [3. Run the One-Time Setup Script](#3-run-the-one-time-setup-script) <br>
  - [OS-Specific Dependencies](#os-specific-dependencies) <br>
  - [Setup Script Options](#setup-script-options)
- [Quick Start](#quick-start) <br>
  - [Phone / Companion Device Access](#phone--companion-device-access) <br>
  - [Manual CLI Launch](#manual-cli-launch) <br>
- [Chrome Extension Permissions Explained](#chrome-extension-permissions-explained) <br>
  - [API Permissions](#api-permissions) <br>
  - [Host Permissions](#host-permissions) <br>
  - [Security Summary](#privacy--security-summary)
- [Uninstalling](#uninstalling)
- [Troubleshooting](#troubleshooting)
  
---
  
## What MynaRead Does

<p align="center">
  <img src="images/Screenshot_2.png" alt="Image 2" width="250" />
  <img src="images/Screenshot_3.png" alt="Image 3" width="250" />
  <img src="images/Screenshot_4.png" alt="Image 4" width="250" />
</p>
  
- **Zero-Lag Synchronized Captions:** Instead of captions appearing seconds *after* someone speaks, MynaRead transcribes audio immediately while delaying audio playback by a small configurable buffer (default **2.5 s**, adjustable **0.5–12.0 s**). When you hear a sentence, its caption is already on screen.
- **One-Click Browser Tab Capture:** Capture audio from any Chrome/Chromium tab via the **MynaRead Bridge** extension (toolbar popup or right-click menu) without configuring virtual audio cables.
- **Bidirectional Media Control:** Pause/play, skip, adjust playback speed, or click any line in the caption history to seek the captured browser tab (or local audio file) straight to that moment.
- **100% Local Speech Recognition:**<br>
  - **Default (CPU — Windows, macOS, Linux):** `Nemotron Speech EN 0.6B Streaming (int4)`<br>
  - **Other Supported Models:** `Nemotron 3.5 0.6B Streaming (fp16)`, `Whisper Large v3 Turbo (fp16)`, and more.<br>
- **Music / Lyrics Mode (Vocal Separation):** Optional `UVR-MDX-NET-Voc_FT` vocal extraction strips background music before transcription. Automatically uses an NVIDIA CUDA GPU when available and falls back to CPU otherwise.
- **Local Audio File Player:** Open `.wav`, `.mp3`, `.flac`, or `.ogg` files directly from the UI or CLI with scrubbing, vocal lookahead, and re-transcription.
- **Phone / Tablet Streaming:** Stream synced captions (and optionally delayed audio) to your phone over local Wi-Fi or Tailscale, protected by a 6-digit PIN and QR code—with per-device Caption Sync calibration for Bluetooth headphones/speakers.
- **Custom Dictionaries and Dictionary Hub:** Add custom hotwords and regex replacement rules for proper nouns, fantasy names, or domain jargon, or download community dictionaries from the built-in GitHub Dictionary Hub.
- **Transcript Save, Load, and Autosave:** Save, reload, and automatically back up timestamped transcripts locally in `transcripts/`.
  
---
  
## How It Works
  
MynaRead consists of two local components that work together over loopback (`127.0.0.1`):
  
1. **MynaRead Bridge (Chrome Extension):** Captures the selected tab's audio stream, reads/controls its HTML5 `<audio>`/`<video>` playback state, and can launch the local server on demand via Chrome Native Messaging.
2. **MynaRead Server (`mynaread.py`):** A local Python `aiohttp` server that splits incoming audio into two synchronized paths:
  
```text
  Browser Tab Audio (or Local Audio File)
       │
       │  (Chrome tabCapture -> Offscreen AudioWorklet -> ws://127.0.0.1:8765/ws/tab_audio)
       ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │                    MynaRead Local Server (mynaread.py)              │
  │                                                                     │
  │  ┌─ Immediate ASR Path ──────────────────────────────────────────┐  │
  │  │  48 kHz Stereo -> 16 kHz Mono                                 │  │
  │  │    -> [Optional: UVR-MDX-NET Vocal Separation (Music Mode)]   │  │
  │  │    -> Silero VAD / Chunk Gate                                 │  │
  │  │    -> Local ASR                                               │  │
  │  │    -> Custom Dictionary Hotwords and Replacements             │  │
  │  │    -> Live Partials + Timestamped Captions (WebSocket)        │  │
  │  └───────────────────────────────────────────────────────────────┘  │
  │                                                                     │
  │  ┌─ Delayed Playback Path ───────────────────────────────────────┐  │
  │  │  Configurable Delay Buffer (default 2.5 s)                    │  │
  │  │    -> PC Default Speakers (sounddevice)                       │  │
  │  │    -> Optional Phone Audio Stream (/audio.wav)                │  │
  │  └───────────────────────────────────────────────────────────────┘  │
  └─────────────────────────────────────────────────────────────────────┘
       │                                           ▲
       ▼                                           │ (play/pause/seek/rate)
  MynaRead Web UI (Desktop Popup / Phone) ─────────┴──► /ws/bridge -> Tab Player
```
  
- **Why the tab goes silent when captured:** Chrome's `tabCapture` automatically mutes the original tab's direct output. MynaRead intentionally does *not* route the un-delayed stream back to your speakers in the browser; instead, the local Python server plays the *delayed* audio to your default output device so audio and captions line up seamlessly.
- **Playback synchronization:** A lightweight script (`content.js`) is injected into the captured tab only when you start capturing. It sends playback telemetry (`currentTime`, `duration`, `playbackRate`, `paused`) over `/ws/bridge` so captions carry accurate timestamps, and executes seek/play/pause/speed commands when you click a caption or use MynaRead's playback controls.
- **Automatic startup and shutdown:** Clicking **Capture This Tab** checks `http://127.0.0.1:8765/health`. If the server is offline, the extension invokes the registered Native Messaging host (`com.mynaread.launcher`) to start `mynaread.py` in the background. When you close the MynaRead popup window, the server shuts down automatically unless **Keep server running** is enabled in the Advanced menu.
  
---
  
## Installation
  
MynaRead supports **Windows**, **macOS**, and **Linux** (64-bit).

> **Platform testing status:** MynaRead has been tested on **Windows**. **macOS** and **Linux** support is implemented but has not yet been tested on real hardware. If you run into any issues on macOS or Linux, please [open an issue on GitHub](https://github.com/parkknight/MynaRead/issues) with your OS version and error output (or latest log from `logs/`).
  
### 1. Install the Chrome Extension
  
Install **MynaRead Bridge** from the [Chrome Web Store](https://chromewebstore.google.com/detail/mynaread-bridge/bpokcgkfgidpcabgifnlhkcjimeimloj). 
  
> **Developers / unpacked installs:** If you are testing from source rather than the Chrome Web Store, open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, select the `mynaread-extension/` subfolder, copy its 32-letter Extension ID, and pass `--ext-id <your-id>` to the setup script below.
  
### 2. Download MynaRead
  
Clone this repository (or download and extract the ZIP file) to a permanent folder on your computer (for example `C:\MynaRead` or `~/MynaRead`):
  
```bash
git clone https://github.com/parkknight/MynaRead.git
cd MynaRead
```
  
> **Note:** Keep the folder in a permanent location—Chrome's Native Messaging registration points to the scripts inside this folder. If you move the folder later, re-run `native_host/install_native_host.bat` (Windows) or `native_host/install_native_host.sh` (macOS/Linux) to update the registered paths.
  
### 3. Run the One-Time Setup Script
  
- **Windows:** Double-click `setup.bat` (or run `setup.bat` in Command Prompt / PowerShell).
- **macOS / Linux:** Open a terminal in the repository folder and run:
  ```bash
  chmod +x setup.sh
  ./setup.sh
  ```
  
What the setup script does automatically:
1. Installs [`uv`](https://docs.astral.sh/uv/) (if not already installed) and creates an isolated **Python 3.11** virtual environment in `.venv/` (falls back to system Python 3 if needed—no Conda required).
2. Checks required and optional OS audio libraries.
3. Installs core cross-platform Python dependencies (`requirements.txt`).
4. **NVIDIA GPU detection (Windows and Linux):** If an NVIDIA GPU is detected, prompts whether to install the optional CUDA 12 / cuDNN 9 add-on (`requirements-cuda.txt` + CUDA `sherpa-onnx`, ~2.5 GB) for GPU-accelerated models or features. If you simply want to listen to English audio, the default model (Nemotron Speech EN 0.6B Int4) works well enough on CPU.
5. Pre-downloads starter models (**Silero VAD** + **Nemotron 3.5 int8**) into `models/`.
6. Registers the Chrome Native Messaging host (`com.mynaread.launcher`) for Chrome, Edge, Chromium, and Brave so the extension can start the server with one click.
  
> **About `native_host/install_native_host.bat` and `install_native_host.sh`:**
> These standalone helper scripts run only step 6 (`native_host/mynaread_launcher.py --install`)—they register Chrome's Native Messaging manifest (`com.mynaread.launcher.json`) and point it to `mynaread_launcher.bat` / `mynaread_launcher.sh` (which Chrome invokes automatically in the background; you never need to run the launcher scripts yourself).
> - **Standard setup:** You do **not** need to run `install_native_host.bat` / `.sh` separately—`setup.bat` and `./setup.sh` already run this step for you.
> - **When to use them:** Run `native_host/install_native_host.bat` (Windows) or `native_host/install_native_host.sh` (macOS/Linux) if you installed dependencies manually into your own Python/Conda environment (skipping `setup.bat`/`setup.sh`), moved the MynaRead folder to a new location, or need to re-register a different unpacked extension ID without re-running the full setup.
  
### OS-Specific Dependencies
  
| Platform | Required OS Packages | Optional (for Music Mode on local files / file picker) |
| :--- | :--- | :--- |
| **Windows** | None (handled by `setup.bat`) | `winget install Gyan.FFmpeg` (optional `ffmpeg`) |
| **macOS** | None (handled by `./setup.sh`) | `brew install ffmpeg` (optional `ffmpeg`) |
| **Linux (Debian/Ubuntu)** | `sudo apt install libportaudio2 libsndfile1` | `sudo apt install ffmpeg zenity` |
| **Linux (Fedora)** | `sudo dnf install portaudio libsndfile` | `sudo dnf install ffmpeg zenity` |
| **Linux (Arch)** | `sudo pacman -S portaudio libsndfile` | `sudo pacman -S ffmpeg zenity` |
| **Linux (openSUSE)** | `sudo zypper install libportaudio2 libsndfile1` | `sudo zypper install ffmpeg zenity` |
  
> **Note on `ffmpeg`:** Browser tab capture and standard local `.wav`/`.flac`/`.ogg` playback work without `ffmpeg`. `ffmpeg` is only needed if you use **Music Mode** with compressed local audio files.
  
### Setup Script Options
  
You can pass flags to `setup.bat` (Windows), `./setup.sh` (macOS/Linux), or `python setup_mynaread.py`:
  
| Flag | Description |
| :--- | :--- |
| `--cuda` | Install optional NVIDIA CUDA 12 / cuDNN 9 add-on without prompting (Windows and Linux). |
| `--cpu` | CPU-only install (skip the NVIDIA GPU prompt). |
| `--skip-models` | Skip pre-downloading starter VAD/ASR models (they will download on first launch). |
| `--skip-native-host` | Skip Chrome Native Messaging registration. |
| `--ext-id <id>` | Register a specific 32-letter extension ID (useful for unpacked/dev builds). |
| `-y`, `--yes` | Non-interactive mode (accept defaults). |
| `--uninstall` | Unregister Native Messaging host and remove `.venv/`. |
  
---
  
## Quick Start
  
1. Open any browser tab playing audio (e.g., an audiobook player, YouTube video, podcast, or web lecture).
2. Click the **MynaRead Bridge** extension icon in the Chrome toolbar and click **Capture This Tab** — or right-click anywhere on the page and choose **MynaRead → Capture This Tab**.
3. MynaRead automatically starts the local server (if not already running) and opens the caption window.
4. Click **Options** to adjust audio delay, switch models/languages, enable **Music Mode**, manage dictionaries, or open the **Advanced** menu.
  
### Phone / Companion Device Access
  
By default, MynaRead binds strictly to `127.0.0.1` (your computer only). To view captions or listen to delayed audio on your phone:
  
1. Open **Options → Phone Access** in the MynaRead window (or start manually with `--lan` or `--tailscale`).
2. Choose **Local Wi-Fi (LAN)** or **Tailscale**.
3. Scan the displayed **QR code** with your phone and enter the auto-generated **6-digit PIN** (you can also set a custom PIN via the `MYNAREAD_PIN` environment variable).
4. If you use Bluetooth speakers/earbuds on your phone, enable **Per-Device Caption Sync** in the **Advanced** menu to tune caption timing independently for that device.
  
### Manual CLI Launch
  
You can also run the server directly from the terminal using the `.venv` Python environment:
  
```bash
# Windows
.venv\Scripts\python.exe mynaread.py
  
# macOS / Linux
.venv/bin/python mynaread.py
```
  
Common CLI flags:
- `--file <path>` — Play and caption a local audio file (`.wav`, `.mp3`, `.flac`, `.ogg`).
- `--port <number>` — Override the default port (`8765`).
- `--lan` / `--tailscale` — Enable Phone Access on startup over LAN or Tailscale.
- `--local-only` — Force strict localhost-only binding (`127.0.0.1`).
- `--backend <extension|vb_cable|proctap|file>` — Select an audio capture backend explicitly.
  
---
  
## Chrome Extension Permissions Explained
  
**MynaRead Bridge** follows the principle of least privilege: it requests only the permissions required for user-initiated tab audio capture, playback synchronization, and communicating with your local MynaRead server. It does **not** request broad website host permissions (`<all_urls>`).
  
### API Permissions
  
| Permission | What It Does | Scope |
| :--- | :--- | :--- |
| **`tabCapture`** | Grants access to a tab's audio stream as a `MediaStream` when triggered by a user gesture. | Core functionality: captures audio strictly from the single tab where you click **Capture This Tab** (in the popup or right-click menu). Never runs automatically or on uncaptured tabs. |
| **`offscreen`** | Allows the Manifest V3 service worker to create a hidden extension page (`offscreen.html`) with access to Web Audio APIs. | Manifest V3 service workers cannot use `navigator.mediaDevices.getUserMedia` or `AudioContext`/`AudioWorklet`. The offscreen document receives the `tabCapture` stream, converts it to PCM chunks via `pcm-worklet.js`, and forwards them to `ws://127.0.0.1`. It is closed as soon as capture stops. |
| **`activeTab`** | Grants temporary, one-time access to the currently active tab *only* when you explicitly click the extension action or context menu item. | Avoids asking for permanent access to all websites (`<all_urls>`). Lets MynaRead inject its playback-sync script solely into the tab you just chose to capture. |
| **`scripting`** | Programmatically injects JavaScript (`content.js`) into a specific tab. | Injects `content.js` on demand into the captured tab so MynaRead can read `<audio>`/`<video>` playback timestamps (`currentTime`, `duration`, `playbackRate`, `paused`) and respond to play/pause/seek/speed commands from the caption UI. Cleaned up immediately when capture stops. |
| **`storage`** | Reads and writes extension settings (`chrome.storage.local` and `chrome.storage.session`). | Stores your chosen local server port (default `8765`) in `storage.local` and tracks ephemeral runtime IDs (`capturedTabId`, `popupWindowId`) across service worker sleep/wake cycles in `storage.session`. |
| **`nativeMessaging`** | Sends local IPC messages to a single user-installed host registered on your machine (`com.mynaread.launcher`). | Enables 1-click startup: if you click **Capture This Tab** while the Python server is offline, the extension asks `com.mynaread.launcher` to start `mynaread.py`. The launcher only accepts messages from MynaRead's allowlisted extension ID and only supports starting the local server. |
| **`contextMenus`** | Adds a **MynaRead** submenu to Chrome's right-click menu on pages, audio, and video elements. | Lets you start/stop tab capture or focus the MynaRead window directly from a right-click without opening the toolbar popup. |
  
### Host Permissions
  
| Host Permission | What It Does | Why MynaRead Needs It |
| :--- | :--- | :--- |
| **`http://127.0.0.1/*`** | Allows HTTP requests strictly to your computer's local loopback address. | Used to check server health (`/health`), open the local UI (`http://127.0.0.1:8765/`), and gracefully stop the server (`/api/shutdown`) when you click **Stop Server** or close the popup window. |
| **`ws://127.0.0.1/*`** | Allows WebSocket connections strictly to your computer's local loopback address. | Used by the offscreen document to stream raw captured tab audio to `/ws/tab_audio` and exchange player telemetry/controls over `/ws/bridge`. |
  
### Security Summary
  
- **No remote data transmission from the extension:** Audio and page playback metadata are only ever sent to `127.0.0.1` (your own machine).
- **No background spying:** Nothing is injected into pages you visit unless you explicitly click **Capture This Tab** on that tab.
- **Local-only by default:** The Python server binds only to `127.0.0.1` unless you explicitly enable Phone Access, which enforces a 6-digit PIN with rate limiting.
- **Outward network traffic (Python server only):** Only occurs when downloading speech/VAD/vocal-separation models from Hugging Face / GitHub Releases, or when you browse/download dictionaries from the optional Dictionary Hub.
  
---
  
## Uninstalling
  
- **Windows:** Run `setup.bat --uninstall`
- **macOS / Linux:** Run `./setup.sh --uninstall`
  
This unregisters the Chrome Native Messaging host and removes `.venv/`. Your saved `transcripts/`, custom `dictionaries/`, `settings.json`, and downloaded `models/` are preserved unless you delete the folder manually. Finally, remove **MynaRead Bridge** from `chrome://extensions`.
  
---
  
## Troubleshooting
  
- **"Server Offline" or 1-click launch doesn't start the server:**
  - Make sure you ran `setup.bat` (Windows) or `./setup.sh` (macOS/Linux) at least once from the current folder location.
  - Check the newest log file in `logs/` (`logs/mynaread_server_*.log`) in the repository root for startup errors.
  - If using an unpacked extension build, verify you passed its exact 32-letter ID via `--ext-id <id>`.
- **Port 8765 is already in use:**
  - Change the port in the **MynaRead Bridge** popup (or in the **Advanced** menu of the MynaRead UI) to any free port between `1024` and `65535`.
- **No sound / audio errors on Linux:**
  - Ensure `libportaudio2` and `libsndfile1` (or your distro's equivalents listed above) are installed, then restart the server.
- **CUDA models not showing up:**
  - Run setup with `--cuda` (`setup.bat --cuda` or `./setup.sh --cuda`) on a Windows or Linux system with an NVIDIA GPU, and enable CUDA models in **Options / Advanced**. (macOS runs in CPU mode.)
