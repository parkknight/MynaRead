(() => {
    const t = (key, params, fallback) => (
        window.MynaReadI18n ? window.MynaReadI18n.t(key, params, fallback) : (fallback ?? key)
    );

    const VAD_PARAM_DEFS = [
        {
            key: 'threshold',
            labelKey: 'adv.vad_params.threshold_label',
            tipKey: 'adv.vad_params.threshold_tip',
            min: 0.10,
            max: 0.90,
            step: 0.05,
            defaultVal: 0.35,
            format: (v) => Number(v).toFixed(2),
        },
        {
            key: 'pre_roll_ms',
            labelKey: 'adv.vad_params.pre_roll_ms_label',
            tipKey: 'adv.vad_params.pre_roll_ms_tip',
            min: 0,
            max: 600,
            step: 25,
            defaultVal: 250,
            format: (v) => `${Math.round(v)} ms`,
        },
        {
            key: 'min_silence_ms',
            labelKey: 'adv.vad_params.min_silence_ms_label',
            tipKey: 'adv.vad_params.min_silence_ms_tip',
            min: 100,
            max: 1500,
            step: 50,
            defaultVal: 300,
            format: (v) => `${Math.round(v)} ms`,
        },
        {
            key: 'min_speech_ms',
            labelKey: 'adv.vad_params.min_speech_ms_label',
            tipKey: 'adv.vad_params.min_speech_ms_tip',
            min: 50,
            max: 1000,
            step: 25,
            defaultVal: 250,
            format: (v) => `${Math.round(v)} ms`,
        },
        {
            key: 'hard_max_sec',
            labelKey: 'adv.vad_params.hard_max_sec_label',
            tipKey: 'adv.vad_params.hard_max_sec_tip',
            min: 2.0,
            max: 15.0,
            step: 0.5,
            defaultVal: 6.0,
            format: (v) => `${Number(v).toFixed(1)}s`,
        },
    ];

    function createAdvancedPanel(containerEl, options = {}) {
        const send = typeof options.send === 'function' ? options.send : () => {};
        const bindTooltip = typeof options.bindTooltip === 'function' ? options.bindTooltip : () => {};
        const hideTooltip = typeof options.hideTooltip === 'function' ? options.hideTooltip : () => {};
        const onSyncOverrideToggle = typeof options.onSyncOverrideToggle === 'function'
            ? options.onSyncOverrideToggle
            : () => {};
        const onResetAll = typeof options.onResetAll === 'function'
            ? options.onResetAll
            : () => {};
        const onOpenManageModels = typeof options.onOpenManageModels === 'function'
            ? options.onOpenManageModels
            : () => {};

        let state = {
            musicMode: false,
            vadEnabled: true,
            vadParams: {
                threshold: 0.35,
                pre_roll_ms: 250,
                min_silence_ms: 300,
                min_speech_ms: 250,
                hard_max_sec: 6.0,
            },
            captureBackend: '',
            advVocalPlayback: false,
            advLiveVocalPlayback: false,
            vocalRmsGate: 0.012,
            syncOverrideEnabled: false,
            showCudaModels: false,
            maxVramGb: 4.0,
            manageModels: [],
            keepServerRunning: false,
            saveAllTracks: false,
            whisperRollingPrompt: true,
            chunkMaxSec: 4.5,
            serverPort: 8765,
            savedPort: 8765,
        };
        let portDirty = false;
        let gateDirty = false;
        let vramDirty = false;
        let confirmResetOpen = false;
        let vadSectionOpen = false;
        const vadDirty = new Set();
        const vadControls = {};

        containerEl.innerHTML = '';

        const wrap = document.createElement('div');
        wrap.className = 'advPanelWrap';

        // --- Row 0: UI Language ---
        const uiLangRow = document.createElement('div');
        uiLangRow.className = 'sheetSettingRow';

        const uiLangText = document.createElement('div');
        uiLangText.className = 'sheetSettingText';
        const uiLangTitle = document.createElement('span');
        uiLangTitle.className = 'sheetSettingTitle';
        const uiLangHint = document.createElement('span');
        uiLangHint.className = 'sheetSettingHint';
        uiLangText.appendChild(uiLangTitle);
        uiLangText.appendChild(uiLangHint);

        const uiLangSel = document.createElement('select');
        uiLangSel.className = 'advSelect';

        uiLangRow.appendChild(uiLangText);
        uiLangRow.appendChild(uiLangSel);

        function syncUiLangOptions() {
            const locales = window.MynaReadI18n ? window.MynaReadI18n.getAvailableLocales() : [];
            const cur = window.MynaReadI18n ? window.MynaReadI18n.getLocale() : '';
            while (uiLangSel.firstChild) uiLangSel.removeChild(uiLangSel.firstChild);
            if (!locales.length) {
                const emptyOpt = document.createElement('option');
                emptyOpt.value = '';
                emptyOpt.textContent = '—';
                uiLangSel.appendChild(emptyOpt);
                uiLangSel.disabled = true;
                return;
            }
            uiLangSel.disabled = false;
            for (const loc of locales) {
                const opt = document.createElement('option');
                opt.value = loc.code;
                opt.textContent = loc.name || loc.code;
                uiLangSel.appendChild(opt);
            }
            uiLangSel.value = cur || locales[0].code;
        }

        uiLangSel.addEventListener('change', () => {
            if (window.MynaReadI18n && uiLangSel.value) {
                window.MynaReadI18n.setLocale(uiLangSel.value);
            }
        });

        // --- Row 1: Per-Device Caption Sync Override ---
        const syncOvrRow = document.createElement('div');
        syncOvrRow.className = 'sheetSettingRow';

        const syncOvrText = document.createElement('div');
        syncOvrText.className = 'sheetSettingText';
        const syncOvrTitle = document.createElement('span');
        syncOvrTitle.className = 'sheetSettingTitle';
        const syncOvrHint = document.createElement('span');
        syncOvrHint.className = 'sheetSettingHint';
        syncOvrText.appendChild(syncOvrTitle);
        syncOvrText.appendChild(syncOvrHint);

        const syncOvrBtn = document.createElement('button');
        syncOvrBtn.type = 'button';
        syncOvrBtn.className = 'smallBtn';
        syncOvrBtn.setAttribute('aria-pressed', 'false');

        syncOvrRow.appendChild(syncOvrText);
        syncOvrRow.appendChild(syncOvrBtn);

        // --- Row 2: Isolated Vocal Playback (Local File) ---
        const fileRow = document.createElement('div');
        fileRow.className = 'sheetSettingRow';

        const fileText = document.createElement('div');
        fileText.className = 'sheetSettingText';
        const fileTitle = document.createElement('span');
        fileTitle.className = 'sheetSettingTitle';
        const fileHint = document.createElement('span');
        fileHint.className = 'sheetSettingHint';
        fileText.appendChild(fileTitle);
        fileText.appendChild(fileHint);

        const fileToggleBtn = document.createElement('button');
        fileToggleBtn.type = 'button';
        fileToggleBtn.className = 'smallBtn';
        fileToggleBtn.setAttribute('aria-pressed', 'false');

        fileRow.appendChild(fileText);
        fileRow.appendChild(fileToggleBtn);

        // --- Row 3: Real-Time Vocal Playback Monitor (Live Capture) ---
        const liveRow = document.createElement('div');
        liveRow.className = 'sheetSettingRow';

        const liveText = document.createElement('div');
        liveText.className = 'sheetSettingText';
        const liveTitle = document.createElement('span');
        liveTitle.className = 'sheetSettingTitle';
        const liveHint = document.createElement('span');
        liveHint.className = 'sheetSettingHint';
        liveText.appendChild(liveTitle);
        liveText.appendChild(liveHint);

        const liveControls = document.createElement('div');
        liveControls.className = 'advInlineControls';

        const gateInput = document.createElement('input');
        gateInput.type = 'number';
        gateInput.className = 'advGateInput';
        gateInput.min = '0';
        gateInput.max = '0.2';
        gateInput.step = '0.001';
        gateInput.inputMode = 'decimal';
        gateInput.disabled = true;

        const liveToggleBtn = document.createElement('button');
        liveToggleBtn.type = 'button';
        liveToggleBtn.className = 'smallBtn';
        liveToggleBtn.setAttribute('aria-pressed', 'false');

        liveControls.appendChild(gateInput);
        liveControls.appendChild(liveToggleBtn);
        liveRow.appendChild(liveText);
        liveRow.appendChild(liveControls);

        // --- Row 4: Show CUDA Models (with Max VRAM input) ---
        const cudaRow = document.createElement('div');
        cudaRow.className = 'sheetSettingRow';

        const cudaText = document.createElement('div');
        cudaText.className = 'sheetSettingText';
        const cudaTipBtn = document.createElement('button');
        cudaTipBtn.type = 'button';
        cudaTipBtn.className = 'tipBtn';
        cudaTipBtn.setAttribute('aria-expanded', 'false');
        const cudaTitle = document.createElement('span');
        const cudaTipIcon = document.createElement('span');
        cudaTipIcon.className = 'tipIcon';
        cudaTipIcon.setAttribute('aria-hidden', 'true');
        cudaTipIcon.textContent = '?';
        cudaTipBtn.appendChild(cudaTitle);
        cudaTipBtn.appendChild(cudaTipIcon);

        const cudaHint = document.createElement('span');
        cudaHint.className = 'sheetSettingHint';
        cudaText.appendChild(cudaTipBtn);
        cudaText.appendChild(cudaHint);

        const cudaControls = document.createElement('div');
        cudaControls.className = 'advInlineControls';

        const vramInput = document.createElement('input');
        vramInput.type = 'number';
        vramInput.className = 'advGateInput';
        vramInput.min = '0';
        vramInput.max = '256';
        vramInput.step = '0.5';
        vramInput.inputMode = 'decimal';
        vramInput.disabled = true;

        const vramUnit = document.createElement('span');
        vramUnit.style.cssText = 'font-size:11px;color:#9ca3af;user-select:none;';

        const cudaToggleBtn = document.createElement('button');
        cudaToggleBtn.type = 'button';
        cudaToggleBtn.className = 'smallBtn';
        cudaToggleBtn.setAttribute('aria-pressed', 'false');

        bindTooltip(cudaRow, cudaTipBtn, vramInput);

        cudaControls.appendChild(vramInput);
        cudaControls.appendChild(vramUnit);
        cudaControls.appendChild(cudaToggleBtn);
        cudaRow.appendChild(cudaText);
        cudaRow.appendChild(cudaControls);

        // --- Row 4b: Manage Models (Show / Hide / Delete) ---
        const manageModelsRow = document.createElement('div');
        manageModelsRow.className = 'sheetSettingRow';

        const manageModelsText = document.createElement('div');
        manageModelsText.className = 'sheetSettingText';
        const manageModelsTitle = document.createElement('span');
        manageModelsTitle.className = 'sheetSettingTitle';
        const manageModelsHint = document.createElement('span');
        manageModelsHint.className = 'sheetSettingHint';
        manageModelsText.appendChild(manageModelsTitle);
        manageModelsText.appendChild(manageModelsHint);

        const manageModelsBtn = document.createElement('button');
        manageModelsBtn.type = 'button';
        manageModelsBtn.className = 'smallBtn';

        manageModelsRow.appendChild(manageModelsText);
        manageModelsRow.appendChild(manageModelsBtn);

        // --- Row 5: Whisper Rolling Prompt ---
        const promptRow = document.createElement('div');
        promptRow.className = 'sheetSettingRow';

        const promptText = document.createElement('div');
        promptText.className = 'sheetSettingText';
        const promptTitle = document.createElement('span');
        promptTitle.className = 'sheetSettingTitle';
        const promptHint = document.createElement('span');
        promptHint.className = 'sheetSettingHint';
        promptText.appendChild(promptTitle);
        promptText.appendChild(promptHint);

        const promptToggleBtn = document.createElement('button');
        promptToggleBtn.type = 'button';
        promptToggleBtn.className = 'smallBtn';
        promptToggleBtn.setAttribute('aria-pressed', 'true');

        promptRow.appendChild(promptText);
        promptRow.appendChild(promptToggleBtn);

        // --- Row 5b: Chunk Length (ChunkGate max seconds) ---
        const chunkCard = document.createElement('div');
        chunkCard.className = 'sheetSettingRow advPortCard';

        const chunkTop = document.createElement('div');
        chunkTop.className = 'advPortTop';

        const chunkText = document.createElement('div');
        chunkText.className = 'sheetSettingText';
        const chunkTitle = document.createElement('span');
        chunkTitle.className = 'sheetSettingTitle';
        const chunkHint = document.createElement('span');
        chunkHint.className = 'sheetSettingHint';
        chunkText.appendChild(chunkTitle);
        chunkText.appendChild(chunkHint);

        const chunkVal = document.createElement('span');
        chunkVal.className = 'advChunkVal';
        chunkVal.textContent = '4.5s';

        chunkTop.appendChild(chunkText);
        chunkTop.appendChild(chunkVal);

        const chunkRange = document.createElement('input');
        chunkRange.type = 'range';
        chunkRange.min = '2.0';
        chunkRange.max = '10.0';
        chunkRange.step = '0.5';
        chunkRange.value = '4.5';

        chunkCard.appendChild(chunkTop);
        chunkCard.appendChild(chunkRange);

        // --- Row 6: Collapsible VAD Settings (5 parameters) ---
        const vadCard = document.createElement('div');
        vadCard.className = 'sheetSettingRow advPortCard advAccordionCard';

        const vadHeaderBtn = document.createElement('button');
        vadHeaderBtn.type = 'button';
        vadHeaderBtn.className = 'advAccordionHeader';
        vadHeaderBtn.setAttribute('aria-expanded', 'false');

        const vadHeaderText = document.createElement('div');
        vadHeaderText.className = 'sheetSettingText';
        const vadHeaderTitle = document.createElement('span');
        vadHeaderTitle.className = 'sheetSettingTitle';
        const vadHeaderHint = document.createElement('span');
        vadHeaderHint.className = 'sheetSettingHint';
        vadHeaderText.appendChild(vadHeaderTitle);
        vadHeaderText.appendChild(vadHeaderHint);

        const vadArrow = document.createElement('span');
        vadArrow.className = 'advAccordionArrow';
        vadArrow.setAttribute('aria-hidden', 'true');
        vadArrow.textContent = '▾';

        vadHeaderBtn.appendChild(vadHeaderText);
        vadHeaderBtn.appendChild(vadArrow);

        const vadBody = document.createElement('div');
        vadBody.className = 'advAccordionBody hidden';

        for (const def of VAD_PARAM_DEFS) {
            const pRow = document.createElement('div');
            pRow.className = 'advParamRow';

            const pTop = document.createElement('div');
            pTop.className = 'advParamTop';

            const tipBtn = document.createElement('button');
            tipBtn.type = 'button';
            tipBtn.className = 'tipBtn';
            tipBtn.setAttribute('aria-expanded', 'false');
            const lblSpan = document.createElement('span');
            const iconSpan = document.createElement('span');
            iconSpan.className = 'tipIcon';
            iconSpan.setAttribute('aria-hidden', 'true');
            iconSpan.textContent = '?';
            tipBtn.appendChild(lblSpan);
            tipBtn.appendChild(iconSpan);

            const valEl = document.createElement('span');
            valEl.className = 'advChunkVal';
            valEl.textContent = def.format(def.defaultVal);

            pTop.appendChild(tipBtn);
            pTop.appendChild(valEl);

            const rangeEl = document.createElement('input');
            rangeEl.type = 'range';
            rangeEl.min = String(def.min);
            rangeEl.max = String(def.max);
            rangeEl.step = String(def.step);
            rangeEl.value = String(def.defaultVal);

            rangeEl.addEventListener('input', () => {
                vadDirty.add(def.key);
                const num = Number(rangeEl.value);
                state.vadParams[def.key] = num;
                valEl.textContent = def.format(num);
            });

            rangeEl.addEventListener('change', () => {
                vadDirty.delete(def.key);
                const num = Number(rangeEl.value);
                state.vadParams[def.key] = num;
                valEl.textContent = def.format(num);
                send({ type: 'set_vad_params', params: { [def.key]: num } });
            });

            bindTooltip(pRow, tipBtn, rangeEl);

            pRow.appendChild(pTop);
            pRow.appendChild(rangeEl);
            vadBody.appendChild(pRow);

            vadControls[def.key] = { def, pRow, lblSpan, rangeEl, valEl };
        }

        const vadResetRow = document.createElement('div');
        vadResetRow.className = 'advVadResetRow';

        const vadResetBtn = document.createElement('button');
        vadResetBtn.type = 'button';
        vadResetBtn.className = 'smallBtn';

        vadResetBtn.addEventListener('click', () => {
            vadDirty.clear();
            hideTooltip();
            send({ type: 'reset_vad_params' });
        });

        vadResetRow.appendChild(vadResetBtn);
        vadBody.appendChild(vadResetRow);

        vadCard.appendChild(vadHeaderBtn);
        vadCard.appendChild(vadBody);

        // --- Row 7: Keep Server Running ---
        const keepRunningRow = document.createElement('div');
        keepRunningRow.className = 'sheetSettingRow';

        const keepRunningText = document.createElement('div');
        keepRunningText.className = 'sheetSettingText';
        const keepRunningTitle = document.createElement('span');
        keepRunningTitle.className = 'sheetSettingTitle';
        const keepRunningHint = document.createElement('span');
        keepRunningHint.className = 'sheetSettingHint';
        keepRunningText.appendChild(keepRunningTitle);
        keepRunningText.appendChild(keepRunningHint);

        const keepRunningBtn = document.createElement('button');
        keepRunningBtn.type = 'button';
        keepRunningBtn.className = 'smallBtn';
        keepRunningBtn.setAttribute('aria-pressed', 'false');

        keepRunningRow.appendChild(keepRunningText);
        keepRunningRow.appendChild(keepRunningBtn);

        // --- Row 7b: Save All Tracks (Transcript Save Override) ---
        const saveAllTracksRow = document.createElement('div');
        saveAllTracksRow.className = 'sheetSettingRow';

        const saveAllTracksText = document.createElement('div');
        saveAllTracksText.className = 'sheetSettingText';
        const saveAllTracksTitle = document.createElement('span');
        saveAllTracksTitle.className = 'sheetSettingTitle';
        const saveAllTracksHint = document.createElement('span');
        saveAllTracksHint.className = 'sheetSettingHint';
        saveAllTracksText.appendChild(saveAllTracksTitle);
        saveAllTracksText.appendChild(saveAllTracksHint);

        const saveAllTracksBtn = document.createElement('button');
        saveAllTracksBtn.type = 'button';
        saveAllTracksBtn.className = 'smallBtn';
        saveAllTracksBtn.setAttribute('aria-pressed', 'false');

        saveAllTracksRow.appendChild(saveAllTracksText);
        saveAllTracksRow.appendChild(saveAllTracksBtn);

        // --- Row 8: Server Port ---
        const portCard = document.createElement('div');
        portCard.className = 'sheetSettingRow advPortCard';

        const portTop = document.createElement('div');
        portTop.className = 'advPortTop';

        const portText = document.createElement('div');
        portText.className = 'sheetSettingText';
        const portTitle = document.createElement('span');
        portTitle.className = 'sheetSettingTitle';
        const portHint = document.createElement('span');
        portHint.className = 'sheetSettingHint';
        portText.appendChild(portTitle);
        portText.appendChild(portHint);

        const portControls = document.createElement('div');
        portControls.className = 'advPortControls';

        const portInput = document.createElement('input');
        portInput.type = 'number';
        portInput.className = 'advPortInput';
        portInput.min = '1024';
        portInput.max = '65535';
        portInput.step = '1';
        portInput.inputMode = 'numeric';

        const portSaveBtn = document.createElement('button');
        portSaveBtn.type = 'button';
        portSaveBtn.className = 'smallBtn';

        portControls.appendChild(portInput);
        portControls.appendChild(portSaveBtn);

        portTop.appendChild(portText);
        portTop.appendChild(portControls);

        const portNotice = document.createElement('div');
        portNotice.className = 'advPortNotice hidden';

        portCard.appendChild(portTop);
        portCard.appendChild(portNotice);

        // --- Row 9: Reset All Settings (inline confirmation) ---
        const resetCard = document.createElement('div');
        resetCard.className = 'sheetSettingRow advPortCard';

        const resetTop = document.createElement('div');
        resetTop.className = 'advPortTop';

        const resetText = document.createElement('div');
        resetText.className = 'sheetSettingText';
        const resetTitle = document.createElement('span');
        resetTitle.className = 'sheetSettingTitle';
        const resetHint = document.createElement('span');
        resetHint.className = 'sheetSettingHint';
        resetText.appendChild(resetTitle);
        resetText.appendChild(resetHint);

        const resetBtn = document.createElement('button');
        resetBtn.type = 'button';
        resetBtn.className = 'smallBtn danger';

        resetTop.appendChild(resetText);
        resetTop.appendChild(resetBtn);

        const resetConfirmBar = document.createElement('div');
        resetConfirmBar.className = 'txConflictBar hidden';

        const resetConfirmMsg = document.createElement('div');
        resetConfirmMsg.className = 'txConflictMsg';
        resetConfirmMsg.style.whiteSpace = 'normal';

        const resetConfirmActions = document.createElement('div');
        resetConfirmActions.className = 'txConflictActions';

        const resetConfirmBtn = document.createElement('button');
        resetConfirmBtn.type = 'button';
        resetConfirmBtn.className = 'smallBtn overwrite';

        const resetCancelBtn = document.createElement('button');
        resetCancelBtn.type = 'button';
        resetCancelBtn.className = 'smallBtn';

        resetConfirmActions.appendChild(resetConfirmBtn);
        resetConfirmActions.appendChild(resetCancelBtn);
        resetConfirmBar.appendChild(resetConfirmMsg);
        resetConfirmBar.appendChild(resetConfirmActions);

        resetCard.appendChild(resetTop);
        resetCard.appendChild(resetConfirmBar);

        const footerNote = document.createElement('div');
        footerNote.className = 'advFooterNote';

        wrap.appendChild(uiLangRow);
        wrap.appendChild(syncOvrRow);
        wrap.appendChild(fileRow);
        wrap.appendChild(liveRow);
        wrap.appendChild(cudaRow);
        wrap.appendChild(manageModelsRow);
        wrap.appendChild(promptRow);
        wrap.appendChild(chunkCard);
        wrap.appendChild(vadCard);
        wrap.appendChild(saveAllTracksRow);
        wrap.appendChild(keepRunningRow);
        wrap.appendChild(portCard);
        wrap.appendChild(resetCard);
        wrap.appendChild(footerNote);
        containerEl.appendChild(wrap);

        function applyStaticLabels() {
            uiLangTitle.textContent = t('adv.ui_lang_title');
            uiLangHint.textContent = t('adv.ui_lang_hint');
            uiLangSel.setAttribute('aria-label', t('adv.ui_lang_aria'));
            syncUiLangOptions();

            syncOvrTitle.textContent = t('adv.sync_ovr_title');
            fileTitle.textContent = t('adv.file_vocal_title');
            liveTitle.textContent = t('adv.live_vocal_title');
            gateInput.title = t('adv.gate_title');
            gateInput.setAttribute('aria-label', t('adv.gate_aria'));

            cudaRow.setAttribute('data-pc-tip', t('adv.cuda_tip'));
            cudaTitle.textContent = t('adv.cuda_title');
            vramInput.title = t('adv.vram_title');
            vramInput.setAttribute('aria-label', t('adv.vram_aria'));
            vramUnit.textContent = t('adv.vram_unit');

            manageModelsTitle.textContent = t('adv.manage_models_title');
            manageModelsBtn.textContent = t('adv.manage_models_open');

            promptTitle.textContent = t('adv.prompt_title');
            chunkTitle.textContent = t('adv.chunk_title');
            chunkRange.setAttribute('aria-label', t('adv.chunk_aria'));

            vadHeaderTitle.textContent = t('adv.vad_title');
            vadResetBtn.textContent = t('adv.vad_reset');
            for (const ctrl of Object.values(vadControls)) {
                const lbl = t(ctrl.def.labelKey);
                ctrl.lblSpan.textContent = lbl;
                ctrl.rangeEl.setAttribute('aria-label', lbl);
                ctrl.pRow.setAttribute('data-pc-tip', t(ctrl.def.tipKey));
            }

            keepRunningTitle.textContent = t('adv.keep_running_title');
            saveAllTracksTitle.textContent = t('adv.save_all_tracks_title');

            portTitle.textContent = t('adv.port_title');
            portInput.setAttribute('aria-label', t('adv.port_aria'));
            portSaveBtn.textContent = t('common.save');

            resetTitle.textContent = t('adv.reset_title');
            resetHint.textContent = t('adv.reset_hint');
            resetBtn.textContent = t('common.reset');
            resetConfirmMsg.textContent = t('adv.reset_confirm_msg');
            resetConfirmBtn.textContent = t('common.yes_reset');
            resetCancelBtn.textContent = t('common.cancel');
            footerNote.textContent = t('adv.footer_note');
        }

        function render() {
            applyStaticLabels();

            // Per-device caption sync override
            syncOvrBtn.textContent = state.syncOverrideEnabled ? t('common.on') : t('common.off');
            syncOvrBtn.classList.toggle('active', state.syncOverrideEnabled);
            syncOvrBtn.setAttribute('aria-pressed', state.syncOverrideEnabled ? 'true' : 'false');
            syncOvrHint.textContent = state.syncOverrideEnabled
                ? t('adv.sync_ovr_hint_on')
                : t('adv.sync_ovr_hint_off');

            // File vocal playback toggle
            fileToggleBtn.textContent = state.advVocalPlayback ? t('common.on') : t('common.off');
            fileToggleBtn.classList.toggle('active', state.advVocalPlayback);
            fileToggleBtn.setAttribute('aria-pressed', state.advVocalPlayback ? 'true' : 'false');

            if (!state.musicMode) {
                fileHint.textContent = t('adv.file_vocal_hint_no_music');
            } else if (state.captureBackend !== 'file') {
                fileHint.textContent = t('adv.file_vocal_hint_local_only');
            } else if (state.advVocalPlayback) {
                fileHint.textContent = t('adv.file_vocal_hint_on');
            } else {
                fileHint.textContent = t('adv.file_vocal_hint_off');
            }

            // Live vocal monitor toggle + inline RMS gate field
            liveToggleBtn.textContent = state.advLiveVocalPlayback ? t('common.on') : t('common.off');
            liveToggleBtn.classList.toggle('active', state.advLiveVocalPlayback);
            liveToggleBtn.setAttribute('aria-pressed', state.advLiveVocalPlayback ? 'true' : 'false');
            gateInput.disabled = !state.advLiveVocalPlayback;
            if (!gateDirty && document.activeElement !== gateInput) {
                gateInput.value = state.vocalRmsGate.toFixed(3);
            }

            if (!state.musicMode) {
                liveHint.textContent = t('adv.live_vocal_hint_no_music');
            } else if (state.captureBackend === 'file') {
                liveHint.textContent = t('adv.live_vocal_hint_live_only');
            } else if (state.advLiveVocalPlayback) {
                liveHint.textContent = t('adv.live_vocal_hint_on');
            } else {
                liveHint.textContent = t('adv.live_vocal_hint_off');
            }

            // Show CUDA models toggle + max VRAM input
            cudaToggleBtn.textContent = state.showCudaModels ? t('common.on') : t('common.off');
            cudaToggleBtn.classList.toggle('active', state.showCudaModels);
            cudaToggleBtn.setAttribute('aria-pressed', state.showCudaModels ? 'true' : 'false');
            vramInput.disabled = !state.showCudaModels;
            vramUnit.style.opacity = state.showCudaModels ? '1' : '0.4';
            const fmtVram = (val) => String(Math.round(val * 100) / 100);
            if (!vramDirty && document.activeElement !== vramInput) {
                vramInput.value = fmtVram(state.maxVramGb);
            }
            cudaHint.textContent = state.showCudaModels
                ? t('adv.cuda_hint_on', { vram: fmtVram(state.maxVramGb) })
                : t('adv.cuda_hint_off');

            // Manage Models summary hint
            const totalAvail = state.manageModels.length;
            const hiddenCount = state.manageModels.filter((m) => m && m.hidden).length;
            const shownCount = Math.max(0, totalAvail - hiddenCount);
            if (!totalAvail) {
                manageModelsHint.textContent = t('adv.manage_models_hint_default');
            } else if (hiddenCount > 0) {
                manageModelsHint.textContent = t('adv.manage_models_hint_hidden', {
                    shown: shownCount,
                    total: totalAvail,
                    hidden: hiddenCount,
                });
            } else {
                manageModelsHint.textContent = t('adv.manage_models_hint_all', {
                    total: totalAvail,
                });
            }

            // Whisper rolling prompt toggle
            promptToggleBtn.textContent = state.whisperRollingPrompt ? t('common.on') : t('common.off');
            promptToggleBtn.classList.toggle('active', state.whisperRollingPrompt);
            promptToggleBtn.setAttribute('aria-pressed', state.whisperRollingPrompt ? 'true' : 'false');

            if (state.musicMode) {
                promptHint.textContent = t('adv.prompt_hint_music');
            } else if (state.whisperRollingPrompt) {
                promptHint.textContent = t('adv.prompt_hint_on');
            } else {
                promptHint.textContent = t('adv.prompt_hint_off');
            }

            // Chunk length slider
            chunkVal.textContent = `${state.chunkMaxSec.toFixed(1)}s`;
            if (document.activeElement !== chunkRange) {
                chunkRange.value = String(state.chunkMaxSec);
            }
            const chunkActive = !state.vadEnabled || (state.musicMode && state.captureBackend !== 'file');
            chunkHint.textContent = chunkActive
                ? t('adv.chunk_hint_active')
                : t('adv.chunk_hint_inactive');

            // Collapsible VAD settings
            vadHeaderBtn.setAttribute('aria-expanded', vadSectionOpen ? 'true' : 'false');
            vadArrow.classList.toggle('open', vadSectionOpen);
            vadBody.classList.toggle('hidden', !vadSectionOpen);
            vadHeaderHint.textContent = state.vadEnabled
                ? t('adv.vad_hint_on')
                : t('adv.vad_hint_off');

            for (const [key, ctrl] of Object.entries(vadControls)) {
                const v = state.vadParams[key];
                if (typeof v !== 'number' || !Number.isFinite(v)) continue;
                ctrl.valEl.textContent = ctrl.def.format(v);
                if (!vadDirty.has(key) && document.activeElement !== ctrl.rangeEl) {
                    ctrl.rangeEl.value = String(v);
                }
            }

            // Save all tracks override toggle
            saveAllTracksBtn.textContent = state.saveAllTracks ? t('common.on') : t('common.off');
            saveAllTracksBtn.classList.toggle('active', state.saveAllTracks);
            saveAllTracksBtn.setAttribute('aria-pressed', state.saveAllTracks ? 'true' : 'false');
            saveAllTracksHint.textContent = state.saveAllTracks
                ? t('adv.save_all_tracks_hint_on')
                : t('adv.save_all_tracks_hint_off');

            // Keep server running toggle
            keepRunningBtn.textContent = state.keepServerRunning ? t('common.on') : t('common.off');
            keepRunningBtn.classList.toggle('active', state.keepServerRunning);
            keepRunningBtn.setAttribute('aria-pressed', state.keepServerRunning ? 'true' : 'false');
            keepRunningHint.textContent = state.keepServerRunning
                ? t('adv.keep_running_hint_on')
                : t('adv.keep_running_hint_off');

            // Port
            if (!portDirty && document.activeElement !== portInput) {
                portInput.value = String(state.savedPort);
            }
            portHint.textContent = t('adv.port_hint', { port: state.serverPort });

            if (state.savedPort !== state.serverPort) {
                portNotice.textContent = t('adv.port_restart_notice', { port: state.savedPort });
                portNotice.classList.remove('hidden', 'err');
            } else if (!portNotice.classList.contains('err')) {
                portNotice.classList.add('hidden');
            } else {
                portNotice.textContent = t('adv.port_invalid');
            }

            // Reset confirmation bar
            resetConfirmBar.classList.toggle('hidden', !confirmResetOpen);
            resetBtn.disabled = confirmResetOpen;
        }

        if (window.MynaReadI18n && window.MynaReadI18n.onChange) {
            window.MynaReadI18n.onChange(render);
        }

        function submitGate() {
            const raw = Number(gateInput.value);
            gateDirty = false;
            if (!Number.isFinite(raw)) {
                gateInput.value = state.vocalRmsGate.toFixed(3);
                return;
            }
            const clamped = Math.round(Math.max(0, Math.min(0.2, raw)) * 10000) / 10000;
            state.vocalRmsGate = clamped;
            gateInput.value = clamped.toFixed(3);
            send({ type: 'set_vocal_rms_gate', value: clamped });
        }

        function submitVram() {
            const raw = Number(vramInput.value);
            vramDirty = false;
            if (!Number.isFinite(raw)) {
                vramInput.value = String(Math.round(state.maxVramGb * 100) / 100);
                return;
            }
            const clamped = Math.round(Math.max(0, Math.min(256, raw)) * 100) / 100;
            state.maxVramGb = clamped;
            vramInput.value = String(clamped);
            render();
            send({ type: 'set_max_vram_gb', value: clamped });
        }

        function submitPort() {
            const raw = Number(portInput.value);
            if (!Number.isInteger(raw) || raw < 1024 || raw > 65535) {
                portNotice.textContent = t('adv.port_invalid');
                portNotice.classList.remove('hidden');
                portNotice.classList.add('err');
                return;
            }
            portNotice.classList.remove('err');
            portDirty = false;
            send({ type: 'set_server_port', port: raw });
        }

        syncOvrBtn.addEventListener('click', () => {
            state.syncOverrideEnabled = !state.syncOverrideEnabled;
            render();
            onSyncOverrideToggle(state.syncOverrideEnabled);
        });

        fileToggleBtn.addEventListener('click', () => {
            state.advVocalPlayback = !state.advVocalPlayback;
            render();
            send({ type: 'set_adv_vocal_playback', enabled: state.advVocalPlayback });
        });

        liveToggleBtn.addEventListener('click', () => {
            state.advLiveVocalPlayback = !state.advLiveVocalPlayback;
            render();
            send({ type: 'set_adv_live_vocal_playback', enabled: state.advLiveVocalPlayback });
        });

        gateInput.addEventListener('input', () => {
            gateDirty = true;
        });
        gateInput.addEventListener('change', submitGate);
        gateInput.addEventListener('blur', () => {
            if (gateDirty) submitGate();
        });
        gateInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                submitGate();
                gateInput.blur();
            }
        });

        cudaToggleBtn.addEventListener('click', () => {
            state.showCudaModels = !state.showCudaModels;
            render();
            send({ type: 'set_show_cuda_models', enabled: state.showCudaModels });
        });

        manageModelsBtn.addEventListener('click', () => {
            hideTooltip();
            onOpenManageModels();
        });

        vramInput.addEventListener('input', () => {
            vramDirty = true;
        });
        vramInput.addEventListener('change', submitVram);
        vramInput.addEventListener('blur', () => {
            if (vramDirty) submitVram();
        });
        vramInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                submitVram();
                vramInput.blur();
            }
        });

        keepRunningBtn.addEventListener('click', () => {
            state.keepServerRunning = !state.keepServerRunning;
            render();
            send({ type: 'set_keep_server_running', enabled: state.keepServerRunning });
        });

        saveAllTracksBtn.addEventListener('click', () => {
            state.saveAllTracks = !state.saveAllTracks;
            render();
            send({ type: 'set_save_all_tracks', enabled: state.saveAllTracks });
        });

        promptToggleBtn.addEventListener('click', () => {
            state.whisperRollingPrompt = !state.whisperRollingPrompt;
            render();
            send({ type: 'set_whisper_rolling_prompt', enabled: state.whisperRollingPrompt });
        });

        chunkRange.addEventListener('input', () => {
            const val = Number(chunkRange.value);
            state.chunkMaxSec = val;
            chunkVal.textContent = `${val.toFixed(1)}s`;
            send({ type: 'set_chunk_max_sec', value: val });
        });

        vadHeaderBtn.addEventListener('click', () => {
            vadSectionOpen = !vadSectionOpen;
            if (!vadSectionOpen) hideTooltip();
            render();
        });

        portInput.addEventListener('input', () => {
            portDirty = true;
            portNotice.classList.remove('err');
        });
        portInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') submitPort();
        });
        portSaveBtn.addEventListener('click', submitPort);

        resetBtn.addEventListener('click', () => {
            confirmResetOpen = true;
            render();
        });
        resetCancelBtn.addEventListener('click', () => {
            confirmResetOpen = false;
            render();
        });
        resetConfirmBtn.addEventListener('click', () => {
            confirmResetOpen = false;
            portDirty = false;
            gateDirty = false;
            vramDirty = false;
            vadDirty.clear();
            render();
            onResetAll();
        });

        render();

        return {
            setState(next) {
                if (!next || typeof next !== 'object') return;
                if (typeof next.music_mode === 'boolean') state.musicMode = next.music_mode;
                if (typeof next.vad_enabled === 'boolean') state.vadEnabled = next.vad_enabled;
                if (next.vad_params && typeof next.vad_params === 'object') {
                    for (const def of VAD_PARAM_DEFS) {
                        const val = next.vad_params[def.key];
                        if (typeof val === 'number' && Number.isFinite(val) && !vadDirty.has(def.key)) {
                            state.vadParams[def.key] = val;
                        }
                    }
                }
                if (typeof next.capture_backend === 'string') state.captureBackend = next.capture_backend;
                if (typeof next.adv_vocal_playback === 'boolean') state.advVocalPlayback = next.adv_vocal_playback;
                if (typeof next.adv_live_vocal_playback === 'boolean') state.advLiveVocalPlayback = next.adv_live_vocal_playback;
                if (typeof next.vocal_rms_gate === 'number') state.vocalRmsGate = next.vocal_rms_gate;
                if (typeof next.sync_override_enabled === 'boolean') state.syncOverrideEnabled = next.sync_override_enabled;
                if (typeof next.show_cuda_models === 'boolean') state.showCudaModels = next.show_cuda_models;
                if (typeof next.max_vram_gb === 'number' && !vramDirty) state.maxVramGb = next.max_vram_gb;
                if (Array.isArray(next.manage_models)) state.manageModels = next.manage_models;
                if (typeof next.keep_server_running === 'boolean') state.keepServerRunning = next.keep_server_running;
                if (typeof next.save_all_tracks === 'boolean') state.saveAllTracks = next.save_all_tracks;
                if (typeof next.whisper_rolling_prompt === 'boolean') state.whisperRollingPrompt = next.whisper_rolling_prompt;
                if (typeof next.chunk_max_sec === 'number') state.chunkMaxSec = next.chunk_max_sec;
                if (typeof next.server_port === 'number') state.serverPort = next.server_port;
                if (typeof next.saved_port === 'number') state.savedPort = next.saved_port;
                render();
            },
            hideConfirm() {
                if (confirmResetOpen) {
                    confirmResetOpen = false;
                    render();
                }
            },
        };
    }

    window.MynaReadAdvancedPanel = { create: createAdvancedPanel };
})();