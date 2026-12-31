(() => {
    const t = (key, params, fallback) => (
        window.MynaReadI18n ? window.MynaReadI18n.t(key, params, fallback) : (fallback ?? key)
    );

    function formatBytes(bytes) {
        const num = Number(bytes);
        if (!Number.isFinite(num) || num <= 0) return '0 B';
        const units = ['B', 'KB', 'MB', 'GB'];
        let val = num;
        let idx = 0;
        while (val >= 1024 && idx < units.length - 1) {
            val /= 1024;
            idx += 1;
        }
        if (idx === 0) return `${Math.round(val)} B`;
        if (idx === 3) return `${val.toFixed(2)} GB`;
        return val < 10 ? `${val.toFixed(1)} ${units[idx]}` : `${Math.round(val)} ${units[idx]}`;
    }

    function createModelsPanel(containerEl, options = {}) {
        const send = typeof options.send === 'function' ? options.send : () => {};

        let models = [];
        let lastModelsSig = '';
        let openMenuKey = null;
        let confirmDeleteKey = null;

        containerEl.innerHTML = '';

        const wrap = document.createElement('div');
        wrap.className = 'advPanelWrap modelMgrWrap';

        const introNote = document.createElement('div');
        introNote.className = 'modelMgrIntro';

        const listEl = document.createElement('div');
        listEl.className = 'modelMgrList';

        const footerNote = document.createElement('div');
        footerNote.className = 'advFooterNote';

        wrap.appendChild(introNote);
        wrap.appendChild(listEl);
        wrap.appendChild(footerNote);
        containerEl.appendChild(wrap);

        // Single floating dropdown menu attached to document.body so scroll overflow never clips it
        const floatingMenu = document.createElement('div');
        floatingMenu.className = 'modelMgrMenu hidden';
        floatingMenu.setAttribute('role', 'menu');
        document.body.appendChild(floatingMenu);

        let activeAnchorBtn = null;

        function closeMenu() {
            openMenuKey = null;
            floatingMenu.classList.add('hidden');
            floatingMenu.innerHTML = '';
            if (activeAnchorBtn) {
                activeAnchorBtn.setAttribute('aria-expanded', 'false');
                activeAnchorBtn = null;
            }
        }

        function positionMenu(anchorEl) {
            if (!anchorEl) return;
            const rect = anchorEl.getBoundingClientRect();
            const vw = window.innerWidth || document.documentElement.clientWidth || 360;
            const vh = window.innerHeight || document.documentElement.clientHeight || 640;

            floatingMenu.style.visibility = 'hidden';
            floatingMenu.classList.remove('hidden');
            const mRect = floatingMenu.getBoundingClientRect();
            const mw = mRect.width || 190;
            const mh = mRect.height || 64;

            let left = rect.right - mw;
            if (left < 8) left = 8;
            if (left + mw > vw - 8) left = Math.max(8, vw - mw - 8);

            let top = rect.bottom + 5;
            if (top + mh > vh - 8 && rect.top - mh - 5 >= 8) {
                top = rect.top - mh - 5;
            }

            floatingMenu.style.left = `${Math.round(left)}px`;
            floatingMenu.style.top = `${Math.round(top)}px`;
            floatingMenu.style.visibility = '';
        }

        function openMenuForModel(model, anchorBtn, isLastShown) {
            if (openMenuKey === model.key) {
                closeMenu();
                return;
            }
            closeMenu();
            openMenuKey = model.key;
            activeAnchorBtn = anchorBtn;
            anchorBtn.setAttribute('aria-expanded', 'true');

            const delItemBtn = document.createElement('button');
            delItemBtn.type = 'button';
            delItemBtn.className = 'smallBtn danger modelMgrMenuItem';
            delItemBtn.setAttribute('role', 'menuitem');
            delItemBtn.disabled = isLastShown;
            delItemBtn.textContent = model.hidden
                ? t('models.menu_delete_disk')
                : t('models.menu_hide_delete');
            if (isLastShown) {
                delItemBtn.title = t('models.last_visible_tip');
            }

            const meta = document.createElement('div');
            meta.className = 'txMenuMeta';
            if (isLastShown) {
                meta.textContent = t('models.last_visible_tip');
            } else if (model.downloaded && model.disk_bytes > 0) {
                meta.textContent = t('models.menu_meta_size', { size: formatBytes(model.disk_bytes) });
            } else {
                meta.textContent = t('models.menu_meta_not_downloaded');
            }

            delItemBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                if (isLastShown) return;
                closeMenu();
                confirmDeleteKey = model.key;
                render();
            });

            floatingMenu.appendChild(delItemBtn);
            floatingMenu.appendChild(meta);
            positionMenu(anchorBtn);
        }

        function onDocClick(e) {
            if (!openMenuKey) return;
            if (floatingMenu.contains(e.target)) return;
            if (activeAnchorBtn && activeAnchorBtn.contains(e.target)) return;
            closeMenu();
        }

        function onViewportChange() {
            if (openMenuKey) closeMenu();
        }

        document.addEventListener('click', onDocClick);
        containerEl.addEventListener('scroll', onViewportChange, { passive: true });
        window.addEventListener('resize', onViewportChange);

        function render() {
            const shownCount = models.filter((m) => !m.hidden).length;

            introNote.textContent = t('models.intro');
            footerNote.textContent = t('models.footer_note');

            if (confirmDeleteKey && !models.some((m) => m.key === confirmDeleteKey)) {
                confirmDeleteKey = null;
            }
            if (openMenuKey && !models.some((m) => m.key === openMenuKey)) {
                closeMenu();
            }

            while (listEl.firstChild) listEl.removeChild(listEl.firstChild);

            if (!models.length) {
                const empty = document.createElement('div');
                empty.className = 'modelMgrEmpty';
                empty.textContent = t('models.empty');
                listEl.appendChild(empty);
                return;
            }

            for (const m of models) {
                const isHidden = Boolean(m.hidden);
                const isLastShown = !isHidden && shownCount <= 1;

                const card = document.createElement('div');
                card.className = 'sheetSettingRow advPortCard modelMgrCard';
                if (isHidden) card.classList.add('is-hidden');

                const top = document.createElement('div');
                top.className = 'modelMgrTop';

                const info = document.createElement('div');
                info.className = 'sheetSettingText modelMgrInfo';

                const titleEl = document.createElement('span');
                titleEl.className = 'sheetSettingTitle modelMgrTitle';
                titleEl.textContent = m.label || m.key;

                const hintEl = document.createElement('span');
                hintEl.className = 'sheetSettingHint';
                const parts = [];
                if (m.active) parts.push(t('models.tag_active'));
                if (m.downloaded && m.disk_bytes > 0) {
                    parts.push(t('models.tag_on_disk', { size: formatBytes(m.disk_bytes) }));
                } else {
                    parts.push(t('models.tag_not_downloaded'));
                }
                hintEl.textContent = parts.join(' · ');

                info.appendChild(titleEl);
                info.appendChild(hintEl);

                const actions = document.createElement('div');
                actions.className = 'modelMgrActions';

                const showBtn = document.createElement('button');
                showBtn.type = 'button';
                showBtn.className = 'smallBtn modelShowBtn';
                showBtn.textContent = t('models.btn_show');
                showBtn.classList.toggle('active', !isHidden);
                showBtn.setAttribute('aria-pressed', !isHidden ? 'true' : 'false');
                showBtn.addEventListener('click', () => {
                    closeMenu();
                    if (confirmDeleteKey === m.key) confirmDeleteKey = null;
                    if (isHidden) {
                        send({ type: 'set_model_hidden', model: m.key, hidden: false });
                    }
                });

                const hideSplit = document.createElement('div');
                hideSplit.className = 'splitBtn modelHideSplit';
                hideSplit.classList.toggle('hide-selected', isHidden);

                const hideBtn = document.createElement('button');
                hideBtn.type = 'button';
                hideBtn.className = 'smallBtn splitMain modelHideBtn';
                hideBtn.textContent = t('models.btn_hide');
                hideBtn.classList.toggle('active', isHidden);
                hideBtn.setAttribute('aria-pressed', isHidden ? 'true' : 'false');
                hideBtn.disabled = isLastShown;
                if (isLastShown) {
                    hideBtn.title = t('models.last_visible_tip');
                }
                hideBtn.addEventListener('click', () => {
                    closeMenu();
                    if (isLastShown) return;
                    if (!isHidden) {
                        send({ type: 'set_model_hidden', model: m.key, hidden: true });
                    }
                });

                const arrowBtn = document.createElement('button');
                arrowBtn.type = 'button';
                arrowBtn.className = 'smallBtn splitArrow modelHideArrow';
                arrowBtn.textContent = '▾';
                arrowBtn.classList.toggle('active', isHidden);
                arrowBtn.setAttribute('aria-haspopup', 'menu');
                arrowBtn.setAttribute('aria-expanded', openMenuKey === m.key ? 'true' : 'false');
                arrowBtn.setAttribute('aria-label', t('models.more_options_aria', { name: m.label || m.key }));
                arrowBtn.title = isLastShown ? t('models.last_visible_tip') : t('models.more_options_title');
                arrowBtn.disabled = isLastShown;
                arrowBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    if (isLastShown) return;
                    openMenuForModel(m, arrowBtn, isLastShown);
                });
                if (openMenuKey === m.key) {
                    activeAnchorBtn = arrowBtn;
                }

                hideSplit.appendChild(hideBtn);
                hideSplit.appendChild(arrowBtn);

                actions.appendChild(showBtn);
                actions.appendChild(hideSplit);

                top.appendChild(info);
                top.appendChild(actions);
                card.appendChild(top);

                // Inline delete confirmation bar
                if (confirmDeleteKey === m.key) {
                    const confirmBar = document.createElement('div');
                    confirmBar.className = 'txConflictBar';

                    const msgEl = document.createElement('div');
                    msgEl.className = 'txConflictMsg';
                    msgEl.style.whiteSpace = 'normal';
                    const name = m.label || m.key;
                    if (m.downloaded && m.disk_bytes > 0) {
                        const size = formatBytes(m.disk_bytes);
                        msgEl.textContent = isHidden
                            ? t('models.delete_confirm_hidden_size', { name, size })
                            : t('models.delete_confirm_shown_size', { name, size });
                    } else {
                        msgEl.textContent = isHidden
                            ? t('models.delete_confirm_hidden_nodisk', { name })
                            : t('models.delete_confirm_shown_nodisk', { name });
                    }

                    const barActions = document.createElement('div');
                    barActions.className = 'txConflictActions';

                    const yesBtn = document.createElement('button');
                    yesBtn.type = 'button';
                    yesBtn.className = 'smallBtn overwrite';
                    yesBtn.textContent = t('models.btn_yes_delete');
                    yesBtn.addEventListener('click', () => {
                        confirmDeleteKey = null;
                        render();
                        send({ type: 'delete_model', model: m.key });
                    });

                    const cancelBtn = document.createElement('button');
                    cancelBtn.type = 'button';
                    cancelBtn.className = 'smallBtn';
                    cancelBtn.textContent = t('common.cancel');
                    cancelBtn.addEventListener('click', () => {
                        confirmDeleteKey = null;
                        render();
                    });

                    barActions.appendChild(yesBtn);
                    barActions.appendChild(cancelBtn);
                    confirmBar.appendChild(msgEl);
                    confirmBar.appendChild(barActions);
                    card.appendChild(confirmBar);
                }

                listEl.appendChild(card);
            }
        }

        if (window.MynaReadI18n && window.MynaReadI18n.onChange) {
            window.MynaReadI18n.onChange(render);
        }

        render();

        return {
            setState(next) {
                if (!next || typeof next !== 'object') return;
                if (Array.isArray(next.manage_models)) {
                    const sig = JSON.stringify(next.manage_models);
                    if (sig !== lastModelsSig) {
                        lastModelsSig = sig;
                        models = next.manage_models.map((m) => ({ ...m }));
                        render();
                    }
                }
            },
            closeTransient() {
                closeMenu();
                if (confirmDeleteKey !== null) {
                    confirmDeleteKey = null;
                    render();
                }
            },
            hasOpenMenu() {
                return Boolean(openMenuKey);
            },
        };
    }

    window.MynaReadModelsPanel = { create: createModelsPanel };
})();
