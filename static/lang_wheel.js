/**
 * Scrollbar-less floating language wheel picker for MynaRead.
 * - 'auto' stays pinned at the top.
 * - Preserves server order (e.g. en-US/es-US or en/es pinned before alphabetical codes).
 * - Desktop: mouse wheel scrolls normally; hovering over the top or bottom edge
 *   band smoothly auto-scrolls up/down; clicking selects immediately.
 * - Mobile / touch: vertical swipe scrolls freely; brief press-and-hold selects.
 */
(() => {
    const t = (key, params, fallback) => (
        window.MynaReadI18n ? window.MynaReadI18n.t(key, params, fallback) : (fallback ?? key)
    );
    const displayLangName = (code, fallbackName) => (
        window.MynaReadI18n ? window.MynaReadI18n.formatLanguageName(code, fallbackName) : (fallbackName || code)
    );

    const HOLD_SELECT_MS = 400;
    const HOLD_MOVE_CANCEL_PX = 10;
    const HOVER_BAND_PX = 34;
    const HOVER_MAX_SPEED_PX_PER_SEC = 210;

    function createLanguageWheel(triggerBtn, options = {}) {
        const onSelect = typeof options.onSelect === 'function' ? options.onSelect : () => {};

        let languages = ['auto'];
        let langNames = { auto: 'Auto-detect' };
        let currentLang = 'auto';
        let openState = false;

        let hoverDir = 0; // -1 up, 0 stop, +1 down
        let hoverStrength = 0; // 0..1
        let rafId = null;
        let lastFrameTs = 0;

        // Attach to body so bottomSheet never clips the wheel
        const popover = document.createElement('div');
        popover.className = 'lwPopover hidden';
        popover.setAttribute('role', 'listbox');
        popover.setAttribute('aria-label', t('lang.selector_aria'));

        const pinnedBox = document.createElement('div');
        pinnedBox.className = 'lwPinned';

        const scrollWrap = document.createElement('div');
        scrollWrap.className = 'lwScrollWrap';

        const fadeTop = document.createElement('div');
        fadeTop.className = 'lwFadeTop';

        const listEl = document.createElement('div');
        listEl.className = 'lwList';

        const fadeBottom = document.createElement('div');
        fadeBottom.className = 'lwFadeBottom';

        scrollWrap.appendChild(fadeTop);
        scrollWrap.appendChild(listEl);
        scrollWrap.appendChild(fadeBottom);
        popover.appendChild(pinnedBox);
        popover.appendChild(scrollWrap);
        document.body.appendChild(popover);

        function stopAutoScroll() {
            hoverDir = 0;
            hoverStrength = 0;
            if (rafId !== null) {
                cancelAnimationFrame(rafId);
                rafId = null;
            }
            lastFrameTs = 0;
        }

        function tickAutoScroll(ts) {
            if (!openState || hoverDir === 0) {
                stopAutoScroll();
                return;
            }
            if (lastFrameTs === 0) lastFrameTs = ts;
            const dt = Math.min(0.05, (ts - lastFrameTs) / 1000);
            lastFrameTs = ts;
            const speed = HOVER_MAX_SPEED_PX_PER_SEC * Math.max(0.25, hoverStrength);
            listEl.scrollTop += hoverDir * speed * dt;
            rafId = requestAnimationFrame(tickAutoScroll);
        }

        function ensureAutoScroll() {
            if (rafId === null && hoverDir !== 0 && openState) {
                lastFrameTs = 0;
                rafId = requestAnimationFrame(tickAutoScroll);
            }
        }

        function selectLanguage(code) {
            currentLang = code;
            syncTrigger();
            close();
            onSelect(code);
        }

        function buildItem(code) {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'lwItem';
            btn.dataset.lang = code;
            btn.setAttribute('role', 'option');
            btn.setAttribute('aria-selected', code === currentLang ? 'true' : 'false');
            btn.textContent = code;
            const fullName = displayLangName(code, langNames[code]);
            btn.title = t('lang.item_title', { code, name: fullName });
            if (code === currentLang) btn.classList.add('selected');

            let holdTimer = null;
            let startX = 0;
            let startY = 0;
            let lastTouchMs = 0;
            let ignoreClickUntil = 0;

            const cancelHold = () => {
                if (holdTimer !== null) {
                    clearTimeout(holdTimer);
                    holdTimer = null;
                }
                btn.classList.remove('holding');
            };

            btn.addEventListener('touchstart', (e) => {
                lastTouchMs = Date.now();
                if (e.touches.length !== 1) return;
                cancelHold();
                const t = e.touches[0];
                startX = t.clientX;
                startY = t.clientY;
                btn.classList.add('holding');
                holdTimer = setTimeout(() => {
                    holdTimer = null;
                    btn.classList.remove('holding');
                    ignoreClickUntil = Date.now() + 700;
                    try {
                        if (navigator.vibrate) navigator.vibrate(18);
                    } catch (_) { }
                    selectLanguage(code);
                }, HOLD_SELECT_MS);
            }, { passive: true });

            btn.addEventListener('touchmove', (e) => {
                if (holdTimer === null || e.touches.length !== 1) return;
                const t = e.touches[0];
                if (Math.hypot(t.clientX - startX, t.clientY - startY) > HOLD_MOVE_CANCEL_PX) {
                    cancelHold();
                }
            }, { passive: true });

            btn.addEventListener('touchend', cancelHold, { passive: true });
            btn.addEventListener('touchcancel', cancelHold, { passive: true });

            btn.addEventListener('contextmenu', (e) => {
                if (Date.now() - lastTouchMs < 1000) e.preventDefault();
            });

            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                const now = Date.now();
                if (now < ignoreClickUntil) return;
                // On touch devices, quick tap shouldn't accidentally select while scrolling
                if ((now - lastTouchMs) < 700) return;
                selectLanguage(code);
            });

            return btn;
        }

        function renderList() {
            while (pinnedBox.firstChild) pinnedBox.removeChild(pinnedBox.firstChild);
            while (listEl.firstChild) listEl.removeChild(listEl.firstChild);

            const hasAuto = languages.includes('auto');
            pinnedBox.style.display = hasAuto ? '' : 'none';
            if (hasAuto) {
                pinnedBox.appendChild(buildItem('auto'));
            }

            // Preserve server order (e.g. en-US/es-US or en/es pinned before alphabetical codes)
            const rest = languages.filter((c) => c !== 'auto');
            for (const code of rest) {
                listEl.appendChild(buildItem(code));
            }

            const desiredH = Math.min(168, Math.max(38, rest.length * 32 + 12));
            scrollWrap.style.height = rest.length ? `${desiredH}px` : '0px';
            scrollWrap.style.display = rest.length ? '' : 'none';
        }

        function syncTrigger() {
            popover.setAttribute('aria-label', t('lang.selector_aria'));
            if (!languages.length) {
                triggerBtn.textContent = '—';
                triggerBtn.disabled = true;
                triggerBtn.title = t('lang.unsupported_title');
                return;
            }
            triggerBtn.disabled = false;
            triggerBtn.textContent = currentLang || 'auto';
            const fullName = displayLangName(currentLang, langNames[currentLang]);
            triggerBtn.title = t('lang.current_title', { code: currentLang, name: fullName });
        }

        function positionPopover() {
            const rect = triggerBtn.getBoundingClientRect();
            const popW = popover.offsetWidth || 88;
            const popH = popover.offsetHeight || 200;

            let left = rect.right - popW;
            left = Math.max(8, Math.min(window.innerWidth - popW - 8, left));

            let top = rect.top - popH - 6;
            if (top < 8) {
                top = Math.min(window.innerHeight - popH - 8, rect.bottom + 6);
            }
            popover.style.left = `${Math.round(left)}px`;
            popover.style.top = `${Math.round(top)}px`;
        }

        function scrollSelectedIntoView() {
            const sel = listEl.querySelector('.lwItem.selected');
            if (sel) {
                const targetTop = sel.offsetTop - (listEl.clientHeight / 2) + (sel.offsetHeight / 2);
                listEl.scrollTop = Math.max(0, targetTop);
            } else {
                listEl.scrollTop = 0;
            }
        }

        function open() {
            if (!languages.length) return;
            openState = true;
            renderList();
            popover.classList.remove('hidden');
            triggerBtn.classList.add('open');
            triggerBtn.setAttribute('aria-expanded', 'true');
            positionPopover();
            scrollSelectedIntoView();
        }

        function close() {
            if (!openState) return;
            openState = false;
            stopAutoScroll();
            popover.classList.add('hidden');
            triggerBtn.classList.remove('open');
            triggerBtn.setAttribute('aria-expanded', 'false');
        }

        function toggle() {
            if (openState) close();
            else open();
        }

        // Desktop hover edge auto-scroll
        scrollWrap.addEventListener('pointermove', (e) => {
            if (e.pointerType !== 'mouse' || !openState) return;
            const rect = scrollWrap.getBoundingClientRect();
            const relY = e.clientY - rect.top;
            if (relY < HOVER_BAND_PX) {
                hoverDir = -1;
                hoverStrength = 1 - Math.max(0, relY) / HOVER_BAND_PX;
                ensureAutoScroll();
            } else if (relY > rect.height - HOVER_BAND_PX) {
                hoverDir = 1;
                hoverStrength = 1 - Math.max(0, rect.height - relY) / HOVER_BAND_PX;
                ensureAutoScroll();
            } else {
                stopAutoScroll();
            }
        });

        scrollWrap.addEventListener('pointerleave', (e) => {
            if (e.pointerType !== 'mouse') return;
            stopAutoScroll();
        });

        // Smooth wheel scrolling inside the popover
        scrollWrap.addEventListener('wheel', (e) => {
            if (!openState) return;
            e.preventDefault();
            listEl.scrollTop += e.deltaY * 0.65;
        }, { passive: false });

        triggerBtn.setAttribute('aria-haspopup', 'listbox');
        triggerBtn.setAttribute('aria-expanded', 'false');
        triggerBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            toggle();
        });

        document.addEventListener('click', (e) => {
            if (!openState) return;
            if (popover.contains(e.target) || triggerBtn.contains(e.target)) return;
            close();
        });

        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && openState) close();
        });

        window.addEventListener('resize', () => {
            if (openState) positionPopover();
        });

        syncTrigger();

        if (window.MynaReadI18n && window.MynaReadI18n.onChange) {
            window.MynaReadI18n.onChange(() => {
                syncTrigger();
                if (openState) renderList();
            });
        }

        return {
            setState({ supported, current, names }) {
                if (Array.isArray(supported)) {
                    const hasAuto = supported.includes('auto');
                    const rest = supported.filter((c) => c !== 'auto');
                    languages = hasAuto ? ['auto', ...rest] : rest;
                }
                if (names && typeof names === 'object') {
                    langNames = { ...langNames, ...names };
                }
                if (typeof current === 'string') {
                    currentLang = current;
                }
                syncTrigger();
                if (!languages.length) close();
                else if (openState) {
                    renderList();
                    positionPopover();
                }
            },
            isOpen() {
                return openState;
            },
            contains(target) {
                return popover.contains(target) || triggerBtn.contains(target);
            },
            close,
        };
    }

    window.MynaReadLangWheel = { create: createLanguageWheel };
})();