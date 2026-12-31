/**
 * Lightweight client-side i18n helper for MynaRead.
 * - Loads locale JSON catalogs from /static/locales/<lang>.json with English fallback.
 * - Persists per-device UI language preference in localStorage ('mynaread.uiLang').
 * - Applies translations to static DOM via data-i18n* attributes and notifies
 *   dynamic JS components via onChange() for instant reload-free switching.
 */
(() => {
    const STORAGE_KEY = 'mynaread.uiLang';
    const DEFAULT_LOCALE = 'en';

    const dictionaries = Object.create(null); // code -> flat or nested object
    let availableLocales = [];
    let currentLocale = '';
    let displayNamesCache = { locale: '', instance: null };
    let pluralRulesCache = { locale: '', instance: null };
    const listeners = new Set();

    function getTokenQuery() {
        try {
            const tok = new URLSearchParams(location.search).get('token');
            return tok ? `?token=${encodeURIComponent(tok)}` : '';
        } catch (_) {
            return '';
        }
    }

    function normalizeCode(raw) {
        if (typeof raw !== 'string') return '';
        const clean = raw.trim().replace(/_/g, '-');
        if (!/^[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{2,8})*$/.test(clean)) return '';
        return clean;
    }

    function lookup(dict, key) {
        if (!dict || typeof key !== 'string' || !key) return undefined;
        if (Object.prototype.hasOwnProperty.call(dict, key)) {
            const direct = dict[key];
            if (typeof direct === 'string') return direct;
        }
        const parts = key.split('.');
        let cur = dict;
        for (const p of parts) {
            if (!cur || typeof cur !== 'object' || !Object.prototype.hasOwnProperty.call(cur, p)) {
                return undefined;
            }
            cur = cur[p];
        }
        return typeof cur === 'string' ? cur : undefined;
    }

    function interpolate(template, params) {
        if (!params || typeof params !== 'object') return template;
        return template.replace(/\{([a-zA-Z0-9_]+)\}/g, (match, name) => {
            if (Object.prototype.hasOwnProperty.call(params, name) && params[name] !== undefined && params[name] !== null) {
                return String(params[name]);
            }
            return match;
        });
    }

    function t(key, params, fallback) {
        let raw = lookup(dictionaries[currentLocale], key);
        if (raw === undefined && currentLocale !== DEFAULT_LOCALE) {
            raw = lookup(dictionaries[DEFAULT_LOCALE], key);
        }
        if (raw === undefined) {
            raw = typeof fallback === 'string' ? fallback : key;
        }
        return interpolate(raw, params);
    }

    function getPluralCategory(count) {
        try {
            if (pluralRulesCache.locale !== currentLocale) {
                pluralRulesCache = {
                    locale: currentLocale,
                    instance: new Intl.PluralRules(currentLocale),
                };
            }
            return pluralRulesCache.instance.select(Number(count));
        } catch (_) {
            return Number(count) === 1 ? 'one' : 'other';
        }
    }

    function tp(baseKey, count, params) {
        const merged = { count, ...(params || {}) };
        const cat = getPluralCategory(count);
        const catKey = `${baseKey}_${cat}`;
        if (
            lookup(dictionaries[currentLocale], catKey) !== undefined
            || lookup(dictionaries[DEFAULT_LOCALE], catKey) !== undefined
        ) {
            return t(catKey, merged);
        }
        return t(`${baseKey}_other`, merged);
    }

    function formatLanguageName(code, fallbackName) {
        if (code === 'auto') return t('lang.auto', null, fallbackName || 'Auto-detect');
        if (!code || typeof code !== 'string') return fallbackName || '';
        try {
            if (typeof Intl !== 'undefined' && typeof Intl.DisplayNames === 'function') {
                if (displayNamesCache.locale !== currentLocale) {
                    displayNamesCache = {
                        locale: currentLocale,
                        instance: new Intl.DisplayNames([currentLocale], { type: 'language' }),
                    };
                }
                const localized = displayNamesCache.instance.of(code);
                if (localized && localized.toLowerCase() !== code.toLowerCase()) {
                    return localized;
                }
            }
        } catch (_) {
            // Fall back to server-provided English name
        }
        return fallbackName || code;
    }

    function applyDom(root = document) {
        if (!root || typeof root.querySelectorAll !== 'function') return;

        root.querySelectorAll('[data-i18n]').forEach((el) => {
            const key = el.getAttribute('data-i18n');
            if (!key) return;
            const val = lookup(dictionaries[currentLocale], key)
                ?? lookup(dictionaries[DEFAULT_LOCALE], key);
            if (val !== undefined) el.textContent = val;
        });

        root.querySelectorAll('[data-i18n-placeholder]').forEach((el) => {
            const key = el.getAttribute('data-i18n-placeholder');
            if (!key) return;
            const val = lookup(dictionaries[currentLocale], key)
                ?? lookup(dictionaries[DEFAULT_LOCALE], key);
            if (val !== undefined) el.setAttribute('placeholder', val);
        });

        root.querySelectorAll('[data-i18n-title]').forEach((el) => {
            const key = el.getAttribute('data-i18n-title');
            if (!key) return;
            const val = lookup(dictionaries[currentLocale], key)
                ?? lookup(dictionaries[DEFAULT_LOCALE], key);
            if (val !== undefined) el.setAttribute('title', val);
        });

        root.querySelectorAll('[data-i18n-aria]').forEach((el) => {
            const key = el.getAttribute('data-i18n-aria');
            if (!key) return;
            const val = lookup(dictionaries[currentLocale], key)
                ?? lookup(dictionaries[DEFAULT_LOCALE], key);
            if (val !== undefined) el.setAttribute('aria-label', val);
        });

        root.querySelectorAll('[data-i18n-alt]').forEach((el) => {
            const key = el.getAttribute('data-i18n-alt');
            if (!key) return;
            const val = lookup(dictionaries[currentLocale], key)
                ?? lookup(dictionaries[DEFAULT_LOCALE], key);
            if (val !== undefined) el.setAttribute('alt', val);
        });

        root.querySelectorAll('[data-i18n-tip]').forEach((el) => {
            const key = el.getAttribute('data-i18n-tip');
            if (!key) return;
            const val = lookup(dictionaries[currentLocale], key)
                ?? lookup(dictionaries[DEFAULT_LOCALE], key);
            if (val !== undefined) el.setAttribute('data-pc-tip', val);
        });
    }

    function applyDocumentMetadata() {
        const meta = availableLocales.find((l) => l.code === currentLocale)
            || (dictionaries[currentLocale] && dictionaries[currentLocale]._meta)
            || { code: currentLocale, dir: 'ltr' };
        document.documentElement.lang = meta.code || currentLocale || DEFAULT_LOCALE;
        document.documentElement.dir = meta.dir === 'rtl' ? 'rtl' : 'ltr';
    }

    function notifyListeners() {
        for (const fn of listeners) {
            try {
                fn(currentLocale);
            } catch (_) {
                // Keep other listeners running
            }
        }
    }

    async function loadLocaleFile(code) {
        const clean = normalizeCode(code) || DEFAULT_LOCALE;
        if (dictionaries[clean]) return dictionaries[clean];
        try {
            const resp = await fetch(`/static/locales/${encodeURIComponent(clean)}.json${getTokenQuery()}`, {
                cache: 'no-cache',
            });
            if (!resp.ok) return null;
            const data = await resp.json();
            if (data && typeof data === 'object') {
                dictionaries[clean] = data;
                return data;
            }
        } catch (_) {
            // Network/offline fallback
        }
        return null;
    }

    async function loadAvailableLocales() {
        try {
            const resp = await fetch(`/api/locales${getTokenQuery()}`, { cache: 'no-cache' });
            if (!resp.ok) return availableLocales;
            const data = await resp.json();
            if (data && data.ok && Array.isArray(data.locales)) {
                availableLocales = data.locales.filter(
                    (l) => l && typeof l.code === 'string' && typeof l.name === 'string'
                );
            }
        } catch (_) {
            // Keep empty list when server cannot be reached
        }
        return availableLocales;
    }

    function resolveInitialLocale() {
        if (!availableLocales.length) return '';
        let saved = '';
        try {
            saved = normalizeCode(localStorage.getItem(STORAGE_KEY) || '');
        } catch (_) { }
        const codes = new Set(availableLocales.map((l) => l.code.toLowerCase()));
        const canonical = new Map(availableLocales.map((l) => [l.code.toLowerCase(), l.code]));

        if (saved && codes.has(saved.toLowerCase())) {
            return canonical.get(saved.toLowerCase());
        }
        if (typeof navigator !== 'undefined' && Array.isArray(navigator.languages)) {
            for (const navLang of navigator.languages) {
                const norm = normalizeCode(navLang);
                if (!norm) continue;
                if (codes.has(norm.toLowerCase())) return canonical.get(norm.toLowerCase());
                const base = norm.split('-')[0].toLowerCase();
                if (codes.has(base)) return canonical.get(base);
            }
        }
        if (codes.has(DEFAULT_LOCALE)) return canonical.get(DEFAULT_LOCALE);
        return availableLocales[0].code;
    }

    async function setLocale(code, { persist = true } = {}) {
        if (!availableLocales.length) return '';
        const requested = normalizeCode(code);
        const match = availableLocales.find((l) => l.code.toLowerCase() === requested.toLowerCase());
        if (!match) return currentLocale;
        const target = match.code;

        const hasDefault = availableLocales.some((l) => l.code.toLowerCase() === DEFAULT_LOCALE);
        if (hasDefault) {
            await loadLocaleFile(DEFAULT_LOCALE);
        }
        if (target.toLowerCase() !== DEFAULT_LOCALE) {
            const loaded = await loadLocaleFile(target);
            currentLocale = loaded ? target : (hasDefault ? DEFAULT_LOCALE : currentLocale);
        } else {
            currentLocale = target;
        }

        if (persist && currentLocale) {
            try {
                localStorage.setItem(STORAGE_KEY, currentLocale);
            } catch (_) { }
        }

        applyDocumentMetadata();
        applyDom(document);
        notifyListeners();
        return currentLocale;
    }

    async function init() {
        await loadAvailableLocales();
        const hasDefault = availableLocales.some((l) => l.code.toLowerCase() === DEFAULT_LOCALE);
        if (hasDefault) {
            await loadLocaleFile(DEFAULT_LOCALE);
        }
        const chosen = resolveInitialLocale();
        if (chosen && chosen.toLowerCase() !== DEFAULT_LOCALE) {
            const loaded = await loadLocaleFile(chosen);
            currentLocale = loaded ? chosen : (hasDefault ? DEFAULT_LOCALE : '');
        } else {
            currentLocale = chosen;
        }
        applyDocumentMetadata();
        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', () => {
                applyDom(document);
                notifyListeners();
            }, { once: true });
        } else {
            applyDom(document);
            notifyListeners();
        }
        return currentLocale;
    }

    const ready = init();

    window.MynaReadI18n = {
        t,
        tp,
        applyDom,
        formatLanguageName,
        setLocale,
        getLocale: () => currentLocale,
        getAvailableLocales: () => availableLocales.map((l) => ({ ...l })),
        onChange(fn) {
            if (typeof fn !== 'function') return () => {};
            listeners.add(fn);
            return () => listeners.delete(fn);
        },
        ready,
    };
})();
