(() => {
    const t = (key, params, fallback) => (
        window.MynaReadI18n ? window.MynaReadI18n.t(key, params, fallback) : (fallback ?? key)
    );
    const tp = (baseKey, count, params) => (
        window.MynaReadI18n ? window.MynaReadI18n.tp(baseKey, count, params) : `${count}`
    );

    function formatBytes(bytes) {
        if (!bytes || bytes <= 0) return '';
        if (bytes < 1024) return `${bytes} B`;
        return `${(bytes / 1024).toFixed(1)} KB`;
    }

    function directChildFolders(allFolders, currentFolder) {
        const prefix = currentFolder ? `${currentFolder}/` : '';
        const children = new Set();
        for (const f of allFolders || []) {
            if (!f) continue;
            if (prefix) {
                if (!f.startsWith(prefix)) continue;
                const rest = f.slice(prefix.length);
                const seg = rest.split('/')[0];
                if (seg) children.add(`${prefix}${seg}`);
            } else {
                const seg = f.split('/')[0];
                if (seg) children.add(seg);
            }
        }
        return Array.from(children).sort((a, b) => a.toLowerCase().localeCompare(b.toLowerCase()));
    }

    function createHubBrowser(container, options = {}) {
        const tokenParam = options.tokenParam || new URLSearchParams(location.search).get('token') || '';
        const tokenQuery = tokenParam ? `?token=${encodeURIComponent(tokenParam)}` : '';
        const apiUrl = (path, extraParams = {}) => {
            const p = new URLSearchParams();
            if (tokenParam) p.set('token', tokenParam);
            for (const [k, v] of Object.entries(extraParams)) {
                if (v !== undefined && v !== null) p.set(k, String(v));
            }
            const qs = p.toString();
            return qs ? `${path}?${qs}` : path;
        };

        let allFolders = [];
        let folderCounts = {};
        let currentFolder = typeof options.initialFolder === 'string' ? options.initialFolder : '';
        let currentQuery = '';
        let localDicts = new Set(Array.isArray(options.localDicts) ? options.localDicts : []);
        let activeDict = options.activeDict || '';
        let repoLabel = '';
        let repoUrl = '';
        let catalogSource = '';
        let loading = false;
        let initialized = false;
        let searchTimer = null;
        let lastRequestId = 0;
        let lastItems = [];

        // Build DOM
        container.innerHTML = '';
        const root = document.createElement('div');
        root.className = 'hubRoot';

        const toolbar = document.createElement('div');
        toolbar.className = 'hubToolbar';

        const searchInput = document.createElement('input');
        searchInput.type = 'search';
        searchInput.className = 'hubSearchInput';

        const refreshBtn = document.createElement('button');
        refreshBtn.type = 'button';
        refreshBtn.className = 'hubBtn';
        refreshBtn.textContent = '↻';

        toolbar.appendChild(searchInput);
        toolbar.appendChild(refreshBtn);

        const breadcrumbs = document.createElement('nav');
        breadcrumbs.className = 'hubBreadcrumbs';

        const statusEl = document.createElement('div');
        statusEl.className = 'hubStatus';

        const warnEl = document.createElement('div');
        warnEl.className = 'hubWarn';
        warnEl.setAttribute('role', 'alert');
        warnEl.style.display = 'none';

        const warnTextEl = document.createElement('span');
        warnTextEl.className = 'hubWarnText';

        const warnCloseBtn = document.createElement('button');
        warnCloseBtn.type = 'button';
        warnCloseBtn.className = 'hubWarnClose';
        warnCloseBtn.textContent = '×';

        warnEl.appendChild(warnTextEl);
        warnEl.appendChild(warnCloseBtn);

        const listEl = document.createElement('div');
        listEl.className = 'hubList';

        const footer = document.createElement('div');
        footer.className = 'hubFooter';

        const footerMeta = document.createElement('span');

        const repoLink = document.createElement('a');
        repoLink.className = 'hubRepoLink';
        repoLink.target = '_blank';
        repoLink.rel = 'noopener noreferrer';
        repoLink.style.display = 'none';

        footer.appendChild(footerMeta);
        footer.appendChild(repoLink);

        root.appendChild(toolbar);
        root.appendChild(breadcrumbs);
        root.appendChild(statusEl);
        root.appendChild(warnEl);
        root.appendChild(listEl);
        root.appendChild(footer);
        container.appendChild(root);

        function applyStaticLabels() {
            searchInput.placeholder = t('hub.search_placeholder');
            searchInput.setAttribute('aria-label', t('hub.search_aria'));
            refreshBtn.title = t('hub.refresh_title');
            refreshBtn.setAttribute('aria-label', t('hub.refresh_aria'));
            breadcrumbs.setAttribute('aria-label', t('hub.breadcrumbs_aria'));
            warnCloseBtn.title = t('common.ignore_warning');
            warnCloseBtn.setAttribute('aria-label', t('common.dismiss_warning'));
            footerMeta.textContent = t('hub.footer_meta');
        }
        applyStaticLabels();

        function setStatus(text, kind = '') {
            statusEl.textContent = text || '';
            statusEl.className = 'hubStatus' + (kind ? ` ${kind}` : '');
        }

        let currentWarnText = '';
        let dismissedWarnText = '';

        function setWarning(text, { forceShow = false } = {}) {
            const clean = typeof text === 'string' ? text.trim() : '';
            currentWarnText = clean;
            if (!clean || forceShow) {
                dismissedWarnText = '';
            }
            const visible = Boolean(clean) && clean !== dismissedWarnText;
            warnTextEl.textContent = visible ? `⚠ ${clean}` : '';
            warnEl.style.display = visible ? '' : 'none';
        }

        warnCloseBtn.addEventListener('click', () => {
            dismissedWarnText = currentWarnText;
            warnEl.style.display = 'none';
        });

        if (typeof options.dictWarning === 'string' && options.dictWarning.trim()) {
            setWarning(options.dictWarning);
        }

        function renderBreadcrumbs() {
            while (breadcrumbs.firstChild) breadcrumbs.removeChild(breadcrumbs.firstChild);

            if (currentQuery.trim()) {
                const label = document.createElement('span');
                label.className = 'hubCrumb current';
                label.textContent = t('hub.search_results_crumb', { query: currentQuery.trim() });
                breadcrumbs.appendChild(label);
                return;
            }

            const addCrumb = (text, path, isCurrent) => {
                const btn = document.createElement('button');
                btn.type = 'button';
                btn.className = 'hubCrumb' + (isCurrent ? ' current' : '');
                btn.textContent = text;
                if (isCurrent) {
                    btn.disabled = true;
                } else {
                    btn.addEventListener('click', () => navigateFolder(path));
                }
                breadcrumbs.appendChild(btn);
            };

            const parts = currentFolder ? currentFolder.split('/').filter(Boolean) : [];
            addCrumb(t('hub.root_crumb'), '', parts.length === 0);
            let acc = '';
            parts.forEach((seg, idx) => {
                const sep = document.createElement('span');
                sep.className = 'hubCrumbSep';
                sep.textContent = '/';
                breadcrumbs.appendChild(sep);
                acc = acc ? `${acc}/${seg}` : seg;
                addCrumb(seg, acc, idx === parts.length - 1);
            });
        }

        function renderList(items) {
            lastItems = Array.isArray(items) ? items : [];
            while (listEl.firstChild) listEl.removeChild(listEl.firstChild);
            const searching = Boolean(currentQuery.trim());

            if (!searching) {
                const children = directChildFolders(allFolders, currentFolder);
                if (children.length > 0) {
                    const fLabel = document.createElement('div');
                    fLabel.className = 'hubSectionLabel';
                    fLabel.textContent = t('hub.folders_section');
                    listEl.appendChild(fLabel);

                    for (const folderPath of children) {
                        const row = document.createElement('button');
                        row.type = 'button';
                        row.className = 'hubFolderRow';

                        const left = document.createElement('span');
                        left.className = 'hubFolderLeft';
                        const icon = document.createElement('span');
                        icon.textContent = '📁';
                        const name = document.createElement('span');
                        name.className = 'hubFolderName';
                        name.textContent = folderPath.split('/').pop();
                        left.appendChild(icon);
                        left.appendChild(name);

                        const meta = document.createElement('span');
                        meta.className = 'hubFolderMeta';
                        const subCount = directChildFolders(allFolders, folderPath).length;
                        const dictCount = Number(folderCounts[folderPath] || 0);
                        if (dictCount > 0) meta.textContent = tp('hub.dict_count', dictCount);
                        else if (subCount > 0) meta.textContent = tp('hub.folder_count', subCount);
                        else meta.textContent = t('common.open');

                        row.appendChild(left);
                        row.appendChild(meta);
                        row.addEventListener('click', () => navigateFolder(folderPath));
                        listEl.appendChild(row);
                    }
                }
            }

            if (lastItems.length > 0) {
                const dLabel = document.createElement('div');
                dLabel.className = 'hubSectionLabel';
                dLabel.textContent = searching
                    ? t('hub.matches_section', { count: lastItems.length })
                    : t('hub.dicts_section', { count: lastItems.length });
                listEl.appendChild(dLabel);

                for (const item of lastItems) {
                    const row = document.createElement('div');
                    row.className = 'hubDictRow';

                    const info = document.createElement('div');
                    info.className = 'hubDictInfo';

                    const title = document.createElement('div');
                    title.className = 'hubDictTitle';
                    title.textContent = item.title || item.id;

                    const metaParts = [];
                    if (searching && item.folder) metaParts.push(`📁 ${item.folder}`);
                    if (item.author && item.publication_year) metaParts.push(`${item.author} (${item.publication_year})`);
                    else if (item.author) metaParts.push(item.author);
                    else if (item.publication_year) metaParts.push(item.publication_year);
                    if (item.language) metaParts.push(item.language);
                    if (item.entries > 0 || item.hotwords > 0) {
                        metaParts.push(t('hub.meta_rules_boosts', { entries: item.entries, hotwords: item.hotwords }));
                    } else if (item.size > 0) {
                        metaParts.push(formatBytes(item.size));
                    }
                    const meta = document.createElement('div');
                    meta.className = 'hubDictMeta';
                    meta.textContent = metaParts.join(' · ') || item.file;

                    info.appendChild(title);
                    info.appendChild(meta);

                    const dlBtn = document.createElement('button');
                    dlBtn.type = 'button';
                    const isActive = item.id === activeDict;
                    const isInstalled = localDicts.has(item.id);
                    if (isActive) {
                        dlBtn.className = 'hubBtn active';
                        dlBtn.textContent = t('hub.btn_active_update');
                        dlBtn.title = t('hub.btn_active_update_title');
                    } else if (isInstalled) {
                        dlBtn.className = 'hubBtn';
                        dlBtn.textContent = t('hub.btn_update_use');
                        dlBtn.title = t('hub.btn_update_use_title');
                    } else {
                        dlBtn.className = 'hubBtn primary';
                        dlBtn.textContent = t('hub.btn_download');
                        dlBtn.title = t('hub.btn_download_title');
                    }
                    dlBtn.addEventListener('click', () => downloadItem(item, dlBtn));

                    row.appendChild(info);
                    row.appendChild(dlBtn);
                    listEl.appendChild(row);
                }
            } else if (!loading) {
                const empty = document.createElement('div');
                empty.className = 'hubEmpty';
                if (searching) {
                    empty.textContent = t('hub.empty_search', { query: currentQuery.trim() });
                } else {
                    const hasSub = directChildFolders(allFolders, currentFolder).length > 0;
                    if (!hasSub) {
                        empty.textContent = currentFolder
                            ? t('hub.empty_folder', { folder: currentFolder })
                            : t('hub.empty_repo');
                    } else {
                        empty.textContent = t('hub.empty_pick_folder');
                    }
                }
                listEl.appendChild(empty);
            }
        }

        async function persistFolder(folderPath) {
            try {
                await fetch(`/api/hub/folder${tokenQuery}`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ folder: folderPath }),
                });
            } catch (_) {
                // Non-fatal
            }
            if (typeof options.onFolderChanged === 'function') {
                options.onFolderChanged(folderPath);
            }
        }

        async function navigateFolder(folderPath) {
            currentFolder = folderPath || '';
            currentQuery = '';
            searchInput.value = '';
            renderBreadcrumbs();
            persistFolder(currentFolder);
            await fetchSearch({ refresh: false, useCurrentFolder: true });
        }

        async function fetchSearch({ refresh = false, useCurrentFolder = initialized } = {}) {
            const reqId = ++lastRequestId;
            loading = true;
            refreshBtn.disabled = true;
            if (!initialized) setStatus(t('hub.status_loading'));
            else if (refresh) setStatus(t('hub.status_refreshing'));

            const params = {
                q: currentQuery.trim(),
            };
            if (useCurrentFolder) params.folder = currentFolder;
            if (refresh) params.refresh = '1';

            try {
                const resp = await fetch(apiUrl('/api/hub/search', params));
                const data = await resp.json();
                if (reqId !== lastRequestId) return;

                if (!resp.ok || !data.ok) {
                    setStatus(data.error || t('hub.status_load_error', { status: resp.status }), 'err');
                    renderBreadcrumbs();
                    renderList([]);
                    return;
                }

                if (Array.isArray(data.folders)) allFolders = data.folders;
                if (data.folder_counts && typeof data.folder_counts === 'object') folderCounts = data.folder_counts;
                if (Array.isArray(data.local_dicts)) localDicts = new Set(data.local_dicts);
                if (typeof data.active_dict === 'string') activeDict = data.active_dict;
                if (data.repo) repoLabel = data.repo;
                if (data.repo_url) {
                    repoUrl = data.repo_url;
                    repoLink.href = repoUrl;
                    repoLink.textContent = `${repoLabel} ↗`;
                    repoLink.style.display = '';
                }
                if (data.source) catalogSource = data.source;

                // On first load, adopt the server-persisted folder from settings.json
                if (!initialized) {
                    initialized = true;
                    const remembered = typeof data.last_folder === 'string' ? data.last_folder : '';
                    currentFolder = remembered;
                } else if (typeof data.folder === 'string' && !currentQuery.trim()) {
                    currentFolder = data.folder;
                }

                if (currentQuery.trim()) {
                    setStatus(tp('hub.status_results', data.items.length), '');
                } else if (data.all_count === 0) {
                    setStatus(t('hub.status_connected_empty'), '');
                } else if (catalogSource === 'tree') {
                    setStatus(tp('hub.status_tree', data.all_count), '');
                } else {
                    setStatus(tp('hub.status_avail', data.all_count), '');
                }

                renderBreadcrumbs();
                renderList(Array.isArray(data.items) ? data.items : []);
            } catch (err) {
                if (reqId !== lastRequestId) return;
                setStatus(t('hub.status_network_error', { error: err && err.message ? err.message : err }), 'err');
                renderBreadcrumbs();
                renderList([]);
            } finally {
                if (reqId === lastRequestId) {
                    loading = false;
                    refreshBtn.disabled = false;
                }
            }
        }

        async function downloadItem(item, btn) {
            const origText = btn.textContent;
            btn.disabled = true;
            btn.textContent = t('hub.btn_downloading');
            setStatus(t('hub.status_downloading', { name: item.title || item.id }));

            try {
                const resp = await fetch(`/api/hub/download${tokenQuery}`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ id: item.id, file: item.file, merge: true }),
                });
                const data = await resp.json();
                if (!resp.ok || !data.ok) {
                    setStatus(data.error || t('hub.status_download_failed', { status: resp.status }), 'err');
                    btn.disabled = false;
                    btn.textContent = origText;
                    return;
                }

                if (Array.isArray(data.local_dicts)) localDicts = new Set(data.local_dicts);
                if (typeof data.active_dict === 'string') activeDict = data.active_dict;
                setWarning(typeof data.dict_warning === 'string' ? data.dict_warning : '', { forceShow: true });
                const statusKey = data.merged ? 'hub.status_updated_activated' : 'hub.status_downloaded_activated';
                setStatus(t(statusKey, {
                    title: data.title || data.id,
                    entries: data.entries,
                    hotwords: data.hotwords,
                }), 'ok');

                if (typeof options.onDownloaded === 'function') {
                    options.onDownloaded(data);
                }
                await fetchSearch({ refresh: false, useCurrentFolder: true });
            } catch (err) {
                setStatus(t('hub.status_download_error', { error: err && err.message ? err.message : err }), 'err');
                btn.disabled = false;
                btn.textContent = origText;
            }
        }

        searchInput.addEventListener('input', () => {
            currentQuery = searchInput.value;
            renderBreadcrumbs();
            if (searchTimer) clearTimeout(searchTimer);
            searchTimer = setTimeout(() => {
                fetchSearch({ refresh: false, useCurrentFolder: true });
            }, 180);
        });
        searchInput.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && searchInput.value) {
                e.stopPropagation();
                searchInput.value = '';
                currentQuery = '';
                fetchSearch({ refresh: false, useCurrentFolder: true });
            }
        });
        refreshBtn.addEventListener('click', () => {
            fetchSearch({ refresh: true, useCurrentFolder: true });
        });

        renderBreadcrumbs();

        if (window.MynaReadI18n && window.MynaReadI18n.onChange) {
            window.MynaReadI18n.onChange(() => {
                applyStaticLabels();
                renderBreadcrumbs();
                if (initialized) renderList(lastItems);
            });
        }

        return {
            open() {
                fetchSearch({ refresh: false, useCurrentFolder: initialized });
            },
            refresh() {
                return fetchSearch({ refresh: true, useCurrentFolder: true });
            },
            setContext(ctx = {}) {
                let changed = false;
                if (Array.isArray(ctx.localDicts)) {
                    localDicts = new Set(ctx.localDicts);
                    changed = true;
                }
                if (typeof ctx.activeDict === 'string' && ctx.activeDict !== activeDict) {
                    activeDict = ctx.activeDict;
                    changed = true;
                }
                if (typeof ctx.dictWarning === 'string') {
                    setWarning(ctx.dictWarning);
                }
                if (typeof ctx.lastFolder === 'string' && ctx.lastFolder !== currentFolder && !currentQuery.trim()) {
                    currentFolder = ctx.lastFolder;
                    if (initialized) {
                        fetchSearch({ refresh: false, useCurrentFolder: true });
                        return;
                    }
                }
                if (changed && initialized) {
                    fetchSearch({ refresh: false, useCurrentFolder: true });
                }
            },
            focusSearch() {
                searchInput.focus();
            },
        };
    }

    window.MynaReadHub = { create: createHubBrowser };
})();
