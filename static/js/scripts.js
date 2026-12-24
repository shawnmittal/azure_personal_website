(() => {
    const workerUrl = new URL('llm-worker.js', document.currentScript.src);
    const root = document.documentElement;
    const transcript = document.getElementById('transcript');
    const input = document.getElementById('cmdInput');
    const acMenu = document.getElementById('acMenu');
    const themeMeta = document.querySelector('meta[name="theme-color"]');

    if (!transcript || !input || !acMenu) return;

    const initialHTML = transcript.innerHTML;
    const history = [];
    let historyIndex = -1;
    let acIndex = -1;

    function setTheme(mode) {
        const isLight = mode === 'light';
        root.classList.toggle('light', isLight);
        if (themeMeta) {
            themeMeta.setAttribute('content', isLight ? '#fdfdfe' : '#0e1015');
        }
        try {
            localStorage.setItem('shawnmittal-theme', isLight ? 'light' : 'dark');
        } catch (_) {
            // Ignore storage errors in restricted environments
        }
        return isLight ? 'light' : 'dark';
    }

    try {
        const saved = localStorage.getItem('shawnmittal-theme');
        if (saved === 'light' || saved === 'dark') {
            setTheme(saved);
        }
    } catch (_) {
        // Ignore storage errors
    }

    function escapeHtml(str) {
        return str
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;');
    }

    const commands = {
        '/ask': {
            desc: 'Ask a tiny AI running in your browser',
            run: () => {
                ask('');
                return null;
            },
        },
        '/help': {
            desc: 'List available commands',
            run: () =>
                '<p>Available commands: <strong>/ask</strong>, <strong>/about</strong>, <strong>/projects</strong>, <strong>/experience</strong>, <strong>/education</strong>, <strong>/offline</strong>, <strong>/contact</strong>, <strong>/theme</strong>, <strong>/clear</strong>, <strong>/reset</strong>.</p>' +
                '<p>Or just type a question to ask the in-browser AI (<strong>Esc</strong> stops an answer).</p>' +
                '<p>Tips: press <strong>/</strong> to focus the prompt, <strong>Tab</strong> to autocomplete, and <strong>↑/↓</strong> for history.</p>',
        },
        '/about': {
            desc: 'Short bio & focus areas',
            run: () =>
                '<p><strong>Staff AI SWE @ Google</strong> (Fairfax, VA). Building production AI/ML applications, distributed data systems, and MLOps tooling.</p>',
        },
        '/projects': {
            desc: 'Selected open-source repositories',
            run: () =>
                '<p>' +
                '<a href="https://github.com/shawnmittal/fieldkit" target="_blank" rel="noopener noreferrer">fieldkit ↗</a> (offline, run-in-place local LLM bundle) · ' +
                '<a href="https://github.com/shawnmittal/dib-watch" target="_blank" rel="noopener noreferrer">dib-watch ↗</a> (county-level defense supply-chain risk alerts) · ' +
                '<a href="https://github.com/shawnmittal/diarization" target="_blank" rel="noopener noreferrer">diarization ↗</a> (multi-user speaker diarization &amp; transcription).' +
                '</p>',
        },
        '/experience': {
            desc: 'Career timeline (2015–present)',
            run: () =>
                '<p><strong>Google</strong> (2024–Present) → <strong>Microsoft Federal</strong> (2021–2024) → <strong>Booz Allen Hamilton</strong> (2018–2021) → <strong>U.S. Air Force</strong> (2017–2018) → <strong>U.S. Navy NSWCCD</strong> (2015–2017).</p>',
        },
        '/education': {
            desc: 'Degrees & alma mater',
            run: () =>
                '<p><strong>Virginia Tech</strong> — M.S. Mechanical Engineering (2013–2015) · B.S. Mechanical Engineering (2009–2013).</p>',
        },
        '/offline': {
            desc: 'Life away from the keyboard',
            run: () =>
                '<p>Dad &amp; husband · Ultralight backpacker · Mediocre IDPA &amp; USPSA competitor.</p>',
        },
        '/contact': {
            desc: 'Email, GitHub & LinkedIn',
            run: () =>
                '<p>' +
                'Email: <a href="mailto:shawn@shawnmittal.com">shawn@shawnmittal.com</a> · ' +
                'GitHub: <a href="https://github.com/shawnmittal" target="_blank" rel="noopener noreferrer">github.com/shawnmittal</a> · ' +
                'LinkedIn: <a href="https://www.linkedin.com/in/shawnmittal/" target="_blank" rel="noopener noreferrer">linkedin.com/in/shawnmittal</a>' +
                '</p>',
        },
        '/theme': {
            desc: 'Toggle dark / light terminal theme',
            run: () => {
                const next = root.classList.contains('light') ? 'dark' : 'light';
                const applied = setTheme(next);
                return `<p>Switched theme to <strong>${applied}</strong>.</p>`;
            },
        },
        '/clear': {
            desc: 'Clear transcript output',
            run: () => {
                transcript.innerHTML = '';
                return null;
            },
        },
        '/reset': {
            desc: 'Restore default session view',
            run: () => {
                transcript.innerHTML = initialHTML;
                return null;
            },
        },
    };

    function appendTurn(cmd, bodyHtml) {
        const section = document.createElement('section');
        section.className = 'turn';
        section.innerHTML =
            `<div class="turn-cmd"><span class="prompt-glyph" aria-hidden="true">›</span><span class="cmd-text">${escapeHtml(cmd)}</span></div>` +
            `<div class="turn-out">${bodyHtml}</div>`;
        transcript.appendChild(section);
        section.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        return section.querySelector('.turn-out');
    }

    // --- In-browser AI (static/js/llm-worker.js) ---
    // Nothing is downloaded until the visitor presses the load button.
    const AI_DISCLAIMER =
        'Answers come from a tiny AI model running in your browser and may be wrong.';
    const ai = { state: 'idle', worker: null, out: null, status: null, pending: null, text: '' };

    function ask(question) {
        const label = question || '/ask';
        if (ai.state === 'ready') {
            if (question) sendQuestion(question, appendTurn(label, ''));
            else appendTurn(label, '<p>The model is loaded. Type a question and press Enter.</p>');
        } else if (ai.state === 'busy') {
            appendTurn(label, '<p>Still answering the last question. Press <strong>Esc</strong> to stop it.</p>');
        } else if (ai.state === 'loading') {
            const out = appendTurn(label, '<p class="ai-status">Model is still loading…</p>');
            ai.status = out.querySelector('.ai-status');
            if (question) ai.pending = { question, out };
        } else {
            offerModel(question, label);
        }
    }

    function offerModel(question, label) {
        const out = appendTurn(
            label,
            `<p>${AI_DISCLAIMER}</p>` +
                '<p class="ai-status"><button class="slash-chip" type="button">Load model (about 300 MB, cached after the first time)</button></p>'
        );
        const status = out.querySelector('.ai-status');
        const button = status.querySelector('button');
        button.addEventListener('click', () => {
            if (ai.state !== 'idle') {
                status.textContent = 'The model is already loading or loaded.';
                return;
            }
            ai.pending = question ? { question, out } : null;
            loadModel(status);
            input.focus();
        });
        button.focus();
    }

    function loadModel(status) {
        ai.state = 'loading';
        ai.status = status;
        status.textContent = 'Starting…';
        ai.worker = new Worker(workerUrl, { type: 'module' });
        ai.worker.addEventListener('message', ({ data }) => onWorkerMessage(data));
        ai.worker.addEventListener('error', () => failModel());
        ai.worker.postMessage({ type: 'load' });
    }

    function onWorkerMessage(msg) {
        if (msg.type === 'progress') {
            const pct = Math.min(100, Math.floor((msg.loaded / msg.total) * 100));
            const filled = Math.floor(pct / 5);
            ai.status.textContent =
                pct < 100 ? `[${'█'.repeat(filled)}${'░'.repeat(20 - filled)}] ${pct}%` : 'Warming up…';
        } else if (msg.type === 'ready') {
            ai.state = 'ready';
            ai.status.textContent = 'Model ready, running on your device.';
            const pending = ai.pending;
            ai.pending = null;
            if (pending) sendQuestion(pending.question, pending.out);
        } else if (msg.type === 'token') {
            ai.text += msg.text;
            ai.out.textContent = ai.text.trimStart();
            ai.out.scrollIntoView({ block: 'nearest' });
        } else if (msg.type === 'done') {
            if (!ai.text.trim()) ai.out.textContent = '(no answer)';
            ai.out.removeAttribute('aria-busy');
            ai.state = 'ready';
        } else if (msg.type === 'unsupported') {
            failModel('This needs a browser with WebGPU, such as a recent Chrome, Edge or Safari.');
        } else if (msg.type === 'error') {
            failModel();
        }
    }

    function sendQuestion(question, out) {
        ai.state = 'busy';
        ai.text = '';
        ai.out = document.createElement('p');
        ai.out.className = 'ai-answer';
        ai.out.setAttribute('aria-busy', 'true');
        ai.out.textContent = 'Thinking…';
        out.appendChild(ai.out);
        ai.worker.postMessage({ type: 'ask', question });
    }

    function failModel(reason = "The model couldn't run in this browser.") {
        const target = ai.state === 'busy' ? ai.out : ai.status;
        target.textContent = `${reason} The slash commands still work; try /help.`;
        target.removeAttribute('aria-busy');
        ai.worker.terminate();
        ai.worker = null;
        ai.pending = null;
        ai.state = 'idle';
    }

    function closeAutocomplete() {
        acMenu.classList.remove('open');
        acMenu.innerHTML = '';
        acIndex = -1;
    }

    function updateAutocomplete() {
        const val = input.value.trim().toLowerCase();
        if (!val.startsWith('/')) {
            closeAutocomplete();
            return;
        }
        const matches = Object.entries(commands).filter(([cmd]) => cmd.startsWith(val));
        if (!matches.length) {
            closeAutocomplete();
            return;
        }
        acIndex = 0;
        acMenu.innerHTML = matches
            .map(
                ([cmd, info], idx) =>
                    `<div class="ac-item${idx === 0 ? ' selected' : ''}" role="option" data-ac="${cmd}">` +
                    `<span class="ac-cmd">${cmd}</span>` +
                    `<span class="ac-desc">${info.desc}</span>` +
                    `</div>`
            )
            .join('');
        acMenu.classList.add('open');
        acMenu.querySelectorAll('.ac-item').forEach((el) => {
            el.addEventListener('click', () => execCommand(el.dataset.ac));
        });
    }

    function moveAcSelection(delta) {
        const items = acMenu.querySelectorAll('.ac-item');
        if (!items.length) return;
        acIndex = (acIndex + delta + items.length) % items.length;
        items.forEach((el, idx) => el.classList.toggle('selected', idx === acIndex));
    }

    function execCommand(raw) {
        const val = raw.trim();
        if (!val) return;
        const key = val.toLowerCase();
        closeAutocomplete();

        if (history[history.length - 1] !== val) {
            history.push(val);
        }
        historyIndex = history.length;

        if (commands[key]) {
            const html = commands[key].run();
            if (html !== null) appendTurn(val, html);
        } else if (key === 'help') {
            appendTurn(val, commands['/help'].run());
        } else if (key === 'clear') {
            commands['/clear'].run();
        } else if (key === 'whoami') {
            appendTurn(val, '<p><strong>shawnmittal</strong> — Staff AI SWE @ Google (Fairfax, VA)</p>');
        } else if (key === 'pwd') {
            appendTurn(val, '<p>/home/shawn/shawnmittal.com</p>');
        } else if (key === 'ls' || key === 'ls -la') {
            appendTurn(val, '<p>about.md &nbsp; projects/ &nbsp; experience.log &nbsp; contact.txt</p>');
        } else if (key === 'cat about.md') {
            appendTurn(val, commands['/about'].run());
        } else if (key === 'cat contact.txt') {
            appendTurn(val, commands['/contact'].run());
        } else if (key.startsWith('/ask ')) {
            ask(val.slice(5).trim());
        } else if (!key.startsWith('/')) {
            ask(val);
        } else {
            appendTurn(
                val,
                `<p>Unknown command <strong>${escapeHtml(val)}</strong>. Try <strong>/help</strong> to see available slash commands.</p>`
            );
        }

        input.value = '';
    }

    input.addEventListener('input', updateAutocomplete);

    input.addEventListener('keydown', (e) => {
        const acOpen = acMenu.classList.contains('open');

        if (e.key === 'Tab' && acOpen) {
            e.preventDefault();
            const selected = acMenu.querySelector('.ac-item.selected') || acMenu.querySelector('.ac-item');
            if (selected) {
                input.value = selected.dataset.ac;
                updateAutocomplete();
            }
            return;
        }

        if (e.key === 'ArrowDown') {
            if (acOpen) {
                e.preventDefault();
                moveAcSelection(1);
            } else if (history.length) {
                e.preventDefault();
                historyIndex = Math.min(history.length, historyIndex + 1);
                input.value = history[historyIndex] || '';
            }
            return;
        }

        if (e.key === 'ArrowUp') {
            if (acOpen) {
                e.preventDefault();
                moveAcSelection(-1);
            } else if (history.length) {
                e.preventDefault();
                historyIndex = Math.max(0, historyIndex - 1);
                input.value = history[historyIndex] || '';
            }
            return;
        }

        if (e.key === 'Enter') {
            e.preventDefault();
            if (acOpen) {
                const selected = acMenu.querySelector('.ac-item.selected');
                if (selected && input.value.trim().toLowerCase() !== selected.dataset.ac) {
                    execCommand(selected.dataset.ac);
                    return;
                }
            }
            execCommand(input.value);
            return;
        }

        if (e.key === 'Escape') {
            closeAutocomplete();
            if (ai.state === 'busy') ai.worker.postMessage({ type: 'stop' });
        }
    });

    document.addEventListener('keydown', (e) => {
        if (e.key === '/' && document.activeElement !== input && !e.metaKey && !e.ctrlKey && !e.altKey) {
            e.preventDefault();
            input.focus();
            input.value = '/';
            updateAutocomplete();
        }
    });

    document.querySelectorAll('.slash-chip').forEach((btn) => {
        btn.addEventListener('click', () => execCommand(btn.dataset.cmd));
    });

    const themeBtn = document.getElementById('themeBtn');
    const resetBtn = document.getElementById('resetBtn');
    if (themeBtn) themeBtn.addEventListener('click', () => execCommand('/theme'));
    if (resetBtn) resetBtn.addEventListener('click', () => execCommand('/reset'));
})();
