const $ = (id) => document.getElementById(id);
const names = { trio: 'Trio', so: 'SGLang-Omni', hf: 'OpenMOSS · HF' };
const fmt = (n) => (typeof n === 'number' ? n.toLocaleString('en-US', { maximumFractionDigits: 1 }) : n);
function median(values) {
    const sorted = values.toSorted((a, b) => a - b);
    const half = Math.floor(sorted.length / 2);
    return (sorted[half] + sorted[sorted.length - 1 - half]) / 2;
}
function times(group, id) {
    return group.trials
        .map((t) => t[id])
        .filter((r) => r.status === 'go')
        .map((r) => r.ms);
}
export function reference(data, rate) {
    const runs = times(data.latest[rate], 'trio');
    return runs.length ? median(runs) : '—';
}

function row(body, values) {
    const tr = body.insertRow();
    for (const value of values) tr.insertCell().textContent = fmt(value);
}
function stats(body, label, values) {
    const valid = values.filter(Number.isFinite);
    const n = valid.length;
    const summary = n
        ? [valid.reduce((a, b) => a + b, 0) / n, median(valid), Math.min(...valid)]
        : ['—', '—', '—'];
    row(body, [label, ...summary, n + '/' + values.length]);
}
function outcome(r) {
    if (!Number.isFinite(r.you) || !Number.isFinite(r.ai)) return '—';
    const gap = Number((r.you - r.ai).toFixed(1));
    return gap === 0 ? 'Tie' : (gap < 0 ? 'You' : r.live ? 'AI' : 'Ref') + ' · ' + Math.abs(gap);
}

const storage = 'triody.lights.v1';
function loadRounds() {
    try {
        const rows = JSON.parse(localStorage.getItem(storage) ?? '[]');
        return rows.filter(
            (r) =>
                r &&
                typeof r.live === 'boolean' &&
                [10, 26].includes(r.rate) &&
                typeof r.at === 'string' &&
                Number.isFinite(Date.parse(r.at)) &&
                [r.you, r.ai].every(
                    (x) => (Number.isFinite(x) && x >= 0) || ['Early', 'Miss', null].includes(x),
                ),
        );
    } catch {
        return [];
    }
}
const groupKey = (r) => (r.live ? 'live' : 'practice') + '-' + r.rate;
function groupOption(key) {
    const [mode, fps] = key.split('-');
    return new Option((mode === 'live' ? 'Live' : 'Practice') + ' · ' + fps + ' FPS', key);
}
export function raceLog(data, live) {
    let rounds = loadRounds();
    const filter = $('filter');
    function save() {
        try {
            localStorage.setItem(storage, JSON.stringify(rounds));
            $('saved').textContent = 'Saved on this device';
        } catch {
            $('saved').textContent = 'Session only · use Save CSV';
        }
    }
    function selected() {
        return rounds.filter((r) => groupKey(r) === filter.value);
    }
    function draw() {
        const current = selected();
        const summary = $('summary'),
            history = $('history');
        summary.replaceChildren();
        history.replaceChildren();
        const [mode, target] = filter.value.split('-');
        const practice = mode === 'practice';
        const opponents = practice
            ? data.latest[target].trials.map((t) => t.trio.ms)
            : current.map((r) => r.ai);
        stats(
            summary,
            'You',
            current.map((r) => r.you),
        );
        stats(summary, practice ? 'AI ref.' : 'MOSS-VL', opponents);
        $('opponent').textContent = practice ? 'AI ref.' : 'MOSS-VL';
        $('compare').textContent = practice
            ? 'AI stats use five recorded starts. Each round compares you with their median.'
            : 'Only valid times enter each average and median. Live times include the network.';
        for (let i = current.length - 1; i >= 0; --i) {
            const r = current[i];
            row(history, [String(i + 1).padStart(2, '0'), r.you, r.ai ?? '—', outcome(r)]);
        }
        history.closest('.scroll').scrollTop = 0;
        $('empty').hidden = !!current.length;
        $('countRaces').textContent = current.length + ' round' + (current.length === 1 ? '' : 's');
        $('clear').disabled = $('export').disabled = !current.length;
    }
    function select(rate) {
        const key = groupKey({ rate, live });
        const groups = new Set([key, ...rounds.map(groupKey)]);
        filter.replaceChildren(...Array.from(groups, groupOption));
        filter.value = key;
        draw();
    }
    filter.onchange = draw;
    $('clear').onclick = () => {
        if (!confirm('Clear ' + filter.selectedOptions[0].text + ' results on this device?')) return;
        rounds = rounds.filter((r) => groupKey(r) !== filter.value);
        save();
        draw();
    };
    $('export').onclick = () => {
        const lines = ['round,utc,mode,fps,you_ms,live_model_ms,reference_median_ms'];
        selected().forEach((r, i) =>
            lines.push(
                [
                    i + 1,
                    new Date(r.at).toISOString(),
                    r.live ? 'live' : 'practice',
                    r.rate,
                    r.you,
                    r.live ? r.ai : null,
                    r.live ? null : r.ai,
                ].join(','),
            ),
        );
        const a = document.createElement('a');
        a.href = URL.createObjectURL(new Blob([lines.join('\n') + '\n'], { type: 'text/csv' }));
        a.download = 'lights-' + filter.value + '.csv';
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    };
    return {
        select,
        record(rate, you, answer) {
            const ai = live ? answer : reference(data, rate);
            const ms = (value) => (Number.isFinite(value) ? Number(value.toFixed(3)) : value);
            rounds.push({ at: new Date().toISOString(), live, rate, you: ms(you), ai: ms(ai) });
            save();
            select(rate);
        },
    };
}

function element(tag, cls, text) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text != null) el.textContent = text;
    return el;
}
function bars(groups) {
    const max = Math.max(...groups.flatMap((g) => g.rows.map((r) => r.ms)));
    for (const g of groups) {
        const panel = element('div', 'bars');
        panel.append(element('h3', null, g.title));
        for (const r of g.rows) {
            const line = element('div', 'bar ' + r.id);
            line.append(
                element('span', null, names[r.id]),
                element('b', null, r.ms == null ? 'Miss' : fmt(r.ms) + ' ms'),
            );
            const track = element('div', 'track');
            const fill = element('div');
            fill.style.width = (max > 0 ? (100 * r.ms) / max : 0) + '%';
            track.append(fill);
            line.append(track);
            panel.append(line);
        }
        $('plot').append(panel);
    }
}
function sweep(points) {
    const fig = element('div', 'curve');
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 530 192');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Frame latency by input FPS, logarithmic scale');
    function draw(tag, attrs, label) {
        const node = document.createElementNS(svg.namespaceURI, tag);
        for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
        if (label) node.textContent = label;
        svg.append(node);
        return node;
    }
    const x = (n) => 50 + ((n - 1) / 29) * 462;
    const y = (ms) => 160 - 49 * Math.log10(ms / 10);
    for (const ms of [10, 100, 1000, 10000]) {
        draw('line', { x1: 50, x2: 512, y1: y(ms), y2: y(ms), stroke: 'var(--line)' });
        draw('text', { x: 40, y: y(ms) + 4, 'text-anchor': 'end' }, fmt(ms));
    }
    for (const fps of [1, 5, 10, 16, 20, 24, 30])
        draw('text', { x: x(fps), y: 184, 'text-anchor': 'middle' }, String(fps));
    const cursor = draw('line', { y1: 10, y2: 162, stroke: 'var(--dim)', 'stroke-dasharray': '3 3' });
    for (const id of ['trio', 'so']) {
        draw('polyline', {
            points: points.map((p) => x(p.fps) + ',' + y(p[id])).join(' '),
            fill: 'none',
            stroke: 'var(--' + id + ')',
            'stroke-width': 2.5,
        });
        for (const p of points)
            draw('circle', { cx: x(p.fps), cy: y(p[id]), r: 3, fill: 'var(--' + id + ')' });
    }
    const legend = element('div', 'legend');
    const picker = element('select');
    picker.ariaLabel = 'Inspect input rate';
    for (const p of points) picker.add(new Option(p.fps + ' FPS', p.fps));
    const trio = element('span', 'trio'),
        so = element('span', 'so');
    legend.append(picker, trio, so);
    function inspect(p) {
        cursor.setAttribute('x1', x(p.fps));
        cursor.setAttribute('x2', x(p.fps));
        picker.value = p.fps;
        trio.textContent = 'Trio ' + fmt(p.trio) + ' ms';
        so.textContent = 'SGLang-Omni ' + fmt(p.so) + ' ms';
    }
    picker.onchange = () => inspect(points[picker.selectedIndex]);
    svg.onpointermove = svg.onpointerdown = (e) => {
        const rect = svg.getBoundingClientRect();
        const pos = ((e.clientX - rect.left) / rect.width) * 530;
        inspect(points.reduce((a, b) => (Math.abs(pos - x(a.fps)) < Math.abs(pos - x(b.fps)) ? a : b)));
    };
    inspect(points.find((p) => p.fps === 26));
    fig.append(legend, svg);
    $('plot').append(fig);
}
export function benchmarks(data) {
    const buttons = [...document.querySelectorAll('[data-view]')];
    const policy = $('policy');
    function render(view) {
        buttons.forEach((b) => (b.ariaPressed = String(b.dataset.view === view)));
        policy.hidden = view !== 'lights';
        $('plot').replaceChildren();
        if (view === 'sweep') {
            sweep(data.p95);
            $('method').textContent =
                'P95 delay per frame in ms (log scale) by input FPS. Median of three 6.5 s runs. Every frame is processed, so delays include queueing.';
        } else if (view === 'frame') {
            bars([
                {
                    title: 'Mean time to process one frame',
                    rows: Object.entries(data.frameMs).map(([id, ms]) => ({ id, ms })),
                },
            ]);
            $('method').textContent =
                '40 measured updates per engine · 640 × 360. Same frames and output schedule. HF uses the official OpenMOSS Transformers implementation.';
        } else {
            const sets = data[policy.value];
            bars(
                [10, 26].map((fps) => {
                    const rows = Object.keys(names)
                        .filter((id) => id in sets[fps].control)
                        .map((id) => {
                            const values = times(sets[fps], id);
                            return { id, ms: values.length ? median(values) : null };
                        });
                    return { title: fps + ' FPS', rows };
                }),
            );
            const trials = sets[26].trials;
            const seen = (id) => trials.reduce((n, t) => n + t[id].processed, 0);
            const coverage = Object.keys(names)
                .filter((id) => id in trials[0])
                .map((id) => names[id] + ' ' + seen(id))
                .join(' · ');
            $('method').textContent =
                'Median from lights out to GO · five trials · lower is faster. ' +
                (policy.value === 'latest'
                    ? 'Frames read at 26 FPS out of ' +
                      trials.reduce((n, t) => n + t.trio.offered, 0) +
                      ' — ' +
                      coverage +
                      '.'
                    : 'Includes queueing. Each frame must finish before the next one is processed.');
        }
    }
    for (const b of buttons) b.onclick = () => render(b.dataset.view);
    policy.onchange = () => render('lights');
    render('lights');
}
