import './brand.js';

const $ = (id) => document.getElementById(id);
const pedal = $('pedal');
const lenses = [...document.querySelectorAll('.rack div')];
const rates = [...document.querySelectorAll('[data-rate]')];
const policy = $('policy');
let data,
    rate = 26,
    round = null,
    last = -1;
const group = () => data[policy.value][rate];
const show = (n) => lenses.forEach((lamp, i) => lamp.classList.toggle('on', i < n));
function text(result) {
    if (result.status === 'early') return 'Early';
    if (result.status !== 'go') return 'Miss';
    return Math.round(result.ms).toLocaleString('en-US');
}
function median(rows) {
    const times = rows
        .filter((r) => r.status === 'go')
        .map((r) => r.ms)
        .sort((a, b) => a - b);
    if (!times.length) return '—';
    const m = Math.floor(times.length / 2);
    return text({ status: 'go', ms: (times[m] + times[times.length - 1 - m]) / 2 });
}
function label(s) {
    pedal.replaceChildren(document.createTextNode(s));
    const key = document.createElement('kbd');
    key.textContent = 'Space';
    pedal.append(key);
}
function breakdown(r) {
    const stages = $('stages');
    stages.replaceChildren();
    for (const [id, name] of [
        ['trio', 'Trio'],
        ['so', 'SGLang-Omni'],
    ]) {
        const run = r.trial[id];
        if (run.status !== 'go') continue;
        const line = document.createElement('div');
        line.className = 'splits';
        for (const value of [name, run.frame, run.queue, run.infer, run.ms]) {
            const cell = document.createElement('span');
            cell.textContent = typeof value === 'number' ? value.toFixed(1) : value;
            line.append(cell);
        }
        stages.append(line);
    }
    $('splitTrial').textContent = 'Trial ' + String(r.index + 1).padStart(2, '0');
    $('split').hidden = !stages.childElementCount;
}
function clear() {
    $('split').hidden = true;
    document.querySelectorAll('#table .active').forEach((c) => c.classList.remove('active'));
    for (const name of ['trio', 'so', 'you']) {
        $(name).textContent = '—';
        $(name).removeAttribute('data-wait');
        $(name + 'Info').textContent = name === 'you' ? 'This browser' : 'MOSS-VL · A100';
    }
}
function update() {
    if (!data) return;
    rates.forEach((b) => b.setAttribute('aria-pressed', String(Number(b.dataset.rate) === rate)));
    const { trials, control } = group();
    const table = $('table');
    table.replaceChildren();
    function row(cells) {
        const line = document.createElement('div');
        line.className = 'times';
        for (const value of cells) {
            const cell = document.createElement('span');
            cell.textContent = value;
            line.append(cell);
        }
        table.append(line);
    }
    row(['Trial · ms', ...trials.map((_, i) => String(i + 1).padStart(2, '0')), 'Median']);
    for (const [id, name] of [
        ['trio', 'Trio'],
        ['so', 'SGLang-Omni'],
    ]) {
        const runs = trials.map((t) => t[id]);
        row([name, ...runs.map(text), median(runs)]);
    }
    const controlText = (id) => (control[id].calls ? 'false start' : 'silent');
    $('method').textContent =
        (policy.value === 'latest'
            ? 'Latest frame skips stale images.'
            : 'Every frame waits for the previous decision, so delays can accumulate.') +
        ' Medians use valid starts only. Lights-on control — Trio ' +
        controlText('trio') +
        ', SGLang-Omni ' +
        controlText('so') +
        '.';
    $('prompt').textContent = 'Opening prompt · ' + data.prompt;
    clear();
    $('round').textContent = 'READY';
    $('note').textContent = 'Press when all five red lights go out.';
    label('Start race');
    pedal.disabled = false;
}
function lock(value) {
    policy.disabled = value;
    rates.forEach((b) => (b.disabled = value));
}
function reset(message) {
    round = null;
    lock(false);
    show(0);
    label('Race again');
    $('note').textContent = message;
}
function react(hit) {
    round.hit = hit;
    $('you').textContent = Number.isFinite(hit) ? Math.round(hit) : 'Miss';
    $('note').textContent = 'Replaying the remaining model time…';
    label('Show results');
}
function tick(r) {
    if (r !== round) return;
    const now = performance.now();
    if (r.start == null) r.start = now;
    const t = now - r.start;
    if (t < r.off) show(Math.min(5, 1 + Math.floor(t / 1000)));
    else if (r.blackout == null) {
        show(0);
        r.blackout = now;
    }
    if (r.blackout != null && now - r.blackout >= 2500 && r.hit == null) {
        react(Infinity);
    }
    if (r.hit != null) {
        // Do not cue the player with an engine reply while they can still react.
        let waiting = false;
        for (const id of ['trio', 'so']) {
            const result = r.trial[id];
            const due = result.status === 'go' ? result.ms : 0;
            if (!r.skip && now - r.blackout < due) {
                waiting = true;
                $(id).setAttribute('data-wait', '');
                $(id).textContent = Math.floor(now - r.blackout).toLocaleString('en-US') + '…';
                continue;
            }
            $(id).removeAttribute('data-wait');
            $(id).textContent = text(result);
            $(id + 'Info').textContent = result.processed + ' / ' + result.offered + ' frames total';
        }
        if (!waiting) {
            breakdown(r);
            for (const line of $('table').children) line.children[r.index + 1].classList.add('active');
            $('round').textContent = 'FINISH · ' + String(r.index + 1).padStart(2, '0');
            reset(
                Number.isFinite(r.hit)
                    ? 'Your reaction · ' + Math.round(r.hit) + ' ms'
                    : 'No reaction within 2.5 s',
            );
            return;
        }
    }
    requestAnimationFrame(() => tick(r));
}
function press() {
    if (!data || pedal.disabled) return;
    if (!round) {
        clear();
        const trials = group().trials;
        let index;
        do {
            index = Math.floor(Math.random() * trials.length);
        } while (index === last && trials.length > 1);
        last = index;
        const trial = trials[index];
        round = { trial, index, off: trial.blackout * 1000 };
        const active = round;
        lock(true);
        $('round').textContent = 'WATCH THE LIGHTS';
        $('note').textContent = 'Press as soon as all five go dark.';
        label('React');
        requestAnimationFrame(() => tick(active));
    } else if (round.blackout == null) {
        $('you').textContent = 'Early';
        $('round').textContent = 'FALSE START';
        reset('Too soon. Wait for all five lights to go out.');
    } else if (round.hit == null) {
        react(performance.now() - round.blackout);
    } else {
        round.skip = true;
    }
}
pedal.addEventListener('pointerdown', (e) => {
    if (e.isPrimary && e.button === 0) press();
});
pedal.addEventListener('click', (e) => {
    if (!e.detail) press();
});
document.addEventListener('keydown', (e) => {
    if (e.code !== 'Space' || (!round && (e.target === policy || e.target.tagName === 'SUMMARY'))) return;
    e.preventDefault();
    if (!e.repeat) press();
});
document.addEventListener('visibilitychange', () => {
    if (document.hidden && round) {
        clear();
        $('round').textContent = 'CANCELLED';
        reset('Race cancelled while the tab was hidden.');
    }
});
rates.forEach(
    (b) =>
        (b.onclick = () => {
            rate = Number(b.dataset.rate);
            update();
        }),
);
policy.onchange = () => {
    update();
    pedal.focus({ preventScroll: true });
};
try {
    data = await (await fetch('starts.json')).json();
    update();
} catch {
    $('note').textContent = 'Timing records unavailable. Reload this page.';
}
