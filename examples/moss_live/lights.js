import './brand.js';

const $ = (id) => document.getElementById(id);
const pedal = $('pedal'),
    sound = $('sound');
const lenses = [...document.querySelectorAll('.rack div')];
const rates = [...document.querySelectorAll('[data-rate]')];
let data,
    endpoint,
    round,
    rate = 26;
let context, buffer, cue, decoding;
const sample = fetch('grid.wav')
    .then((r) => r.arrayBuffer())
    .catch(() => null);

async function enableAudio() {
    if (sound.ariaPressed !== 'true') return;
    try {
        context ??= new AudioContext();
        await context.resume();
        decoding ??= sample.then((bytes) => context.decodeAudioData(bytes));
        buffer = await decoding;
    } catch {
        sound.disabled = true;
        sound.ariaPressed = 'false';
        sound.querySelector('span').textContent = 'No sound';
    }
}
function lightUp(n) {
    lenses.forEach((lamp, i) => lamp.classList.toggle('on', i < n));
    if (!n || !buffer || sound.ariaPressed !== 'true') return;
    cue = context.createBufferSource();
    cue.buffer = buffer;
    cue.connect(context.destination);
    cue.start();
}
sound.onclick = () => {
    const on = sound.ariaPressed !== 'true';
    sound.ariaPressed = String(on);
    sound.querySelector('span').textContent = on ? 'Sound on' : 'Sound off';
    if (on) enableAudio();
    else cue?.stop();
    pedal.focus({ preventScroll: true });
};
function label(s) {
    pedal.firstChild.textContent = s + ' ';
}
function score(id, value) {
    $(id).classList.toggle('word', typeof value === 'string' && value !== '—');
    $(id).textContent = typeof value === 'number' ? Math.round(value) : value;
}
function median(group, id) {
    const values = group.trials
        .map((t) => t[id])
        .filter((r) => r.status === 'go')
        .map((r) => r.ms)
        .sort((a, b) => a - b);
    if (!values.length) return '—';
    return Math.round((values[Math.floor(values.length / 2)] + values[Math.ceil(values.length / 2) - 1]) / 2);
}
function benchmarks() {
    const table = document.createElement('table');
    const head = table.createTHead().insertRow();
    for (const name of ['Policy', 'FPS', 'Trio · ms', 'SGLang-Omni · ms']) {
        const cell = document.createElement('th');
        cell.textContent = name;
        head.append(cell);
    }
    const body = table.createTBody();
    for (const [policy, title] of [
        ['latest', 'Latest'],
        ['all', 'Every'],
    ]) {
        for (const fps of [10, 26]) {
            const group = data[policy][fps];
            const row = body.insertRow();
            for (const value of [title, fps, median(group, 'trio'), median(group, 'so')])
                row.insertCell().textContent = value;
        }
    }
    $('results').replaceChildren(table);
}
function ready() {
    score('you', '—');
    score('model', endpoint ? '—' : median(data.latest[rate], 'trio'));
    $('modelInfo').textContent = endpoint ? 'Trio Engine · Live' : 'Trio Engine · Median';
    $('mode').textContent = endpoint
        ? 'Live reaction includes video upload and the return trip to this browser.'
        : 'Practice mode. The model time is a five-run A100 reference. Only your input is timed here.';
    $('status').textContent = (endpoint ? 'Live input' : 'Reference') + ' · ' + rate + ' FPS · 320 × 192';
    $('round').textContent = 'READY';
    $('note').textContent = 'Press as soon as all five red lights go out.';
    label(endpoint ? 'Start race' : 'Start practice');
    pedal.disabled = false;
}
function lock(value) {
    for (const b of [...rates, $('bench')]) b.disabled = value;
}
function end(title, message) {
    const r = round;
    round = null;
    clearTimeout(r.timeout);
    r.socket?.close();
    lock(false);
    lightUp(0);
    $('round').textContent = title;
    $('note').textContent = message;
    label(endpoint ? 'Race again' : 'Try again');
}

// Prepare the six views once. Only JPEG pixels and media timestamps go to the model.
function view(count) {
    const canvas = document.createElement('canvas');
    canvas.width = 320;
    canvas.height = 192;
    const c = canvas.getContext('2d');
    c.fillStyle = '#16191c';
    c.fillRect(0, 0, 320, 192);
    for (let i = 0; i < 5; i++) {
        const x = 44 + i * 58;
        c.fillStyle = '#060708';
        c.beginPath();
        c.roundRect(x - 27, 55, 55, 83, 6);
        c.fill();
        c.fillStyle = i < count ? '#ff1910' : '#373b40';
        c.beginPath();
        c.arc(x, 96, 23.5, 0, Math.PI * 2);
        c.fill();
    }
    return new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.95));
}
const views = Promise.all(Array.from({ length: 6 }, (_, i) => view(i)));
function send(r, t) {
    const index = Math.floor((t * rate) / 1000);
    if (index === r.last || r.socket.bufferedAmount > 32768) return;
    r.last = index;
    if (!r.lit && r.firstDark == null) r.firstDark = r.count;
    const header = new DataView(new ArrayBuffer(12));
    header.setUint32(0, r.count++);
    header.setFloat64(4, t / 1000);
    r.socket.send(new Blob([header, r.images[r.lit]]));
}
function connect(r) {
    const ws = (r.socket = new WebSocket(endpoint));
    r.timeout = setTimeout(() => {
        if (round === r) end('OFFLINE', 'Connection timed out. Try again.');
    }, 10000);
    ws.onopen = () => ws.send(JSON.stringify({ type: 'start', lights: true, text: data.prompt }));
    ws.onmessage = ({ data: message }) => {
        if (round !== r) return;
        const item = JSON.parse(message);
        if (item.type === 'error') return end('OFFLINE', item.text);
        if (item.type === 'start') {
            clearTimeout(r.timeout);
            begin(r);
        }
        if (item.type === 'frame') r.processed++;
        if (item.type === 'reply' && r.answer == null && /\bgo\b/i.test(item.text)) {
            // Judge the image that elicited GO, even if its reply arrived after lights out.
            r.answer =
                r.firstDark == null || item.frame == null || item.frame < r.firstDark
                    ? 'Early'
                    : performance.now() - r.blackout;
        }
    };
    ws.onclose = () => {
        if (round === r) end('OFFLINE', 'Model disconnected. Try again.');
    };
}
function begin(r) {
    // Draw a fresh hold on every start, independent of all recorded runs.
    const hold = 400 + (crypto.getRandomValues(new Uint32Array(1))[0] / 2 ** 32) * 2600;
    r.off = (lenses.length - 1) * 1000 + hold;
    $('round').textContent = 'WATCH THE LIGHTS';
    $('note').textContent = 'Press when all five go dark.';
    label('React');
    requestAnimationFrame(() => tick(r));
}
function tick(r) {
    if (r !== round) return;
    const now = performance.now();
    r.start ??= now;
    const t = now - r.start;
    const lit = t < r.off ? Math.min(5, 1 + Math.floor(t / 1000)) : 0;
    if (lit !== r.lit) {
        r.lit = lit;
        lightUp(lit);
        if (!lit) r.blackout = now;
    }
    const elapsed = r.blackout == null ? 0 : now - r.blackout;
    if (r.socket?.readyState === WebSocket.OPEN && r.answer == null && elapsed < 1000) send(r, t);
    if (elapsed >= 2500 && r.hit == null) {
        r.hit = 'Miss';
        label('Cancel');
        $('note').textContent = 'Waiting for MOSS-VL…';
    }
    if (r.hit != null) {
        score('you', r.hit);
        if (!r.socket || r.answer != null || elapsed >= 3500) {
            if (r.socket) {
                score('model', r.answer ?? 'Miss');
                $('status').textContent = r.processed + ' frames processed · ' + rate + ' FPS target';
            }
            return end(
                'FINISH',
                r.hit === 'Miss'
                    ? 'No reaction within 2.5 s'
                    : 'Your reaction · ' + Math.round(r.hit) + ' ms',
            );
        }
    }
    requestAnimationFrame(() => tick(r));
}
async function press() {
    if (pedal.disabled || $('stats').open) return;
    if (!round) {
        ready();
        lock(true);
        const r = (round = { last: -1, count: 0, processed: 0 });
        $('round').textContent = 'GET READY';
        $('note').textContent = endpoint ? 'Connecting to MOSS-VL…' : 'Get ready…';
        label('Cancel');
        await enableAudio();
        r.images = await views;
        if (round !== r) return;
        if (endpoint) connect(r);
        else begin(r);
    } else if (round.start == null) {
        end('CANCELLED', 'Press to start a new round.');
    } else if (round.blackout == null) {
        score('you', 'Early');
        end('FALSE START', 'Too soon. Wait for all five lights to go out.');
    } else if (round.hit == null) {
        round.hit = performance.now() - round.blackout;
        $('note').textContent = 'Waiting for MOSS-VL…';
        label('Cancel');
    } else end('CANCELLED', 'Round stopped.');
}
pedal.addEventListener('pointerdown', (e) => {
    if (e.isPrimary && e.button === 0) press();
});
pedal.addEventListener('click', (e) => {
    if (!e.detail) press();
});
document.addEventListener('keydown', (e) => {
    if (e.code !== 'Space' || $('stats').open || (e.target !== pedal && e.target.tagName === 'BUTTON'))
        return;
    e.preventDefault();
    if (!e.repeat) press();
});
document.addEventListener('visibilitychange', () => {
    if (document.hidden && round) end('CANCELLED', 'Round cancelled while the tab was hidden.');
});
for (const b of rates)
    b.onclick = () => {
        rate = Number(b.dataset.rate);
        rates.forEach((x) => (x.ariaPressed = String(x === b)));
        ready();
        pedal.focus({ preventScroll: true });
    };
$('bench').onclick = () => $('stats').showModal();
$('close').onclick = () => $('stats').close();
$('stats').onclose = () => pedal.focus({ preventScroll: true });
try {
    data = await (await fetch('starts.json')).json();
    const config =
        location.protocol === 'file:'
            ? null
            : await fetch('/config')
                  .then((r) => (r.ok ? r.json() : null))
                  .catch(() => null);
    if (config?.model || config?.port) {
        endpoint = new URL('/live', location.href);
        endpoint.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
        if (config.port) endpoint.port = config.port;
    }
    benchmarks();
    ready();
} catch {
    $('note').textContent = 'Failed to load the race. Reload this page.';
}
