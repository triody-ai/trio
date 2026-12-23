import { loadReplay, attachDay, listener, lastTurn } from './replay.mjs';
import { Town, jobs, traits, DAY as previewLength, NIGHT, REVEAL, DAYS } from './world.mjs';
import { art, draw, place, W, H } from './town.mjs';

const $ = (id) => document.getElementById(id);
const scene = $('scene'),
    ctx = scene.getContext('2d'),
    map = art();
const icons = {
    eye: '<path fill="#a02943" d="M0 7h2V5h2V3h8v2h2v2h2v3h-2v2h-2v2H4v-2H2v-2H0z"/><path fill="#ff5d50" d="M0 7h2V5h2V3h8v2h2v2h2v2h-2v2h-2v2H4v-2H2V9H0z"/><path fill="#ffdb96" d="M2 7h2V5h8v2h2v2h-2v2H4V9H2z"/><path fill="#36172c" d="M6 4h4v2h1v4h-1v2H6v-2H5V6h1z"/><path fill="#fffdec" d="M6 6h2v2H6z"/>',
    sun: '<path fill="#ffac3a" d="M7 0h2v3H7zM7 13h2v3H7zM0 7h3v2H0zM13 7h3v2h-3zM2 2h2v2H2zM12 2h2v2h-2zM2 12h2v2H2zM12 12h2v2h-2zM4 6h2V4h4v2h2v4h-2v2H6v-2H4z"/><path fill="#ffea69" d="M4 6h2V4h4v2h1v3H9v2H6v-1H4z"/>',
    moon: '<path fill="#c8eaff" d="M7 1h2v2H7v5h2v2h5v2h-2v2H5v-2H3v-2H2V5h2V3h3zM12 3h2v2h-2z"/>',
    play: 'M4 2h2v1h2v1h2v2h2v1h2v2h-2v1h-2v2H8v1H6v1H4z',
    pause: 'M3 2h4v12H3zM9 2h4v12H9z',
    skip: 'M2 3h2v1h2v2h2v1h2v2H8v1H6v2H4v1H2zM11 3h3v10h-3z',
    plus: 'M7 2h2v5h5v2H9v5H7V9H2V7h5z',
    minus: 'M2 7h12v2H2z',
    focus: 'M2 3h5V1h2v2h5v4h2v2h-2v4H9v2H7v-2H2V9H0V7h2zM4 5v6h8V5zM7 7h2v2H7z',
    full: 'M2 2h5v2H4v3H2zM9 2h5v5h-2V4H9zM2 9h2v3h3v2H2zM12 9h2v5H9v-2h3z',
    lens: 'M1 5h2V3h10v2h2v6h-2v2H3v-2H1zM3 5v6h10V5zM6 6h4v4H6z',
    reset: 'M1 2h2v2h2V2h7v2h2v2h1v5h-2v2h-2v1H5v-2H3v-2h3v2h5v-2h2V6h-2V4H6v2h2v2H1z',
    x: 'M2 2h2v2h2v2h4V4h2V2h2v2h-2v2h-2v4h2v2h2v2h-2v-2h-2v-2H6v2H4v2H2v-2h2v-2h2V6H4V4H2z',
    help: 'M5 1h6v1h2v5h-2v2H9v1H7V7h2V6h2V3H5v3H3V2h2zM7 12h2v2H7z',
};
const icon = (k) =>
    '<svg aria-hidden="true" viewBox="0 0 16 16">' +
    (icons[k][0] === 'M' ? '<path fill="currentColor" fill-rule="evenodd" d="' + icons[k] + '"/>' : icons[k]) +
    '</svg>';
document.querySelectorAll('[data-icon]').forEach((el) => (el.innerHTML = icon(el.dataset.icon)));

const copy = {
    lens: 'Truth view',
    guide: 'Field guide',
    reset: 'New world',
    full: 'Full screen',
    plus: 'Zoom in',
    minus: 'Zoom out',
    home: 'Find Nova',
    results: 'Belief history',
    play: 'Play / pause · Space',
    speed: 'Change speed',
    skip: 'Next phase · N',
    talk: 'Dialogue',
    memories: 'Memories',
    partner: 'Meet partner',
    close: 'Stop following',
    dismiss: 'Close',
};
const recording = await loadReplay(new URLSearchParams(location.search).get('recording')).catch((error) => {
    $('night').hidden = false;
    $('night').textContent = error.message;
    throw error;
});
const DAY = recording?.seconds ?? previewLength;
const CYCLE = DAY + NIGHT + REVEAL;
let audioError = '';
const listen = recording
    ? listener((message) => {
          audioError = message;
          lastUI = '';
      })
    : null;
const mode = recording ? 'HARU REPLAY' : 'LOCAL PREVIEW';
$('mode').textContent = mode;
let town = new Town(recording?.seed),
    time = 0,
    speed = 1,
    running = false,
    finished = false,
    started = false;
let selected = null,
    hover = null,
    lens = false,
    tab = 'talk',
    wallTime = 0,
    lastFrame = 0,
    lastUI = '';
const pad = (n, w = 2) => String(n).padStart(w, '0');
const clamp = (v, low, high) => Math.min(high, Math.max(low, v));
const nameTag = (p) => p.name.split(' ')[0] + ' #' + pad(p.id, 3);
const phase = () => (time < DAY ? 'day' : time < DAY + NIGHT ? 'night' : 'reveal');
const focused = () => (selected || town.people[0]).pair;
const lineNo = () =>
    recording ? lastTurn(focused(), time) : time < (town.day === 1 ? 2.8 : 5) ? 0 : time < 8 ? 1 : 2;
const opening = () => town.day === 1 && time < 2.7 && !selected && !lens && !exploring;
const changing = () => town.day > 1 && time < 4 && !lens && (!exploring || !!selected);
let exploring = false;
const speaking = (p) => {
    if (!recording) return lineNo() === 1 ? p.pair.b === p : p.pair.a === p;
    const turn = p.pair.turns[lastTurn(p.pair, time)];
    return turn && time - turn[0] / 7.5 < 2 && turn[1] === Number(p.pair.b === p);
};
function syncAudio() {
    if (!recording) return;
    const pair = focused();
    const playing = running && time < DAY && !document.hidden && !$('dialog').open && !lens;
    listen(pair.clip, time, speed, playing);
}
document.addEventListener('visibilitychange', syncAudio);
const changed = (p) => p.history.filter((m) => m.before !== m.awake).length;
const reduced = matchMedia('(prefers-reduced-motion:reduce)').matches;

const camera = { x: W / 2, y: H / 2, zoom: 2 },
    target = { ...camera };
const mobile = () => innerWidth <= 720;
const fit = () => Math.max(0.12, Math.min((innerWidth - 40) / W, (innerHeight - (mobile() ? 240 : 170)) / H));
const minZoom = () => (lens ? fit() : Math.max(innerWidth / W, innerHeight / H));
const normalZoom = () =>
    Math.max(minZoom(), Math.min(4, Math.max(1.55, Math.min(innerWidth / 535, innerHeight / 327))));
function constrain(v) {
    v.zoom = clamp(v.zoom, minZoom(), Math.max(6, minZoom()));
    const dx = innerWidth / v.zoom / 2,
        dy = innerHeight / v.zoom / 2;
    v.x = dx > W / 2 ? W / 2 : clamp(v.x, dx, W - dx);
    v.y = dy > H / 2 ? H / 2 : clamp(v.y, dy, H - dy);
}
function home() {
    if (opening()) {
        const [x, y] = map.spots[0];
        target.zoom = clamp(innerHeight / 183, 2.4, mobile() ? 3.5 : 5);
        target.x = x;
        target.y = y - (innerHeight * 0.18) / target.zoom;
        constrain(target);
        return;
    }
    target.zoom = normalZoom();
    target.x = W / 2;
    target.y = H / 2 - (mobile() ? 5 : 31);
    constrain(target);
}
home();
Object.assign(camera, target);
for (const button of document.querySelectorAll('[data-action]')) {
    const title = copy[button.dataset.action];
    if (title) {
        button.title = title;
        button.setAttribute('aria-label', title);
    }
}

function viewPerson(p) {
    if (p && lens) setLens(false);
    if (p) exploring = false;
    selected = p;
    hover = null;
    tab = 'talk';
    $('inspect').hidden = !p;
    if (p) {
        target.zoom = Math.max(normalZoom(), mobile() ? 3 : 3.7);
        follow();
        $('avatar').replaceChildren(map.actors[p.id]);
        if (recording && time < DAY) {
            running = started = true;
            syncAudio();
        }
    }
    lastUI = '';
}
function follow() {
    if (!selected) return;
    target.x = selected.pair.a.x + 13 + (mobile() ? 0 : 176 / target.zoom);
    target.y = selected.y - 12 + (mobile() ? (innerHeight * 0.14) / target.zoom : 0);
    constrain(target);
}
function setLens(on) {
    exploring = false;
    lens = on;
    document.body.classList.toggle('truth', on);
    $('lens').setAttribute('aria-pressed', String(on));
    viewPerson(null);
    home();
    if (on) {
        target.zoom = minZoom();
        target.y = H / 2;
        constrain(target);
    }
}

function story() {
    if (!selected) return;
    const p = selected,
        { a, b, lines } = p.pair;
    $('identity').textContent = '#' + pad(p.id, 3) + (p.id === 0 ? ' · ORIGIN' : '');
    $('who').textContent = p.name;
    $('details').textContent = jobs[p.job] + ' · ' + traits[p.trait];
    $('belief').className = p.awake ? 'red' : '';
    $('belief').innerHTML =
        icon(p.awake ? 'eye' : 'lens') +
        (p.awake ? 'Simulation' : 'Reality') +
        (p.id ? ' · ' + changed(p) + (changed(p) === 1 ? ' flip' : ' flips') : ' · Fixed');
    const dialogue = tab === 'talk';
    document
        .querySelectorAll('.tabs button')
        .forEach((el) => el.classList.toggle('current', el.dataset.action === tab));
    const log = $('story');
    const other = p === a ? b : a;
    $('listenAgain').hidden = !recording;
    $('partner').textContent = 'Follow ' + other.name + ' →';
    const entry = (name, msg) => {
        const text = document.createElement('span');
        text.textContent = msg;
        return '<p><b>' + name + '</b><br>' + text.innerHTML + '</p>';
    };
    const key = [p.id, p.history.length, tab, dialogue ? lineNo() : 0, town.day].join();
    if (log.dataset.key === key) return;
    const html = dialogue
        ? recording
            ? p.pair.turns
                  .slice(0, lineNo() + 1)
                  .map(([, side, text]) => entry((side ? b : a).name, text))
                  .join('') || '<p>Listening…</p>'
            : lines
                  .slice(0, lineNo() + 1)
                  .map((line, i) => entry((i === 1 ? b : a).name, line))
                  .join('')
        : [...p.history]
              .reverse()
              .map(
                  (m) =>
                      '<details><summary>Day ' +
                      m.day +
                      ' · ' +
                      town.people[m.other].name +
                      (m.awake !== m.before ? ' ✦' : '') +
                      '</summary>' +
                      entry(m.awake ? 'Simulation' : 'Reality', m.reason) +
                      (recording
                          ? m.turns
                                .map(([, side, text]) =>
                                    entry((m.first === (side === 0) ? p : town.people[m.other]).name, text)
                                )
                                .join('')
                          : m.lines
                                .map((line, i) =>
                                    entry((m.first === (i !== 1) ? p : town.people[m.other]).name, line)
                                )
                                .join('')) +
                      '</details>'
              )
              .join('') || '<p>Memories form after nightfall.' + '</p>';
    log.innerHTML = html;
    log.dataset.key = key;
    log.scrollTop = dialogue ? log.scrollHeight : 0;
}

function advance(to) {
    if (finished) return;
    const wasOpening = opening();
    time = to;
    if (wasOpening && !opening()) home();
    if (time >= DAY + NIGHT && town.rounds.length < town.day) {
        town.resolve(recording?.days[town.day - 1]);
        if (town.count > 128 && !selected) setLens(true);
    }
    if (time >= CYCLE) {
        if (town.count > 128 || town.day === (recording?.days.length ?? DAYS)) {
            time = CYCLE;
            finished = true;
            running = false;
            panel('results');
        } else {
            time -= CYCLE;
            town.nextDay();
            attachDay(town, recording);
        }
    }
    place(map, town, time, !reduced && !finished, CYCLE);
    if (selected) follow();
}
function start(seed) {
    town = new Town(recording?.seed ?? seed);
    attachDay(town, recording);
    $('story').dataset.key = '';
    started = running = finished = false;
    speed = 1;
    setLens(false);
    advance(0);
    lastUI = '';
}
function play() {
    if (finished) return panel('results');
    started = true;
    running = !running;
    syncAudio();
    lastUI = '';
}
function skip() {
    if (finished) return panel('results');
    started = true;
    advance(time < DAY ? DAY : time < DAY + NIGHT ? DAY + NIGHT : CYCLE);
}
function panel(kind) {
    const box = $('dialog');
    let html = '<small>TRIO / ' + mode + '</small>';
    if (kind === 'guide') {
        html +=
            '<h2>One against 255' +
            '</h2><p>Nova believes this world is a simulation. She never changes her mind. Can she convince a majority of the town in 30 days?' +
            '</p><p>By day, residents meet in 128 pairs with a new partner every day. Click anyone to follow their dialogue. At night, beliefs can shift either way. A red eye means awake.' +
            '</p><p>Drag to explore. Scroll to zoom. Space pauses, N skips a phase and V shows today’s pairs. Red trails trace awakenings, blue trails trace reversals. Open the counter for results.' +
            '</p><p class="mute">' +
            (recording
                ? 'Recorded Haru-4B conversations. Click a resident to hear that pair. Text comes from Haru tokens and may differ from speech. DeepSeek Flash evaluated the nightly changes.'
                : 'Offline preview with scripted lines and weighted random changes favoring awakening. No live AI, audio or API calls.') +
            '</p>';
    } else if (kind === 'reset') {
        html += recording
            ? '<h2>Replay?</h2><p>Return to the first morning.</p>'
            : '<h2>A new timeline?</h2><p>Return to day one with new pairings. This clears all memories.</p>';
    } else {
        const count = town.count,
            diff = town.rounds.at(-1);
        html +=
            '<h2>' +
            (finished
                ? count > 128
                    ? 'The town awoke'
                    : recording
                      ? 'End of recording'
                      : 'Reality held'
                : copy.results) +
            '</h2><p>' +
            'Day ' +
            town.day +
            ' · <b class="red">' +
            count +
            ' / 256</b> · ' +
            (count / 2.56).toFixed(1) +
            '%</p><div id="chart">' +
            [1, ...town.rounds.map((r) => r.count)]
                .map((v, i) => '<span title="' + i + ' · ' + v + '" style="height:' + v / 2.56 + '%"></span>')
                .join('') +
            '</div>' +
            (diff ? '<p>+' + diff.gained + ' awakened  −' + diff.lost + ' reverted</p>' : '') +
            '<p>Goal · 129 awake by night 30' +
            '</p><p class="mute">' +
            (recording
                ? 'Haru-4B replay · DeepSeek Flash verdicts.</p>'
                : 'Scripted local simulation. Belief changes are weighted toward awakening.</p>');
    }
    const reset = kind === 'reset' || (kind === 'results' && finished);
    $('content').innerHTML =
        html +
        '<button class="gold" data-action="' +
        (reset ? 'new' : 'dismiss') +
        '">' +
        (reset ? (recording ? 'Replay' : copy.reset) : 'Back to town') +
        '</button>';
    box.showModal();
}

const actions = {
    guide: () => panel('guide'),
    reset: () => panel('reset'),
    results: () => panel('results'),
    new: () => {
        $('dialog').close();
        start(Math.floor(Math.random() * 4294967296));
    },
    dismiss: () => $('dialog').close(),
    full: async () => {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await document.documentElement.requestFullscreen();
    },
    home: () => setLens(false),
    plus: () => zoom(1.35),
    minus: () => zoom(1 / 1.35),
    lens: () => setLens(!lens),
    close: () => {
        exploring = false;
        viewPerson(null);
        home();
    },
    replayPair: () => {
        // Rebuild the morning snapshot, even after the night's verdict.
        const day = town.day;
        const id = selected.id;
        town = new Town(recording.seed);
        for (let d = 1; d < day; d++) {
            attachDay(town, recording);
            town.resolve(recording.days[d - 1]);
            town.nextDay();
        }
        attachDay(town, recording);
        time = 0;
        speed = 1;
        finished = false;
        place(map, town, time, false, CYCLE);
        viewPerson(town.people[id]);
    },
    partner: () => viewPerson(selected === selected.pair.a ? selected.pair.b : selected.pair.a),
    talk: () => {
        tab = 'talk';
        lastUI = '';
    },
    memories: () => {
        tab = 'memories';
        lastUI = '';
    },
    speed: () => {
        speed = speed === (recording ? 2 : 8) ? 1 : speed * 2;
        lastUI = '';
    },
    play,
    skip,
};
document.addEventListener('click', (e) => {
    const action = e.target.closest('button')?.dataset.action;
    if (action) actions[action]();
});
document.addEventListener('keydown', (e) => {
    if ($('dialog').open || e.altKey || e.metaKey || e.ctrlKey) return;
    const action = { ' ': 'play', v: 'lens', n: 'skip', '+': 'plus', '=': 'plus', '-': 'minus', escape: 'home' }[
        e.key.toLowerCase()
    ];
    if (!action) return;
    e.preventDefault();
    if (!e.repeat) actions[action]();
});
$('quote').onclick = () =>
    viewPerson(focused()[(recording ? focused().turns[lineNo()]?.[1] === 1 : lineNo() === 1) ? 'b' : 'a']);

function zoom(factor, px = innerWidth / 2, py = innerHeight / 2) {
    exploring = true;
    const old = target.zoom;
    target.zoom *= factor;
    constrain(target);
    target.x += (px - innerWidth / 2) * (1 / old - 1 / target.zoom);
    target.y += (py - innerHeight / 2) * (1 / old - 1 / target.zoom);
    constrain(target);
}
function hit(x, y) {
    let found,
        min = Infinity;
    for (const p of town.people) {
        const d = Math.hypot(screenX(p) - x, (screenY(p) - 12 * camera.zoom - y) * 0.8);
        if (d < min && d < Math.max(13, 13 * camera.zoom)) {
            found = p;
            min = d;
        }
    }
    return found;
}
const screenX = (p) => (p.x - camera.x) * camera.zoom + innerWidth / 2;
const screenY = (p) => (p.y - camera.y) * camera.zoom + innerHeight / 2;
let drag;
scene.onwheel = (e) => {
    e.preventDefault();
    zoom(Math.exp(-e.deltaY * 0.002), e.clientX, e.clientY);
};
scene.onpointerdown = (e) => {
    scene.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, a: camera.x, b: camera.y, moved: false };
};
scene.onpointermove = (e) => {
    if (!drag) {
        hover = hit(e.clientX, e.clientY);
        scene.style.cursor = hover ? 'pointer' : 'grab';
        return;
    }
    const dx = e.clientX - drag.x,
        dy = e.clientY - drag.y;
    if (Math.hypot(dx, dy) > 4) drag.moved = true;
    if (!drag.moved) return;
    exploring = true;
    if (selected) viewPerson(null);
    hover = null;
    scene.style.cursor = 'grabbing';
    target.x = drag.a - dx / camera.zoom;
    target.y = drag.b - dy / camera.zoom;
    constrain(target);
    Object.assign(camera, target);
};
scene.onpointerleave = () => (hover = null);
scene.onpointercancel = () => (drag = null);
scene.onpointerup = (e) => {
    if (drag && !drag.moved) {
        const person = hit(e.clientX, e.clientY);
        if (!person && selected) exploring = true;
        viewPerson(person);
    }
    drag = null;
    scene.style.cursor = 'grab';
};
window.addEventListener('resize', () => {
    if (lens) setLens(true);
    else if (selected) follow();
    else home();
});

const clockMinutes = () =>
    Math.floor((time < DAY ? 480 + (time / DAY) * 600 : 1080 + ((time - DAY) / (CYCLE - DAY)) * 840) % 1440);
function updateUI() {
    const state = phase(),
        day = state === 'day',
        key = [state, town.day, lineNo(), running, started, speed, finished, opening(), changing()].join();
    const minutes = clockMinutes();
    const clock = pad(Math.floor(minutes / 60)) + ':' + pad(minutes % 60);
    if ($('hour').textContent !== clock) $('hour').textContent = clock;
    $('track').firstChild.style.width = (day ? time / DAY : (time - DAY) / (CYCLE - DAY)) * 100 + '%';
    if (lastUI === key) return;
    lastUI = key;
    $('opening').hidden = !opening();
    document.body.classList.toggle('intro', opening());
    $('change').hidden = !changing();
    if (changing()) {
        const focus = selected || town.people[0];
        const today = focus.pair.a === focus ? focus.pair.b : focus.pair.a;
        const yesterday = town.people[focus.history.at(-1).other];
        $('change').innerHTML =
            '<small>' +
            focus.name +
            ' · New partner</small>' +
            '<span>' +
            nameTag(yesterday) +
            '</span> → <b>' +
            nameTag(today) +
            '</b>';
    }
    $('audioStatus').hidden = !recording || lens || !day || (!!selected && !audioError);
    if (recording) {
        const { a, b } = focused();
        $('audioStatus').textContent =
            audioError ||
            (running ? 'Listening to ' : 'Play to hear ') +
                a.name.split(' ')[0] +
                ' + ' +
                b.name.split(' ')[0] +
                ' · Click a pair to switch';
    }
    $('date').textContent = (day ? 'Day ' : 'Night ') + pad(town.day);
    $('celestial').innerHTML = icon(day ? 'sun' : 'moon');
    $('play').innerHTML =
        icon(running ? 'pause' : 'play') +
        (finished ? 'Results' : running ? 'Pause' : started ? 'Resume' : 'Start day');
    $('speed').textContent = speed + '×';
    $('count').textContent = town.count;
    $('bar').firstChild.style.width = town.count / 2.56 + '%';
    $('night').hidden = day;
    if (!day) {
        const result = town.rounds.at(-1);
        $('night').innerHTML =
            state === 'night'
                ? recording
                    ? 'Nightfall · DeepSeek Flash'
                    : 'Nightfall · Reflecting…'
                : 'Night report<small>+' + result.gained + ' awake  −' + result.lost + ' reverted</small>';
    }
    story();
}

function bubble() {
    const pair = (selected || town.people[0]).pair;
    const turn = pair.turns?.[lineNo()];
    const p = pair[(recording ? turn?.[1] === 1 : lineNo() === 1) ? 'b' : 'a'];
    const box = $('quote'),
        x = screenX(p),
        y = screenY(p) - camera.zoom * 38 - 9;
    box.hidden =
        (recording && (!turn || time - turn[0] / 7.5 > 3)) ||
        lens ||
        phase() !== 'day' ||
        (!selected && camera.zoom < 1.4) ||
        x < 55 ||
        x > innerWidth - 110 ||
        y < 150;
    if (!box.hidden) {
        const tail = Math.min(x - 12, opening() ? 95 : mobile() ? 80 : 60);
        box.style.setProperty('--tail', tail + 'px');
        box.style.left = x + 'px';
        box.style.top = y + 'px';
        const line = recording ? turn[2] : p.pair.lines[lineNo()];
        const text = line.length > 90 ? line.slice(0, 87).trimEnd() + '…' : line;
        if (box.textContent !== text) box.textContent = text;
    }
    for (const [id, actor] of [
        ['leftName', pair.a],
        ['rightName', pair.b],
    ]) {
        const tag = $(id);
        const pos = screenX(actor) + (actor === pair.a ? -1 : 1) * Math.max(0, 48 - camera.zoom * 13);
        tag.hidden =
            lens || camera.zoom < 1.35 || pos < 40 || pos > innerWidth - 40 || screenY(actor) > innerHeight - 100;
        if (!tag.hidden) {
            tag.style.left = pos + 'px';
            tag.style.top = screenY(actor) + 7 + 'px';
            tag.classList.toggle('awakened', actor.awake);
            const name = nameTag(actor);
            if (tag.textContent !== name) tag.textContent = name;
        }
    }
    const label = $('label');
    label.hidden = !hover || !!drag;
    if (hover) {
        label.textContent = hover.name + ' #' + pad(hover.id, 3);
        label.style.left = clamp(screenX(hover), 80, innerWidth - 80) + 'px';
        label.style.top = Math.max(30, screenY(hover) - camera.zoom * 38) + 'px';
    }
}

function frame(now) {
    requestAnimationFrame(frame);
    if (now - lastFrame < 1000 / 35 || document.hidden) return;
    const dt = Math.min(0.12, (now - lastFrame) / 1000);
    lastFrame = now;
    if (!$('dialog').open) {
        if (!reduced || running) wallTime += dt;
        if (running) advance(time + dt * speed);
    }
    for (const k of ['x', 'y', 'zoom'])
        camera[k] += (target[k] - camera[k]) * (reduced ? 1 : 1 - Math.exp(-dt * 9));
    constrain(camera);
    // Cap the backing store on very tall or wide screens in the overview.
    const scale = Math.max(camera.zoom, 1, innerWidth / 2100, innerHeight / 1450);
    const w = Math.round(innerWidth / scale),
        h = Math.round(innerHeight / scale);
    if (scene.width !== w) scene.width = w;
    if (scene.height !== h) scene.height = h;
    const night = clamp((time - DAY + 2) / 2, 0, 1) * clamp((CYCLE - time) / 1.1, 0, 1);
    const dusk = clamp(1 - Math.abs(time - DAY + 1.5) / 3.5, 0, 1);
    draw(ctx, map, town, {
        ...camera,
        scale,
        t: wallTime,
        lens,
        night,
        selected,
        hover,
        phase: phase(),
        speaking,
        dusk,
        minutes: clockMinutes(),
        overview: camera.zoom < 1.45,
        burst: phase() === 'reveal' ? Math.max(0, 1 - (time - DAY - NIGHT) / 1.8) : 0,
    });
    updateUI();
    syncAudio();
    bubble();
}
attachDay(town, recording);
place(map, town, time, !reduced && !finished, CYCLE);
requestAnimationFrame(frame);
