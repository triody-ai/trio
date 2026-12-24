const $ = (id) => document.getElementById(id);
const video = $('video'),
    form = document.querySelector('form');
const config = await (await fetch('/config')).json();
const cases = {
    cups: {
        prompt: 'Follow the leftmost cup through every swap, even when hidden. At the end, where is that same cup? If unsure, say I don’t know.',
        caption: 'Shell game · Pexels · The token starts under the left cup',
        source: 'https://www.pexels.com/video/a-person-playing-the-shell-game-7061381/',
    },
    durant: {
        audio: true,
        prompt: 'Call each big play once in this Kevin Durant highlight for the Brooklyn Nets. Stay silent between plays.',
        caption: 'Brooklyn vs. Milwaukee · Game 7 · June 19, 2021 · Replay',
        source: 'https://streamable.com/p51i5k',
    },
};

function drawMark() {
    const ctx = $('mark').getContext('2d');
    ctx.clearRect(0, 0, 24, 24);
    for (let y = 0; y < 24; y++)
        for (let x = 0; x < 24; x++) {
            const dx = x - 11.5,
                dy = y - 11.5,
                r = Math.hypot(dx, dy),
                a = Math.atan2(dy, dx);
            const v =
                Math.exp(-(((r - 6.72) / (r < 6.72 ? 1.08 : 1.68)) ** 2) / 2) * (0.7 + 0.3 * Math.sin(a));
            if (v < 0.08) continue;
            ctx.fillStyle =
                v > 0.74
                    ? getComputedStyle(document.body).color
                    : v > 0.46
                      ? '#cf6a55'
                      : v > 0.23
                        ? '#c1432c'
                        : '#803b30';
            ctx.fillRect(x, y, 1, 1);
        }
}
$('theme').onclick = () => {
    const light = document.documentElement.classList.toggle('light');
    $('theme').textContent = light ? '☾' : '☼';
    drawMark();
};
drawMark();

let active, run;
const canvas = document.createElement('canvas');
canvas.width = 320;
canvas.height = 192;
const ctx = canvas.getContext('2d', { alpha: false });
const clock = (t) => '00:' + String(Math.floor(t)).padStart(2, '0');
video.ontimeupdate = () => {
    $('clock').textContent = clock(video.currentTime);
    $('progress').value = video.currentTime / video.duration || 0;
};
video.onloadedmetadata = () => {
    $('duration').textContent = clock(video.duration);
};
video.onpause = () => {
    $('play').textContent = '▶';
    $('play').ariaLabel = 'Play';
};
video.onplay = () => {
    $('reveal').hidden = true;
    $('play').textContent = 'Ⅱ';
    $('play').ariaLabel = 'Pause';
};
function updateAudio() {
    const available = !!cases[active]?.audio && config.cases.includes(active);
    const enabled = available && !video.muted && video.volume > 0;
    $('audio').disabled = !available;
    $('audio').ariaPressed = String(enabled);
    $('audio').title = !available
        ? 'This clip has no audio track'
        : enabled
          ? 'Mute original sound'
          : 'Play original sound';
    $('sound').textContent = !available ? 'No audio' : enabled ? 'Sound on' : 'Sound off';
}
video.onvolumechange = updateAudio;
$('audio').onclick = () => {
    const enable = video.muted || !video.volume;
    if (enable && !video.volume) video.volume = 1;
    video.muted = !enable;
    updateAudio();
};
async function play() {
    try {
        await video.play();
    } catch (e) {
        if (e.name === 'AbortError') return;
        if (e.name === 'NotAllowedError' && !video.muted) {
            video.muted = true;
            return play();
        }
        error('Press play to resume.');
    }
}
$('play').onclick = () => (video.paused ? play() : video.pause());
$('full').onclick = () => video.requestFullscreen();
$('reset').onclick = () => {
    $('prompt').value = cases[active].prompt;
    $('wait').checked = active === 'cups';
};
function error(text) {
    $('error').textContent = text;
    $('error').hidden = !text;
}
function clearStats() {
    for (const id of ['sent', 'rate', 'step', 'rtt', 'lost']) $(id).textContent = '—';
    $('count').textContent = '';
    $('sentLabel').textContent = 'Sent';
    $('rateLabel').textContent = 'Processed';
    plot([]);
}
function select(key) {
    if (key === active) return;
    stop();
    active = key;
    $('timeMode').value = 'media';
    updateAudio();
    for (const id of Object.keys(cases)) $(id).ariaPressed = String(id === key);
    $('reset').click();
    $('source').href = cases[key].source;
    $('caption').textContent = cases[key].caption;
    clearStats();
    const missing = !config.cases.includes(key);
    $('play').disabled = $('start').disabled = missing;
    error(missing ? 'Clip missing. See prepare.sh to install the local video.' : '');
    video.removeAttribute('src');
    if (!missing) video.src = key + '.mp4';
    video.load();
}
function plot(data) {
    const chart = $('chart'),
        gc = chart.getContext('2d'),
        w = chart.width,
        h = chart.height;
    const style = getComputedStyle(document.body);
    gc.clearRect(0, 0, w, h);
    gc.fillStyle = style.getPropertyValue('--line');
    for (let x = 0; x < w; x += 10) for (let y = 2; y < h; y += 16) gc.fillRect(x, y, 2, 2);
    gc.fillStyle = style.getPropertyValue('--pine');
    const max = Math.max(50, ...data);
    data.forEach((t, i) => gc.fillRect(w - 6 * (data.length - i), h, 4, (-t / max) * h));
}
function line(role, text) {
    const el = document.createElement('div'),
        label = document.createElement('div');
    el.className = role === 'You' ? 'user' : 'model';
    label.className = 'who';
    label.textContent = role + ' · ' + clock(video.currentTime);
    const content = document.createElement('div');
    content.className = 'reply';
    content.textContent = text;
    el.append(label, content);
    $('messages').append(el);
    $('messages').scrollTop = $('messages').scrollHeight;
    return content;
}
function resetReveal() {
    $('reveal').hidden = true;
    $('answer').close();
}
$('reveal').onclick = () => {
    if (active !== 'cups' || !video.ended || (run && !run.finished)) return;
    // The model's capture callback is bound exclusively to the main player.
    $('answer').showModal();
    $('lift').src = 'reveal.mp4';
    $('lift')
        .play()
        .catch(() => {}); // Native controls remain available.
};
$('closeReveal').onclick = () => $('answer').close();
$('answer').onclose = () => $('lift').pause();

function stop(message = '') {
    resetReveal();
    video.pause();
    if (run) {
        clearInterval(run.timer);
        clearTimeout(run.timeout);
        if (run.callback != null) video.cancelVideoFrameCallback(run.callback);
        run.ws.close();
        run = null;
    }
    delete document.body.dataset.live;
    $('state').textContent = 'Idle';
    $('start').innerHTML = 'Start demo <span>→</span>';
    $('intro').hidden = false;
    form.hidden = $('messages').hidden = true;
    $('question').value = '';
    $('play').disabled = $('fps').disabled = false;
    error(message);
}
function stats(r) {
    const since = performance.now() - 1000;
    for (const key of ['sent', 'rate']) {
        while (r[key].length && r[key][0] < since) r[key].shift();
        $(key).textContent = r[key].length;
    }
    if (r.finished) {
        $('sentLabel').textContent = 'Avg sent';
        $('rateLabel').textContent = 'Avg processed';
        $('sent').textContent = (r.seq / video.duration).toFixed(1);
        $('rate').textContent = (r.done / video.duration).toFixed(1);
    }
    $('lost').textContent = r.drops;
    $('count').textContent = r.done + ' frames processed · ' + r.pending.size + ' in flight';
    plot(r.times);
}
function capture(r, now, meta) {
    if (run !== r || r.ended) return;
    r.callback = video.requestVideoFrameCallback((n, m) => capture(r, n, m));
    if (meta.mediaTime + 0.0001 < r.next) return;
    const interval = 1 / r.fps;
    r.next = Math.max(r.next + interval, meta.mediaTime + 0.0001);
    if (r.encoding || r.pending.size >= 14 || r.ws.bufferedAmount > 192 * 1024) {
        r.drops++;
        return;
    }
    const seq = ++r.seq;
    ctx.drawImage(video, 0, 0, 320, 192);
    r.encoding = true;
    canvas.toBlob(
        (blob) => {
            if (run !== r) return;
            r.encoding = false;
            if (!blob || r.ws.readyState !== 1) return stop('Frame upload failed.');
            const header = new DataView(new ArrayBuffer(12));
            header.setUint32(0, seq);
            header.setFloat64(4, meta.mediaTime);
            r.pending.set(seq, now);
            r.sent.push(performance.now());
            r.ws.send(new Blob([header, blob]));
            if (r.ended) end(r);
        },
        'image/jpeg',
        0.88,
    );
}
function end(r) {
    r.ended = true;
    r.endedAt ??= performance.now();
    $('play').disabled = true;
    $('state').textContent = $('wait').checked ? 'Answering' : 'Finishing';
    if (!r.encoding) r.ws.send(JSON.stringify({ type: 'end' }));
}
video.onended = () => {
    if (run) end(run);
    else if (active === 'cups') $('reveal').hidden = false;
};
video.onerror = () => {
    if (video.getAttribute('src')) stop('Could not decode the clip. Check the media file.');
};
function receive(r, m) {
    if (run !== r) return;
    if (m.type === 'error') return stop(m.text);
    if (m.type === 'start') {
        clearTimeout(r.timeout);
        document.body.dataset.live = '';
        $('state').textContent = 'Live';
        const header = $('messages').firstChild.firstChild;
        if ($('wait').checked) header.textContent += ' · Reply at end';
        if (r.timeMode === 'index') header.textContent += ' · 1 s/frame';
        if (r.commentary) header.textContent += ' · 2.5 s min gap';
        $('play').disabled = form.hidden = false;
        r.timer = setInterval(() => stats(r), 200);
        r.callback = video.requestVideoFrameCallback((n, meta) => capture(r, n, meta));
        play();
    }
    if (m.type === 'frame' || m.type === 'drop') {
        const now = performance.now(),
            elapsed = now - r.pending.get(m.id);
        r.pending.delete(m.id);
        if (m.type === 'drop') {
            r.drops++;
            return;
        }
        r.rate.push(now);
        r.done++;
        $('step').textContent = Math.round(m.ms);
        $('rtt').textContent = Math.round(elapsed);
        r.times.push(elapsed);
        if (r.times.length > 76) r.times.shift();
    }
    if (m.type === 'end') {
        r.finished = true;
        if (active === 'cups') $('reveal').hidden = false;
        stats(r);
        clearInterval(r.timer);
        if ($('wait').checked) {
            r.awaitingAnswer = true;
            r.timeout = setTimeout(() => {
                $('state').textContent = 'Chat';
                error('No text received yet. You can ask a follow-up.');
            }, 5000);
        } else $('state').textContent = 'Chat';
    }
    const firstText = r.awaitingAnswer && m.type === 'reply';
    if (firstText || (r.awaitingAnswer && m.type === 'ask')) {
        clearTimeout(r.timeout);
        $('state').textContent = 'Chat';
        error('');
        r.awaitingAnswer = false;
    }
    if (m.type === 'ask') {
        const question = r.questions.shift();
        if (question)
            question.textContent +=
                ' · ' + Math.round(performance.now() - question.sent) + ' ms to first step';
    }
    if (m.type === 'reply') {
        if (r.turn !== m.turn) {
            r.turn = m.turn;
            r.answer = line('MOSS-VL', '');
            if (firstText) {
                const elapsed = Math.round(performance.now() - r.endedAt);
                r.answer.previousElementSibling.textContent += ' · ' + elapsed + ' ms after end';
            }
        }
        r.answer.textContent = m.text;
        $('messages').scrollTop = $('messages').scrollHeight;
    }
}
function start() {
    if (run) return stop();
    const prompt = $('prompt').value.trim();
    if (!prompt) return error('Enter an opening prompt first.');
    if (!video.requestVideoFrameCallback) return error('Use a browser with video frame callbacks.');
    video.pause();
    resetReveal();
    video.currentTime = 0;
    clearStats();
    error('');
    $('messages').replaceChildren();
    $('intro').hidden = $('fps').disabled = $('play').disabled = true;
    $('messages').hidden = false;
    $('state').textContent = 'Connecting';
    $('start').textContent = 'End demo';
    line('You', prompt);
    const url = new URL('/live', location.href);
    url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    if (config.port) url.port = config.port;
    const ws = new WebSocket(url);
    const r = (run = {
        ws,
        seq: 0,
        next: 0,
        drops: 0,
        done: 0,
        fps: Number($('fps').value),
        timeMode: $('timeMode').value,
        commentary: active === 'durant' && !$('wait').checked,
        pending: new Map(),
        sent: [],
        rate: [],
        times: [],
        questions: [],
    });
    r.timeout = setTimeout(() => stop('Timed out connecting to the model.'), 30000);
    ws.onopen = () => {
        if (run === r) {
            ws.send(
                JSON.stringify({
                    type: 'start',
                    text: prompt,
                    wait: $('wait').checked,
                    timeMode: r.timeMode,
                    commentary: r.commentary,
                }),
            );
        }
    };
    ws.onmessage = (e) => receive(r, JSON.parse(e.data));
    ws.onclose = () => {
        if (run === r) stop('Model offline. Connect the GPU server and try again.');
    };
}
form.onsubmit = (e) => {
    e.preventDefault();
    const text = $('question').value.trim();
    if (!text || !run || run.ws.readyState !== 1) return;
    run.ws.send(JSON.stringify({ type: 'ask', text }));
    const label = line('You', text).previousElementSibling;
    label.sent = performance.now();
    run.questions.push(label);
    $('question').value = '';
};
$('start').onclick = start;
for (const key of Object.keys(cases)) $(key).onclick = () => select(key);
select('cups');
