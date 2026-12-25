import { SIZE } from './world.mjs';

export async function loadReplay(name) {
    if (name === null) return null;
    if (!/^[a-z0-9_-]+$/i.test(name)) throw Error('Invalid replay name');
    const dir = 'recordings/' + name;
    const response = await fetch(dir + '/town.json', { cache: 'no-store' });
    if (!response.ok) throw Error('Recording not found');
    const manifest = await response.json();
    if (!manifest.days?.length || manifest.seconds !== 24) throw Error('Incomplete recording');
    return { ...manifest, dir };
}

export function attachDay(town, recording) {
    if (!recording) return;
    const round = recording.days[town.day - 1];
    if (round.records.length !== SIZE / 2) throw Error('Incomplete day');
    town.pairs.forEach((pair, i) => {
        const { ids, turns } = round.records[i];
        if (ids[0] !== pair.a.id || ids[1] !== pair.b.id) throw Error('Recording and town pairings differ');
        pair.turns = turns;
        pair.clip = recording.dir + '/' + town.day + '-' + i + '.ogg';
    });
}

export function lastTurn(pair, seconds) {
    return pair.turns.findLastIndex(([frame]) => frame <= seconds * 7.5);
}

// Only the focused pair is fetched. Keep one player and stop the old sound
// immediately when changing pairs, entering night or pausing the town.
export function listener(onError) {
    const audio = new Audio();
    let active, url, fetchController, failed;
    function fail(message) {
        failed = true;
        onError(message);
    }
    async function select(clip) {
        active = clip;
        audio.pause();
        audio.removeAttribute('src');
        audio.load();
        if (url) URL.revokeObjectURL(url);
        url = null;
        fetchController?.abort();
        fetchController = new AbortController();
        const { signal } = fetchController;
        failed = false;
        onError('');
        // Short clips are small. A local Blob makes seeking work on static
        // servers without byte ranges, even on a late click near sunset.
        try {
            const response = await fetch(clip, { signal });
            if (!response.ok) throw Error();
            const blob = await response.blob();
            if (signal.aborted) return;
            url = URL.createObjectURL(blob);
            audio.src = url;
        } catch {
            if (!signal.aborted) fail('Audio unavailable');
        }
    }
    audio.onerror = () => {
        if (url && audio.error) fail('Audio unavailable');
    };
    return (clip, time, speed, play) => {
        if (clip !== active) void select(clip);
        if (!play || failed || !url) {
            if (!audio.paused) audio.pause();
            return;
        }
        if (audio.playbackRate !== speed) audio.playbackRate = speed;
        if (!audio.seeking && audio.readyState >= 1 && Math.abs(audio.currentTime - time) > 0.26)
            audio.currentTime = time;
        const source = url;
        if (audio.paused && !audio.ended)
            audio.play().catch((e) => {
                if (e.name !== 'AbortError' && source === url) fail('Audio blocked · Allow sound in your browser');
            });
    };
}
