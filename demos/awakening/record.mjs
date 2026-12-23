// Run with Node on the trusted host. Pass the speech worker command after "--".
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile, rename, copyFile } from 'node:fs/promises';
import { createInterface } from 'node:readline';
import { parseArgs } from 'node:util';
import { Town, DAYS, SIZE } from './world.mjs';
import { card, judge } from './night.mjs';

const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
        out: { type: 'string' },
        days: { type: 'string', default: '2' },
        group: { type: 'string', default: '16' },
        probe: { type: 'boolean' },
        reuse: { type: 'string' },
        attempts: { type: 'string', default: '3' },
    },
});
const { out, reuse } = values,
    days = Number(values.days),
    group = Number(values.group),
    attempts = Number(values.attempts);
const { DEEPSEEK_API_KEY: key, ...env } = process.env;
if (
    !out ||
    !positionals.length ||
    !Number.isInteger(days) ||
    days < 1 ||
    days > DAYS ||
    !Number.isInteger(group) ||
    group < 1 ||
    group > SIZE / 2 ||
    !Number.isInteger(attempts) ||
    attempts < 1
)
    throw Error(
        'Usage: node record.mjs --out DIR [--days 2 --group 16 --attempts 3 --reuse DIR] [--probe] -- python capture.py'
    );
if (!values.probe && !key) throw Error('Set DEEPSEEK_API_KEY locally');
const cache = reuse ? JSON.parse(await readFile(reuse + '/town.json', 'utf8')) : null;
await mkdir(out);
let worker, replies;
async function capture(cards) {
    if (!worker) {
        // A completely cached replay should never start an inference worker.
        worker = spawn(positionals[0], positionals.slice(1), { env, stdio: ['pipe', 'pipe', 'inherit'] });
        replies = createInterface({ input: worker.stdout })[Symbol.asyncIterator]();
    }
    worker.stdin.write(JSON.stringify(cards) + '\n');
    const { value, done } = await replies.next();
    if (done) throw Error('Haru worker disconnected');
    const result = JSON.parse(value);
    if (result.length !== cards.length) throw Error('Incomplete speech batch');
    return result;
}
const town = new Town();
const manifest = { seed: 42, seconds: 24, days: [] };

// Check the audio on every pair. Text can precede speech or arrive at the cutoff.
// Never select a take based on its verdict.
function speakers(turns) {
    return new Set(turns.filter((t) => /[a-z]/i.test(t[2])).map((t) => t[1])).size;
}
// Require at least 0.8 s of non-quiet frames on each side, before mixing.
function coverage(row) {
    return Math.min(6, ...row.active);
}
function excess(row) {
    // 7.5 frames per second. Prefer a quick start and short mutual pauses.
    return Math.max(0, row.lead - 11) + Math.max(0, row.gap - 21);
}
function retry(row) {
    return speakers(row.turns) < 2 || coverage(row) < 6 || excess(row) > 0;
}
function better(take, old) {
    if (!old.turns.length) return true;
    const diff =
        speakers(take.turns) - speakers(old.turns) || coverage(take) - coverage(old) || excess(old) - excess(take);
    return diff > 0 || (diff === 0 && take.turns.length && take.turns[0][0] < old.turns[0][0]);
}
// Bump when judge instructions or validation rules change.
const judgeVersion = 5;
const hash = (value) => createHash('sha256').update(JSON.stringify(value)).digest('hex');

async function record(day, pairs) {
    const records = [];
    const cards = pairs.map(({ a, b }) => [card(a, b, true), card(b, a, false)]);
    for (const [i, { a, b }] of pairs.entries()) {
        const key = hash(cards[i]);
        const previous = cache?.days[day - 1]?.records[i];
        const row = { ids: [a.id, b.id], key, turns: [], active: [0, 0] };
        if (
            previous?.gap != null &&
            previous.key === key &&
            previous.ids[0] === a.id &&
            previous.ids[1] === b.id
        ) {
            await copyFile(reuse + '/' + day + '-' + i + '.ogg', out + '/' + day + '-' + i + '.ogg');
            row.turns = previous.turns;
            row.active = previous.active;
            row.gap = previous.gap;
            row.lead = previous.lead;
        }
        records.push(row);
    }
    for (let pass = 0; pass < attempts; pass++) {
        const pending = records.flatMap((row, i) => (retry(row) ? [i] : []));
        if (!pending.length) break;
        console.log('Day', day, 'pass', pass + 1, 'recording', pending.length, 'pairs.');
        for (let start = 0; start < pending.length; start += group) {
            const batch = pending.slice(start, start + group);
            const result = await capture(batch.map((i) => cards[i]));
            for (const [j, take] of result.entries()) {
                const { turns, active, ogg } = take;
                const i = batch[j];
                if (!better(take, records[i])) continue;
                const audio = Buffer.from(ogg, 'base64');
                if (audio.toString('ascii', 0, 4) !== 'OggS') throw Error('Expected Ogg audio');
                await writeFile(out + '/' + day + '-' + i + '.ogg', audio);
                records[i].turns = turns;
                records[i].active = active;
                records[i].lead = take.lead;
                records[i].gap = take.gap;
            }
        }
    }
    const incomplete = records.filter(retry);
    if (incomplete.length)
        console.warn(
            'Quiet or one-sided exchanges after retries:',
            incomplete.map((r) => r.ids)
        );
    records.forEach((r, i) => (pairs[i].turns = r.turns));
    return records;
}

try {
    for (let day = 1; day <= days; day++) {
        const pairs = values.probe ? town.pairs.slice(0, 2) : town.pairs;
        const records = await record(day, pairs);
        if (values.probe) {
            console.log(JSON.stringify(records));
            break;
        }
        // Reuse only verdicts for the same people, prompts, dialogue and judge version.
        const old = cache?.days[day - 1];
        const saved = {};
        const pending = pairs.filter((_, i) => {
            const row = records[i];
            row.verdictKey = hash([judgeVersion, row.ids, row.key, row.turns]);
            if (old?.records[i]?.verdictKey !== row.verdictKey) return true;
            for (const id of row.ids) if (Object.hasOwn(old.changes, id)) saved[id] = old.changes[id];
            return false;
        });
        const { changes, usage } = await judge(pending, key);
        usage.reused = pairs.length - pending.length;
        const round = { records, changes: { ...saved, ...changes }, usage };
        manifest.days.push(round);
        console.log('Night', day, usage, town.resolve(round));
        await writeFile(out + '/pending.json', JSON.stringify(manifest));
        await rename(out + '/pending.json', out + '/town.json');
        if (town.count > SIZE / 2) break;
        town.nextDay();
    }
} finally {
    worker?.stdin.end();
    worker?.kill();
}
