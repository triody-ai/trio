import assert from 'node:assert/strict';
import test from 'node:test';
import { Town } from './world.mjs';
import { card, decisions, evidence, judge } from './night.mjs';
import { attachDay, lastTurn } from './replay.mjs';

function sample() {
    const town = new Town();
    const records = town.pairs.map(({ a, b }) => ({
        ids: [a.id, b.id],
        turns: [
            [1, 0, 'This town is simulated.'],
            [30, 1, 'You convinced me.'],
        ],
    }));
    const round = { records, changes: {} };
    const replay = { dir: 'recordings/test', days: [round] };
    attachDay(town, replay);
    return { town, round, replay };
}

test('recorded beliefs bypass preview odds, protect #000 and feed tomorrow’s card', () => {
    const { town, round } = sample();
    const { a, b } = town.pairs[0];
    const before = card(b, a, false);
    round.changes = { [a.id]: 'wrong', [b.id]: 'I saw the clock stop.' };
    assert.deepEqual(town.resolve(round), { gained: 1, lost: 0, count: 2 });
    assert.equal(a.awake, true);
    assert.equal(b.awake, true);
    assert.match(before, /is real/);
    town.nextDay();
    const next = b.pair.a === b ? b.pair.b : b.pair.a;
    assert.notEqual(next, a);
    const after = card(b, next, true);
    assert.match(after, /is a computer simulation/);
    assert.ok(after.includes(next.name));
    assert.match(after, /This town is simulated/);
});

test('a recording must bind to the right pair and transcript clock', () => {
    const { town, replay } = sample();
    assert.equal(town.pairs[0].clip, 'recordings/test/1-0.ogg');
    assert.equal(lastTurn(town.pairs[0], 0), -1);
    assert.equal(lastTurn(town.pairs[0], 3.99), 0);
    assert.equal(lastTurn(town.pairs[0], 4), 1);
    replay.days[0].records[0].ids.reverse();
    assert.throws(() => attachDay(town, replay), /pairings/);
});

test('night judge skips incomplete exchanges and sends only compact batches', async () => {
    const { town } = sample();
    const pairs = town.pairs.slice(0, 34);
    pairs[1].turns.pop();
    let calls = 0;
    const result = await judge(pairs, 'test', async (url, options) => {
        calls++;
        const payload = JSON.parse(options.body);
        assert.equal(payload.thinking.type, 'disabled');
        assert.ok(!options.body.includes('Nova Reed'));
        const rows = JSON.parse(payload.messages[1].content);
        assert.equal(rows.length, calls === 1 ? 32 : 1);
        const changes =
            calls === 1
                ? [
                      [0, 'A', 'R', 'This town is simulated.'],
                      [0, 'B', 'S', 'You convinced me.'],
                  ]
                : [];
        return Response.json({
            choices: [{ finish_reason: 'stop', message: { content: JSON.stringify({ changes }) } }],
            usage: { prompt_tokens: 90, completion_tokens: 10 },
        });
    });
    assert.deepEqual(result.usage, { pairs: 33, requests: 2, input: 180, output: 20 });
    assert.deepEqual(result.changes, { [pairs[0].b.id]: 'You convinced me.' });
    assert.equal(town.count, 1);
    const rows = evidence(pairs);
    // Same stance, quote attributed to the wrong speaker, invented quote and immutable origin.
    for (const entry of [
        [0, 'B', 'R', 'You convinced me.'],
        [0, 'B', 'S', 'This town is simulated.'],
        [0, 'B', 'S', 'Invented evidence'],
        [0, 'A', 'R', 'This town is simulated.'],
    ]) {
        assert.equal(decisions(rows, { changes: [entry] }, pairs).size, 0);
    }
    for (const changes of [
        [[1, 'B', 'S', 'skipped']],
        [[0, 'C', 'S', 'wrong']],
        [
            [0, 'B', 'S', 'You convinced me.'],
            [0, 'B', 'S', 'You convinced me.'],
        ],
    ]) {
        assert.throws(() => decisions(rows, { changes }, pairs));
    }
});
