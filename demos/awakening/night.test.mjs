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
    assert.doesNotMatch(before, /simulat|virtual|computer|real world/i);
    town.nextDay();
    const next = b.pair.a === b ? b.pair.b : b.pair.a;
    assert.notEqual(next, a);
    const after = card(b, next, true);
    assert.match(after, /is a computer simulation/);
    assert.ok(after.includes(next.name.split(' ')[0]));
    assert.match(after, /Persuade your friend/);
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
    for (const pair of pairs) pair.a.awake = true;
    pairs[1].turns.pop();
    let calls = 0;
    const result = await judge(pairs, 'test', async (url, options) => {
        calls++;
        const payload = JSON.parse(options.body);
        assert.equal(payload.thinking.type, 'disabled');
        assert.ok(!options.body.includes('Nova Reed'));
        const rows = JSON.parse(payload.messages[1].content);
        assert.equal(rows.length, calls === 1 ? 32 : 1);
        assert.ok(rows.every((row) => row.length === 2));
        const stances =
            calls === 1
                ? [
                      [0, 'A', 'R', 'This town is simulated.'],
                      [0, 'B', 'S', 'You convinced me.'],
                  ]
                : [];
        return Response.json({
            choices: [{ finish_reason: 'stop', message: { content: JSON.stringify({ stances }) } }],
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
        assert.equal(decisions(rows, { stances: [entry] }, pairs).size, 0);
    }
    for (const stances of [
        [[1, 'B', 'S', 'skipped']],
        [[0, 'C', 'S', 'wrong']],
        [
            [0, 'B', 'S', 'You convinced me.'],
            [0, 'B', 'S', 'You convinced me.'],
        ],
    ]) {
        assert.throws(() => decisions(rows, { stances }, pairs));
    }
});

test('a mundane pair never receives the premise or sends a transcript for judgment', async () => {
    const { town } = sample();
    const ordinary = town.pairs.slice(1);
    const openings = new Set();
    for (const { a, b } of ordinary) {
        const first = card(a, b, true);
        const second = card(b, a, false);
        assert.doesNotMatch(first + second, /simulat|computer|virtual|proof|belief|reality/i);
        assert.match(first, /You open with the question/);
        openings.add(first.split('[Situation]')[1]);
    }
    assert.ok(openings.size >= 20);
    assert.equal(evidence(town.pairs).length, 1);
    const result = await judge(ordinary, 'unused', () => assert.fail('ordinary conversations must stay local'));
    assert.equal(result.usage.requests, 0);
    assert.deepEqual(result.changes, {});
    // Even a forged response cannot change two ordinary residents.
    assert.equal(decisions([[0]], { stances: [[0, 'B', 'S', 'You convinced me.']] }, ordinary).size, 0);
});

test('one speaker can persuade the other and later change their own mind', () => {
    const { town, round } = sample();
    const first = town.pairs[0];
    round.changes[first.b.id] = 'You convinced me.';
    town.resolve(round);
    town.nextDay();
    const { a, b } = first.b.pair;
    assert.equal(a, first.b);
    assert.match(card(a, b, true), /Our town is a simulation/);
    assert.doesNotMatch(card(b, a, false), /simulat|virtual|computer/i);
    assert.match(card(b, a, false), /Listen to your friend first/);
    a.pair.turns = [
        [1, 0, 'I believe the town is real.'],
        [32, 1, 'I agree.'],
    ];
    const pairs = [a.pair];
    const changes = Object.fromEntries(
        decisions(evidence(pairs), { stances: [[0, 'A', 'R', 'I believe the town is real.']] }, pairs)
    );
    assert.deepEqual(town.resolve({ changes }), { count: 1, gained: 0, lost: 1 });
    assert.doesNotMatch(card(a, b, true), /simulat|virtual|computer/i);
});

test('an explicit answer can carry a belief without repeating the question', () => {
    const { town } = sample();
    const pair = town.pairs[0];
    pair.turns = [
        [2, 0, 'Our town is a simulation. Do you believe me?'],
        [25, 1, 'Yes, I believe you.'],
    ];
    const rows = evidence([pair]);
    assert.deepEqual(rows, [[0, 'A:Our town is a simulation. Do you believe me? B:Yes, I believe you.']]);
    const reply = { stances: [[0, 'B', 'S', 'Yes, I believe you.']] };
    assert.equal(decisions(rows, reply, [pair]).get(pair.b.id), 'Yes, I believe you.');
    pair.b.awake = true;
    assert.equal(decisions(rows, reply, [pair]).size, 0);
    assert.equal(decisions(rows, { stances: [] }, [pair]).size, 0);
});
