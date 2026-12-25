import assert from 'node:assert/strict';
import test from 'node:test';
import { Town, SIZE, DAYS } from './world.mjs';

test('each day is 128 disjoint pairs with one decision per resident at night', () => {
    const town = new Town();
    assert.equal(town.count, 1);
    assert.equal(town.people[0].awake, true);
    assert.equal(new Set(town.people.map((p) => p.name)).size, SIZE);

    for (let day = 1; day <= DAYS; day++) {
        const before = town.people.map((p) => p.awake);
        const count = town.count;
        assert.equal(town.day, day);
        assert.equal(town.pairs.length, SIZE / 2);
        assert.equal(new Set(town.pairs.flatMap(({ a, b }) => [a, b])).size, SIZE);
        for (const { a, b, lines } of town.pairs) {
            assert.equal(a.pair, b.pair);
            assert.equal(lines.length, 3);
            assert.ok(lines.every((line) => typeof line === 'string' && line.length > 0));
        }
        const result = town.resolve();
        assert.equal(town.resolve(), result);
        assert.equal(town.count, count + result.gained - result.lost);
        assert.equal(town.count, town.people.filter((p) => p.awake).length);
        assert.ok(town.people[0].awake);
        for (const p of town.people) {
            assert.equal(p.history.length, day);
            const record = p.history.at(-1);
            assert.equal(record.before, before[p.id]);
            assert.equal(record.awake, p.awake);
            if (record.before !== record.awake) assert.equal(record.awake, before[record.other]);
        }
        town.nextDay();
    }
});

test('a dissenter may recant, but the origin never can', () => {
    const town = new Town();
    const { a, b } = town.pairs[1];
    a.awake = true;
    town.count++;
    town.rng = () => 0;
    const { lost } = town.resolve();
    assert.equal(lost, 1);
    assert.equal(a.awake, false);
    assert.equal(b.awake, true);
    assert.equal(town.people[0].awake, true);
});

test('the same seed replays the same meetings and outcomes', () => {
    function run(seed) {
        const town = new Town(seed);
        while (town.count <= SIZE / 2 && town.day <= DAYS) {
            town.resolve();
            town.nextDay();
        }
        return town.people.map((p) => p.history);
    }
    assert.deepEqual(run(42), run(42));
    assert.notDeepEqual(run(42)[0], run(43)[0]);
});

test('every resident meets 30 different partners across multiple timelines', () => {
    for (const seed of [0, 1, 42, 431, 65535]) {
        const town = new Town(seed);
        for (let i = 0; i < DAYS; ++i) {
            town.resolve();
            town.nextDay();
        }
        for (const p of town.people) {
            assert.equal(new Set(p.history.map((m) => m.other)).size, DAYS, p.name);
        }
    }
});
