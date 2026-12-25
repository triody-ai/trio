// Shared town state. Only the offline preview uses the scripted scenes and conversion odds.
export const SIZE = 256;
export const DAYS = 30;
export const DAY = 12,
    NIGHT = 4,
    REVEAL = 3;
export const CYCLE = DAY + NIGHT + REVEAL;

export function random(seed) {
    return () => {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        return seed / 4294967296;
    };
}

const names =
    'Nova Theo Iris Eli Ada Milo June Kai Hana Otto Maya Ezra Lyra Finn Zoe Arlo Opal Leo Emi Sol Pia Ren Ivy Luca Aya Hugo Nell Beau Yuna Nico Mei Jay'.split(
        ' '
    );
const families = 'Reed Vale Moss Shore Bloom North Bell Finch'.split(' ');
export const jobs = [
    'Clockmaker',
    'Journalist',
    'Florist',
    'Astronomer',
    'Tailor',
    'Archivist',
    'Baker',
    'Fisher',
    'Teacher',
    'Poet',
    'Painter',
    'Doctor',
    'Carpenter',
    'Pilot',
    'Farmer',
    'Engineer',
];
export const traits = [
    'Curious',
    'Stubborn',
    'Cautious',
    'Dreamy',
    'Persuasive',
    'Skeptical',
    'Trusting',
    'Observant',
];

// A scene has a question, an ordinary explanation and two possible readings.
const scenes = [
    [
        'We live in a simulation.',
        'Prove it.',
        'Look. Every watch skipped the same second.',
        'The clocks skipped a second together.',
        'The clocks share a time signal.',
    ],
    [
        'Do you remember arriving here?',
        'I grew up here, by the river.',
        'Then why do we have the same first memory?',
        'Our first memories match exactly.',
        'I still remember growing up here.',
    ],
    [
        'That bird flew the same loop 12 times.',
        'There’s a nest in the clock tower.',
        'Even the falling feather repeats.',
        'A falling feather played on repeat.',
        'The bird was guarding a nest.',
    ],
    [
        'At night the stars look like a grid.',
        'We draw patterns in everything.',
        'Last night a whole row blinked out.',
        'A row of stars switched off at once.',
        'We see patterns even in noise.',
    ],
    [
        'The river stops beyond the bridge.',
        'It flows into an underground spring.',
        'Then why did my boat appear upstream?',
        'The boat reappeared upstream.',
        'The current goes underground.',
    ],
    [
        'Every day we meet in pairs. Why?',
        'It’s a small town. We like to talk.',
        'All 256 of us, at exactly the same time?',
        'All 128 meetings start together.',
        'Meeting up is a town tradition.',
    ],
    [
        'Have you seen the edge of town?',
        'Just trees and mountains. Why?',
        'I walked east and came back from the west.',
        'The road circles back on itself.',
        'It’s easy to get lost in the woods.',
    ],
    [
        'The rain froze in midair yesterday.',
        'It barely rained. You were dreaming.',
        'I touched a drop. It was square.',
        'The raindrops were square.',
        'It could have been a dream.',
    ],
];

const errands = [
    ['Have you seen my orange cat?', 'Try the bakery window.', 'Of course. He loves that warm ledge.'],
    ['What should we bring to the picnic?', 'Lemonade and a blanket.', 'I have a giant blue one.'],
    ['Should I enter the talent show?', 'Can you still juggle?', 'Only with soft fruit.'],
    ['What is growing in your garden?', 'Way too many tomatoes.', 'I can make soup!'],
    ['Who makes the best coffee here?', 'The little cart by the bridge.', 'Let’s go before it rains.'],
    ['Have you tried the new ice cream?', 'The peach flavor sold out.', 'I’ll get there early tomorrow.'],
    ['What should I name my new puppy?', 'Does he have spots?', 'Just one. Right on his nose.'],
    ['Should we go fishing?', 'I can get a boat.', 'I’ll bring breakfast.'],
];

function dialogue(topic, first, second) {
    const [question, reply, evidence] = scenes[topic];
    if (first.awake && !second.awake) return [question, reply, evidence];
    if (first.awake) return [question, 'I noticed that too. Tell me more.', evidence];
    return errands[topic];
}

export class Town {
    constructor(seed = 42) {
        this.rng = random(seed);
        this.people = Array.from({ length: SIZE }, (_, id) => ({
            id,
            name: names[id % 32] + ' ' + families[id >> 5],
            job: (id * 7) % 16,
            trait: Math.floor(this.rng() * 8),
            awake: id === 0,
            history: [],
        }));
        this.count = 1;
        this.rounds = [];
        this.nextDay();
    }

    nextDay() {
        this.day = this.rounds.length + 1;
        const pool = this.people.slice(1);
        for (let i = pool.length - 1; i > 0; --i) {
            const j = Math.floor(this.rng() * (i + 1));
            [pool[i], pool[j]] = [pool[j], pool[i]];
        }
        // Keep the clockmaker in the square. Shuffle everyone else, including the partner.
        pool.unshift(this.people[0]);
        // Repair repeats without retrying the whole shuffle. Each member rules
        // out at most 29 other pairs, leaving plenty of valid swaps among 127.
        const met = (a, b) => a.history.some((m) => m.other === b.id);
        for (let i = 0; i < SIZE; i += 2) {
            const a = pool[i],
                b = pool[i + 1];
            if (!met(a, b)) continue;
            for (let j = 0; j < SIZE; j += 2) {
                if (i === j || met(a, pool[j + 1]) || met(b, pool[j])) continue;
                [pool[i + 1], pool[j + 1]] = [pool[j + 1], b];
                break;
            }
        }
        this.pairs = [];
        for (let i = 0; i < SIZE; i += 2) {
            let a = pool[i],
                b = pool[i + 1];
            if (!a.awake && b.awake) [a, b] = [b, a];
            const topic = i === 0 ? (this.day - 1) % scenes.length : Math.floor(this.rng() * scenes.length);
            const pair = { a, b, topic, lines: dialogue(topic, a, b) };
            this.pairs.push(pair);
            a.pair = b.pair = pair;
        }
    }

    // Resolve from the same morning snapshot. Never use a newly converted
    // resident to influence another decision in the current round.
    resolve(recording) {
        if (this.rounds.length === this.day) return this.rounds.at(-1);
        let gained = 0,
            lost = 0;
        for (const { a, b, topic } of this.pairs) {
            const mixed = a.awake !== b.awake;
            const everyday = !a.awake && !b.awake;
            const strength = (p) => (p.trait === 4 ? 0.12 : 0) + (p.trait === 7 ? 0.06 : 0);
            const openness = (p) => [0.08, -0.15, -0.05, 0.1, 0, -0.12, 0.15, 0.04][p.trait];
            // The preview favors awakening. A recording uses only the stored verdicts.
            const changeB = recording
                ? Object.hasOwn(recording.changes, b.id)
                : mixed && this.rng() < 0.76 + strength(a) + openness(b);
            const changeA = recording
                ? a.id !== 0 && Object.hasOwn(recording.changes, a.id)
                : mixed && a.id !== 0 && this.rng() < 0.16 + strength(b) + openness(a);
            for (const [p, other, change] of [
                [a, b, changeA],
                [b, a, changeB],
            ]) {
                const before = p.awake;
                if (change) p.awake = !before;
                if (change && p.awake) gained++;
                if (change && !p.awake) lost++;
                p.history.push({
                    day: this.day,
                    before,
                    awake: p.awake,
                    other: other.id,
                    reason: recording
                        ? (recording.changes[p.id] ?? (p.id === 0 ? 'Fixed belief.' : 'No clear change.'))
                        : everyday
                          ? 'Just catching up.'
                          : scenes[topic][p.awake ? 3 : 4],
                    turns: p.pair.turns,
                    lines: p.pair.lines,
                    first: p === a,
                });
            }
        }
        this.count += gained - lost;
        const result = { gained, lost, count: this.count };
        this.rounds.push(result);
        return result;
    }
}
