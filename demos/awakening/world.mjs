// Offline preview. No language model, transcript upload or secret in this client.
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
    ['Clockmaker', '钟表匠'],
    ['Journalist', '记者'],
    ['Florist', '花匠'],
    ['Astronomer', '天文学家'],
    ['Tailor', '裁缝'],
    ['Archivist', '档案员'],
    ['Baker', '面包师'],
    ['Fisher', '渔夫'],
    ['Teacher', '老师'],
    ['Poet', '诗人'],
    ['Painter', '画家'],
    ['Doctor', '医生'],
    ['Carpenter', '木匠'],
    ['Pilot', '飞行员'],
    ['Farmer', '农夫'],
    ['Engineer', '工程师'],
];
export const traits = [
    ['Curious', '好奇'],
    ['Stubborn', '固执'],
    ['Cautious', '谨慎'],
    ['Dreamy', '爱幻想'],
    ['Persuasive', '善辩'],
    ['Skeptical', '多疑'],
    ['Trusting', '轻信'],
    ['Observant', '敏锐'],
];

// A scene has a question, an ordinary explanation and two possible readings.
const scenes = [
    [
        ['We live in a simulation.', '我们活在模拟世界里。'],
        ['Prove it.', '你怎么证明？'],
        ['Look. Every watch skipped the same second.', '你看，每一块表都跳过了同一秒。'],
        ['The clocks skipped a second together.', '所有的表同时跳过了一秒。'],
        ['The clocks share a time signal.', '所有钟表都接收同一个报时信号。'],
    ],
    [
        ['Do you remember arriving here?', '你还记得自己怎么来到这里的吗？'],
        ['I grew up here, by the river.', '我从小就在河边长大。'],
        ['Then why do we have the same first memory?', '那为什么我们最早的记忆一模一样？'],
        ['Our first memories match exactly.', '我们的第一段记忆完全相同。'],
        ['I still remember growing up here.', '我仍记得在这里长大的日子。'],
    ],
    [
        ['That bird flew the same loop 12 times.', '那只鸟飞了十二遍同样的路线。'],
        ['There’s a nest in the clock tower.', '钟楼上有个鸟窝。'],
        ['Even the falling feather repeats.', '连掉下来的羽毛都在重复。'],
        ['A falling feather played on repeat.', '一根羽毛反复从空中飘落。'],
        ['The bird was guarding a nest.', '那只鸟只是在守着它的窝。'],
    ],
    [
        ['At night the stars look like a grid.', '夜里的星星像一张网格。'],
        ['We draw patterns in everything.', '我们总能从事物中找到规律。'],
        ['Last night a whole row blinked out.', '昨天夜里，一整排星星同时熄灭了。'],
        ['A row of stars switched off at once.', '一整排星星同时熄灭了。'],
        ['We see patterns even in noise.', '我们会在杂乱中看出规律。'],
    ],
    [
        ['The river stops beyond the bridge.', '河水过了桥就不流了。'],
        ['It flows into an underground spring.', '它流进了地下的泉眼。'],
        ['Then why did my boat appear upstream?', '那我的小船怎么又回到了上游？'],
        ['The boat reappeared upstream.', '小船重新出现在上游。'],
        ['The current goes underground.', '水流转入了地下。'],
    ],
    [
        ['Every day we meet in pairs. Why?', '我们每天都两两相遇。为什么？'],
        ['It’s a small town. We like to talk.', '小镇就这么大，大家都喜欢聊天。'],
        ['All 256 of us, at exactly the same time?', '整整 256 个人，分秒不差？'],
        ['All 128 meetings start together.', '128 场会面同时开始。'],
        ['Meeting up is a town tradition.', '相约碰面是小镇的传统。'],
    ],
    [
        ['Have you seen the edge of town?', '你见过小镇的边界吗？'],
        ['Just trees and mountains. Why?', '只有树和山。怎么了？'],
        ['I walked east and came back from the west.', '我一直往东走，却从西边回来了。'],
        ['The road circles back on itself.', '道路的尽头连着起点。'],
        ['It’s easy to get lost in the woods.', '森林里很容易迷路。'],
    ],
    [
        ['The rain froze in midair yesterday.', '昨天的雨停在了半空。'],
        ['It barely rained. You were dreaming.', '昨天没下多少雨。你在做梦吧。'],
        ['I touched a drop. It was square.', '我碰了一滴。它是方形的。'],
        ['The raindrops were square.', '雨滴是方形的。'],
        ['It could have been a dream.', '也许只是一场梦。'],
    ],
];

function dialogue(topic, first, second) {
    const [question, reply, evidence] = scenes[topic];
    if (first.awake && !second.awake) return [question, reply, evidence];
    if (first.awake) return [question, ['I noticed that too. Tell me more.', '我也发现了。继续说。'], evidence];
    return [question, reply, ['You’re right. I’m overthinking it.', '说得对，可能是我想多了。']];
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
    resolve() {
        if (this.rounds.length === this.day) return this.rounds.at(-1);
        let gained = 0,
            lost = 0;
        for (const { a, b, topic } of this.pairs) {
            const mixed = a.awake !== b.awake;
            const strength = (p) => (p.trait === 4 ? 0.12 : 0) + (p.trait === 7 ? 0.06 : 0);
            const openness = (p) => [0.08, -0.15, -0.05, 0.1, 0, -0.12, 0.15, 0.04][p.trait];
            // Deliberately biased for a short visual demo, not an experiment.
            const wakes = mixed && this.rng() < 0.76 + strength(a) + openness(b);
            const sleeps = mixed && a.id !== 0 && this.rng() < 0.16 + strength(b) + openness(a);
            for (const [p, other, change] of [
                [a, b, sleeps],
                [b, a, wakes],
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
                    reason: scenes[topic][p.awake ? 3 : 4],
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
