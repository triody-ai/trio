// A small pixel-art atlas drawn once at map resolution. Coordinates are in
// world pixels. Buildings use the midpoint of the front step as their origin.
import { random, CYCLE } from './world.mjs';

export const W = 1760,
    H = 1250;
const cx = W / 2,
    cy = H / 2;
const ink = '#382c41',
    wood = '#784137',
    cream = '#ffe6ad';
let c, rng;
const n = (max) => Math.floor(rng() * max);
const pick = (a) => a[n(a.length)];
const rect = (x, y, w, h, color) => {
    c.fillStyle = color;
    c.fillRect(Math.round(x), Math.round(y), Math.round(w), Math.round(h));
};
function oval(x, y, w, h, color) {
    for (let j = -h; j <= h; j++) {
        const k = Math.round(w * Math.sqrt(1 - (j / (h + 0.3)) ** 2));
        rect(x - k, y + j, 2 * k + 1, 1, color);
    }
}
function line(x, y, u, v, color, size = 1) {
    const length = Math.max(1, Math.abs(x - u), Math.abs(y - v));
    for (let i = 0; i <= length; ++i)
        rect(x + ((u - x) * i) / length, y + ((v - y) * i) / length, size, size, color);
}
function local(x, y, fn) {
    c.save();
    c.translate(x, y);
    fn();
    c.restore();
}
export function surface(w, h) {
    const el = document.createElement('canvas');
    el.width = w;
    el.height = h;
    return el.getContext('2d');
}
function shadow(x, y, w, h) {
    oval(x + 3, y + 2, w, h, '#26354e3a');
}

function ground() {
    rect(0, 0, W, H, '#95cc5b');
    for (let i = 0; i < 5100; ++i) {
        const x = n(W),
            y = n(H),
            r = n(25) + 4;
        oval(x, y, r, Math.floor(r / 2), pick(['#a3d65e', '#86c65a', '#b2dc68', '#8ccc5c', '#7cbc56']));
    }
    for (let i = 0; i < 61000; ++i) {
        const x = n(W),
            y = n(H);
        const color = pick(['#6fb453', '#bcea78', '#c8e870', '#7abc4f']);
        rect(x, y, n(4) + 1, 1, color);
        if (n(6) === 0) {
            rect(x - 1, y - 1, 1, 1, color);
            rect(x + 1, y - 2, 1, 2, color);
            rect(x + 3, y - 1, 1, 1, color);
        }
    }
}

function path(x, y, w, h) {
    rect(x, y, w, h, '#e8b872');
    rect(x + 1, y + 1, w - 2, h - 2, '#f6ce89');
    for (let i = 0; i < (w + h) / 2; i++) {
        const a = x + n(w),
            b = y + n(h);
        rect(a, y + n(2) - 1, 2 + n(4), 2, '#f6ce89');
        rect(a, y + h - n(2) - 1, 2 + n(4), 2, '#f6ce89');
        rect(x + n(3) - 2, b, 2, 3, '#f6ce89');
        rect(x + w - n(3), b, 2, 3, '#f6ce89');
    }
    for (let i = 0; i < (w * h) / 18; ++i) {
        rect(x + n(w), y + n(h), n(4) + 1, 1, pick(['#eebd79', '#ffe09a', '#e3ae71', '#ffda95']));
    }
}
function plaza(x, y, w, h) {
    oval(x, y, w + 2, h + 2, '#ab8065');
    oval(x, y, w + 1, h + 1, '#ffebbe');
    oval(x, y, w, h, '#d29c79');
    for (let j = -h; j < h; j += 5) {
        const width = Math.floor(Math.sqrt(1 - ((j + 2) / h) ** 2) * w);
        for (let k = -width - n(6); k < width; k += 10) {
            const a = Math.max(-width, k),
                len = Math.min(width, k + 9) - a;
            if (len < 2) continue;
            rect(x + a, y + j, len, 4, pick(['#efd09f', '#ffdba0', '#f6c28d', '#f1c796', '#ffdfa9']));
            rect(x + a + 1, y + j, len - 1, 1, '#ffe2b3');
        }
    }
}

function river(map, x, width) {
    let offset = 0;
    for (let y = 0; y < H; y++) {
        if (y % 4 === 0) offset = Math.round(6 * Math.sin(y / 31) + 3 * Math.sin(y / 12));
        const w = width + Math.round(4 * Math.sin(y / 27));
        const a = x + offset - w;
        for (const [margin, color] of [
            [6, '#689748'],
            [4, '#a96947'],
            [2, '#d09959'],
            [0, '#427f85'],
            [-2, '#95f4dc'],
            [-4, '#54d9d2'],
            [-8, '#35bdcf'],
            [-14, '#32acd1'],
        ]) {
            rect(a - margin, y, (w + margin) * 2, 1, color);
        }
        if (n(2) === 0) rect(a + n(2 * w), y, 2 + n(6), 1, pick(['#78e9e0', '#59cdda', '#a3f3e9']));
        if (n(7) === 0) map.ripples.push([a + 3 + n(2 * w - 10), y]);
        if (n(16) === 0) {
            const edge = pick([a - 5, a + 2 * w + 4]);
            rect(edge, y - 3, 2, 4, '#559245');
            rect(edge + 2, y - 2, 1, 3, '#8fc754');
        }
    }
    for (let j = -2; j <= 2; j++) {
        const y = cy + j * 224,
            start = x - width - 18,
            size = 2 * width + 36;
        rect(start, y - 14, size, 38, '#23365155');
        rect(start, y - 15, size, 33, ink);
        for (let i = 0; i < size - 4; i += 5) {
            rect(start + i + 2, y - 14, 5, 30, wood);
            rect(start + i + 2, y - 14, 4, 28, pick(['#cf8650', '#de9254', '#d58a47']));
            rect(start + i + 2, y - 14, 1, 28, '#ffbd76');
            rect(start + i + 4, y - 8 + n(10), 1, 6, '#be6e43');
        }
        for (const t of [y - 19, y + 10]) fence(start, t, size, true);
    }
}

function fence(x, y, width, bridge = false) {
    rect(x, y + 5, width, 3, wood);
    rect(x, y + 5, width, 1, '#f2bc72');
    for (let i = 0; i <= width; i += bridge ? 18 : 7) {
        rect(x + i - 1, y + 1, 5, 11, '#623c37');
        rect(x + i, y, 3, 10, '#d48648');
        rect(x + i, y, 3, 2, '#ffdb91');
        rect(x + i, y + 2, 1, 7, '#f2b870');
    }
}

const leaves = [
    ['#215050', '#296445', '#3a9146', '#6ab943', '#a3d84f', '#d1ec68'],
    ['#1b4a50', '#1e6450', '#257e49', '#42a54c', '#76c850', '#a8e45b'],
    ['#344641', '#467135', '#689435', '#91bc39', '#bada49', '#f5ef79'],
    ['#653954', '#a64f6b', '#d96483', '#f894a0', '#ffb3b3', '#ffe2c5'],
];
function crown(x, y, r, p) {
    oval(x, y, r, r - 1, p[0]);
    oval(x, y - 1, r - 1, r - 2, p[1]);
    oval(x - 1, y - 3, r - 2, r - 3, p[2]);
    oval(x - 2, y - 4, r - 3, r - 4, p[3]);
    oval(x - 2, y - 6, r - 4, Math.max(1, r - 6), p[4]);
    for (let i = 0; i < r * 2; i++) {
        const a = n(r * 2 - 6) - r + 3,
            b = n(r) - Math.round(r / 2);
        if (a * a + b * b > r * r * 0.65) continue;
        rect(x + a, y + b - 2, 2 + n(2), 2, p[b < -2 ? 5 : b < 1 ? 4 : 2]);
    }
}
function tree(x, y, size = 1, p = pick(leaves.slice(0, 3))) {
    shadow(x, y, 16 * size, 5 * size);
    rect(x - 4, y - 21, 8, 22, '#48303a');
    rect(x - 3, y - 12, 5, 12, '#8f5235');
    rect(x - 2, y - 10, 2, 9, '#c0793f');
    rect(x - 7, y - 1, 14, 2, '#4b3b36');
    const r = 10 * size;
    oval(x, y - 23 * size, 18 * size, 15 * size, p[0]);
    for (const [a, b] of [
        [-9, -22],
        [8, -22],
        [0, -17],
        [-6, -30],
        [6, -30],
        [0, -37],
    ]) {
        crown(x + a * size, y + b * size, r, p);
    }
}
function flowers(x, y, count = 15) {
    const palette = pick([
        ['#ff855b', '#fff198'],
        ['#ffffff', '#ffb8b0'],
        ['#e074bd', '#fff4f1'],
    ]);
    for (let i = 0; i < count; i++) {
        const a = x + n(30) - 15,
            b = y + n(11) - 5;
        rect(a - 1, b, 3, 3, '#519349');
        rect(a, b - 1, 2, 2, pick(palette));
        rect(a + 1, b, 1, 1, '#ffe876');
    }
}
const roofs = [
    ['#723340', '#a84039', '#c6533d', '#e36943', '#fa9154', '#ffb869'],
    ['#343653', '#354c68', '#426580', '#56839b', '#76a5b4', '#b0d5cb'],
    ['#3d3d58', '#325465', '#327279', '#3e9390', '#61bdab', '#8ed6b1'],
    ['#723839', '#a24a31', '#d67237', '#e39039', '#ffb446', '#ffd777'],
    ['#563753', '#684766', '#885477', '#a16b89', '#c88997', '#f4a7a3'],
];
function roof(x, y, w, h, p, tip = 0) {
    for (let i = 0; i < h; i++) {
        const a = Math.round((h - i) * tip),
            l = x + a,
            width = w - 2 * a;
        if (width <= 0) continue;
        rect(l - 2, y + i, width + 4, 1, ink);
        rect(l, y + i, width, 1, p[i % 5 === 4 ? 1 : i % 5 === 0 ? 4 : 3]);
        for (let j = l + (Math.floor(i / 5) % 2) * 4; j < l + width - 3; j += 8) {
            rect(j, y + i, 1, 1, p[2]);
            if (i % 5 === 1) rect(j + 1, y + i, 5, 1, p[4]);
        }
        rect(l, y + i, 2, 1, p[5]);
        rect(l + width - 2, y + i, 2, 1, p[1]);
    }
    rect(x - 2, y + h, w + 4, 3, ink);
    rect(x, y + h, w, 1, p[0]);
}
function windowPane(map, x, y, w = 10, h = 12) {
    rect(x - 2, y - 2, w + 4, h + 5, wood);
    rect(x - 1, y - 1, w + 2, h + 2, ink);
    rect(x, y, w, h, '#41748a');
    rect(x, y + 3, w, h - 3, '#6ab4be');
    rect(x, y + 3, 2, 4, '#c4e8d0');
    rect(x + w / 2 - 1, y, 2, h, wood);
    rect(x, y + 5, w, 1, wood);
    rect(x - 3, y + h + 1, w + 6, 2, cream);
    const t = c.getTransform();
    map.lights.push([x + t.e, y + t.f, w, h]);
}
function house(map, x, y, kind, p, w = 72) {
    const a = w / 2,
        tower = kind === 'tower',
        shop = kind === 'shop',
        mill = kind === 'mill';
    const h = tower ? 48 : 28 + n(2) * 5;
    shadow(x, y, a + 6, 7);
    local(x, y, () => {
        for (let k = 0; k < 12; k++) rect(-a + k, -h + k, w + 3, h + 1, '#432d480c');
        rect(-a, -h, w, h + 1, ink);
        rect(-a + 2, -h, w - 4, h - 2, '#e3b476');
        rect(-a + 3, -h + 6, w - 6, h - 12, cream);
        rect(-a + 2, -6, w - 4, 5, '#b48269');
        for (let i = -a + 3; i < a - 2; i += 7) rect(i, -6, 6, 3, '#dfb08b');
        for (const u of [-a + 2, -10, 7, a - 5]) {
            rect(u, -h, 4, h - 4, wood);
            rect(u, -h, 1, h - 4, '#b46741');
        }
        rect(-a, -h + 2, w, 3, '#955437');
        rect(-a + 2, -h + 5, w - 4, 4, '#85433754');
        if (tower) {
            rect(-a, -23, w, 3, wood);
            for (const u of [-a + 10, a - 20]) windowPane(map, u, -39);
        }
        for (const u of [-a + 9, a - 19]) windowPane(map, u, -19);
        rect(-8, -20, 16, 20, ink);
        rect(-6, -19, 12, 19, '#9e5235');
        for (let i = -5; i <= 5; i += 3) rect(i, -18, 1, 18, '#c67b48');
        rect(2, -10, 2, 2, '#ffe063');
        rect(-10, 0, 20, 2, '#9b6950');
        rect(-11, 2, 22, 2, '#f8d399');
        if (!tower && !mill) {
            rect(a - 18, -h - 32, 10, 25, ink);
            rect(a - 17, -h - 31, 8, 24, '#b06a4d');
            rect(a - 19, -h - 33, 12, 4, wood);
            rect(a - 18, -h - 33, 10, 2, '#ffc888');
            map.smoke.push([x + a - 14, y - h - 34]);
        }
        roof(-a - 4, -h - 23, w + 8, 23, p, 0.52);
        rect(-a + 7, -h - 24, w - 14, 2, p[5]);
        if (shop) {
            for (let i = -a + 2; i < a - 4; i += 6) {
                const red = (i + a - 2) % 12 === 0;
                rect(i, -h + 1, 6, 8, red ? '#f1554b' : '#ffedbd');
                rect(i, -h + 9, 6, 3, red ? '#b83a3b' : '#dfaa7d');
            }
        } else if (tower) {
            rect(-17, -92, 34, 65, ink);
            rect(-15, -91, 30, 62, '#e7ae60');
            rect(-12, -91, 24, 62, cream);
            rect(-18, -63, 36, 4, wood);
            rect(-17, -62, 34, 1, '#ffd38a');
            windowPane(map, -5, -52, 10, 16);
            oval(0, -77, 12, 12, ink);
            oval(0, -77, 10, 10, '#ffbd5a');
            oval(0, -77, 9, 9, '#ffefbd');
            map.clock = [x, y - 77];
            roof(-21, -124, 42, 32, p, 0.6);
            rect(-1, -137, 2, 16, wood);
            rect(0, -136, 15, 7, '#bc3336');
            rect(1, -136, 10, 6, '#ff6147');
            oval(0, -138, 2, 2, '#ffe66c');
        } else if (mill) {
            roof(-a, -h - 44, w, 42, p, 0.76);
            map.mills.push([x, y - h - 8]);
        } else {
            rect(-10, -h - 15, 20, 16, wood);
            rect(-8, -h - 14, 16, 15, cream);
            roof(-13, -h - 27, 26, 13, p, 0.94);
            windowPane(map, -4, -h - 11, 8, 8);
        }
    });
}
function lamp(map, x, y) {
    shadow(x, y, 5, 2);
    rect(x - 1, y - 18, 3, 19, ink);
    rect(x - 3, y - 2, 7, 3, ink);
    rect(x - 4, y - 24, 9, 9, ink);
    rect(x - 3, y - 23, 7, 6, '#ffd262');
    rect(x - 2, y - 23, 3, 6, '#fff3ba');
    rect(x - 2, y - 26, 5, 2, ink);
    rect(x, y - 28, 1, 2, ink);
    map.lights.push([x - 3, y - 23, 7, 6]);
}
function fountain(x, y) {
    shadow(x, y, 26, 10);
    oval(x, y, 25, 12, '#654e54');
    oval(x, y - 2, 24, 11, '#c59272');
    oval(x, y - 4, 24, 11, '#fff0c3');
    oval(x, y - 4, 21, 9, '#317692');
    oval(x, y - 3, 20, 8, '#64dcdf');
    oval(x, y - 2, 16, 6, '#49c4d4');
    rect(x - 4, y - 18, 8, 17, '#98666a');
    rect(x - 3, y - 17, 5, 15, '#f2d59b');
    oval(x, y - 14, 11, 5, '#996767');
    oval(x, y - 16, 11, 4, '#ffedbd');
    oval(x, y - 16, 9, 3, '#72e8f1');
    rect(x - 1, y - 23, 3, 8, '#f1fffb');
}

function market(x, y) {
    shadow(x, y, 24, 5);
    for (let a = -21; a < 23; a += 40) rect(x + a, y - 26, 3, 27, wood);
    rect(x - 24, y - 10, 48, 11, wood);
    for (let i = -23; i <= 20; i += 4) rect(x + i, y - 8, 3, 8, '#c57b40');
    rect(x - 23, y - 10, 46, 2, '#ffd27d');
    for (let i = 0; i < 3; i++) {
        const a = x - 21 + i * 15;
        rect(a, y - 16, 14, 6, wood);
        for (let k = 0; k < 8; k++) {
            const u = a + 2 + (k % 4) * 3,
                v = y - 16 + Math.floor(k / 4) * 3;
            oval(u, v, 2, 2, ['#ef4545', '#8cc536', '#ffab2d'][i]);
            rect(u, v - 1, 1, 1, cream);
        }
    }
    rect(x - 26, y - 34, 52, 13, ink);
    for (let i = 0; i < 10; i++) {
        const a = x - 25 + i * 5;
        rect(a, y - 33, 5, 11, i % 2 ? '#f95343' : '#ffedc6');
        rect(a, y - 23, 5, 4, i % 2 ? '#ba343c' : '#dfa97d');
        rect(a + 1, y - 19, 3, 1, wood);
    }
}
function farm(x, y) {
    for (let j = 0; j < 4; j++) {
        rect(x - 27, y + j * 9, 54, 8, '#995c36');
        rect(x - 26, y + j * 9 + 1, 52, 6, '#c57e43');
        for (let i = 0; i < 6; i++) {
            const a = x - 23 + i * 9,
                b = y + j * 9;
            oval(a, b, 4, 4, '#487641');
            oval(a - 1, b - 1, 3, 3, '#73b834');
            rect(a - 2, b - 3, 2, 2, '#b6ec60');
            oval(a + 2, b + 1, 2, 2, j % 2 ? '#f55036' : '#ffae20');
            rect(a + 1, b, 2, 1, '#ffe782');
        }
    }
}
function park(x, y) {
    tree(x - 19, y - 2);
    tree(x + 14, y - 9, 1, leaves[3]);
    flowers(x - 7, y + 2);
    rect(x - 13, y + 11, 26, 10, wood);
    for (let i = 0; i < 3; i++) rect(x - 12, y + 11 + i * 4, 24, 2, '#ec9b58');
    rect(x - 11, y + 21, 2, 3, ink);
    rect(x + 9, y + 21, 2, 3, ink);
}

// Open meeting spots on each block, clear of buildings and tree canopies.
function block(map, i, j) {
    const x = cx + i * 320,
        y = cy + j * 224,
        center = !i && !j;
    const emit = (Y, draw) => map.props.push({ y: Y, draw });
    const add = (a, b) => map.spots.push([x + a, y + b]);
    if (center) add(-44, 28);
    else add(-46 + n(16), 22 + n(10));
    add((center ? -108 : -94) + n(5), -6 + n(8));
    add(87 + n(6), -8 + n(8));
    add(43 + n(8), 23 + n(6));
    add(-1 + n(3), (j === -1 && i === 0 ? 47 : 80) + n(5));
    if (j === 0 && i !== 0 && i !== -2) add(-5, 8);
    const leftBank = i === 1 || i === -1;
    const rightBank = i === 0 || i === -2;
    if (center) plaza(x, y + 2, 82, 47);
    else if (n(4) === 0) plaza(x, y, 48, 36);
    if (center) emit(y + 2, () => fountain(x, y + 2));
    for (const side of [-1, 1]) {
        const a = x + side * 95;
        const top = center ? 0 : n(5),
            bottom = center ? (side > 0 ? 3 : 0) : n(5);
        if (top < 3) path(a - 9, y - 51, 18, 46);
        if (bottom < 3) path(a - 9, y + 4, 18, 93);
        const h = y - 46 - n(6);
        const style = center ? 'shop' : pick(['shop', 'house', 'house', 'mill']);
        const p = center ? roofs[side < 0 ? 0 : 1] : pick(roofs);
        if (top === 4) emit(h, () => park(a, h - 20));
        else if (top === 3) emit(h, () => farm(a, h - 37));
        else if (top === 2) emit(h, () => market(a, h - 4));
        else emit(h, () => house(map, a, h, style, p, 68));
        if (bottom === 4) emit(y + 80, () => farm(a, y + 51));
        else if (bottom === 3) emit(y + 85, () => market(a, y + 82));
        else if (bottom === 2) emit(y + 80, () => park(a, y + 62));
        else if (!center || side === 1) {
            const style2 = pick(['shop', 'house', 'house']);
            emit(y + 102, () => house(map, a, y + 102, style2, pick(roofs), 64));
        } else {
            emit(y + 94, () => house(map, a, y + 94, 'mill', roofs[2], 62));
        }
        for (const a of [x + side * 37, x + side * 122]) {
            flowers(a, y - 30);
            flowers(a, y + 32);
        }
        fence(a - 35, y - 38, 21);
        fence(a + 13, y - 38, 21);
        fence(a - 35, y + 94, 21);
        fence(a + 13, y + 94, 21);
        if (!(side < 0 ? leftBank : rightBank)) {
            for (let k = 0; k < 6; k++) {
                if (k === 2 || k === 3) continue;
                const t = y - 88 + k * 37 + n(9);
                emit(t, () => tree(x + side * (134 + n(13)), t));
            }
        }
        const tx = x + side * 45;
        emit(y - 42, () => tree(tx, y - 42, 1, center ? leaves[3] : pick(leaves)));
        emit(y + 87, () => tree(tx, y + 87, 1, pick(leaves)));
        if (n(2) || center) emit(y - 25, () => lamp(map, x + side * 62, y - 25));
        emit(y + 60, () => lamp(map, x + side * 33, y + 54));
        for (const b of [-60, 66, 93]) {
            flowers(x + side * 31, y + b);
            crown(x + side * 32, y + b, 7, pick(leaves.slice(0, 3)));
        }
    }
    if (center || (j !== 1 && n(3) === 1)) {
        emit(y - 58, () => house(map, x, y - 58, center ? 'tower' : 'house', center ? roofs[0] : pick(roofs), 64));
    } else {
        for (let k = 0; k < 4; ++k) {
            const b = y - 46 - n(60);
            emit(b, () => tree(x + n(40) - 20, b));
        }
        fence(x - 20, y - 41, 42);
        flowers(x, y - 33);
    }
    if (center)
        for (const side of [-1, 1]) {
            const left = x + (side < 0 ? -127 : 21);
            emit(y - 39, () => {
                for (let i = 0; i < 107; i++) {
                    const b = y - 88 + Math.floor(11 * Math.sin((i / 106) * Math.PI));
                    rect(left + i, b, 1, 1, ink);
                    if (i % 12 === 5)
                        for (let z = 0; z < 5; z++) {
                            rect(
                                left + i + z,
                                b + 1 + z,
                                9 - 2 * z,
                                1,
                                ['#ff5746', '#ffe089', '#48cfbf'][Math.floor(i / 12) % 3]
                            );
                        }
                }
            });
        }
}

export function buildMap() {
    rng = random(993);
    c = surface(W, H);
    const map = { image: c.canvas, spots: [], props: [], lights: [], ripples: [], smoke: [], mills: [] };
    ground();
    for (let i = -2; i <= 2; i++) {
        const x = cx + i * 320,
            y = cy + i * 224;
        path(x - 14, 0, 28, H);
        path(0, y - 13, W, 26);
    }
    block(map, 0, 0);
    for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) if (i || j) block(map, i, j);
    for (let i = 0; i < 3; i++) {
        for (let x = 0; x < W; x += 21) {
            tree(x, n(40) + 40);
            tree(x, H - n(57));
        }
        for (let y = 0; y < H; y += 19) {
            tree(n(64), y);
            tree(W - n(67), y);
        }
    }
    river(map, cx + 160, 26);
    river(map, cx - 480, 21);
    map.props.sort((a, b) => a.y - b.y).forEach((item) => item.draw());
    delete map.props;
    return map;
}

const outfits = [
    '#f34848',
    '#4596e6',
    '#f99d26',
    '#1ca095',
    '#a279df',
    '#f47b93',
    '#4873bd',
    '#7ebd42',
    '#df613b',
    '#f6dfaf',
];
const hair = [
    '#a44236',
    '#553137',
    '#78432e',
    '#eb9a39',
    '#394460',
    '#895687',
    '#9d603e',
    '#51464c',
    '#ece2d3',
    '#584234',
];
export function character(id) {
    rng = random((id + 3) * 83151);
    c = surface(20, 24);
    const color = id ? pick(outfits) : outfits[0],
        locks = id ? pick(hair) : '#e32b39';
    const skin = id ? pick(['#f4ae7a', '#ca815d', '#ffce98', '#ffe0a9', '#e8a071']) : '#ffcf93';
    const style = id ? n(6) : 6;
    const box = (x, y, w, h, col) => {
        rect(x - 1, y - 1, w + 2, h + 2, ink);
        rect(x, y, w, h, col);
    };
    box(6, 20, 2, 3, '#674449');
    box(12, 20, 2, 3, '#674449');
    if (style === 1) box(3, 7, 13, 11, locks);
    box(5, 14, 10, 5, color);
    box(6, 14, 8, 7, color);
    rect(6, 19, 8, 2, '#45295255');
    rect(5, 17, 1, 2, skin);
    rect(14, 17, 1, 2, skin);
    rect(11, 16, 1, 3, '#fff2b0');
    box(4, 5, 12, 9, locks);
    box(6, 3, 8, 3, locks);
    rect(4, 5, 12, 4, locks);
    rect(6, 8, 10, 6, skin);
    rect(6, 14, 8, 1, skin);
    rect(6, 8, 10, 1, '#85413850');
    rect(9, 10, 1, 3, ink);
    rect(14, 10, 1, 3, ink);
    rect(7, 12, 2, 1, '#ef8c71');
    rect(9, 7, 2, 2, locks);
    rect(6, 5, 5, 1, '#ffffff55');
    if (style === 0) {
        box(3, 4, 14, 3, color);
        rect(5, 3, 9, 1, color);
        rect(3, 7, 15, 1, cream);
    } else if (style === 2) {
        box(7, 1, 5, 3, locks);
        rect(7, 4, 5, 1, color);
    } else if (style === 3) {
        box(4, 4, 12, 3, '#ffc25d');
        box(2, 7, 16, 1, '#ffe27b');
        rect(4, 5, 12, 1, '#c46a45');
    } else if (style === 4) {
        rect(7, 9, 9, 1, ink);
        rect(8, 10, 3, 2, '#6b8395');
        rect(13, 10, 3, 2, '#6b8395');
    } else if (style === 5) {
        box(3, 5, 3, 3, color);
        rect(4, 6, 1, 1, cream);
    } else if (style === 6) {
        rect(2, 6, 3, 8, ink);
        rect(3, 6, 2, 7, color);
        rect(4, 4, 3, 4, color);
        rect(6, 2, 8, 4, color);
        rect(6, 3, 6, 1, '#ff9182');
        rect(3, 14, 12, 3, ink);
        rect(4, 14, 10, 2, '#fd3d3c');
        rect(1, 15, 5, 2, ink);
        rect(2, 15, 4, 1, color);
        rect(4, 17, 3, 4, color);
    }
    return c.canvas;
}

function glow(r, g, b) {
    c = surface(100, 100);
    const light = c.createRadialGradient(50, 50, 0, 50, 50, 50);
    light.addColorStop(0, `rgba(${r},${g},${b},0.9)`);
    light.addColorStop(0.3, `rgba(${r},${g},${b},0.46)`);
    light.addColorStop(1, `rgba(${r},${g},${b},0)`);
    rect(0, 0, 100, 100, light);
    return c.canvas;
}

function windmill(x, y, t) {
    for (let k = 0; k < 4; k++) {
        const sin = Math.sin(t + (k * Math.PI) / 2),
            cos = Math.cos(t + (k * Math.PI) / 2);
        for (let i = 0; i < 30; i++) {
            const a = x + cos * i,
                b = y + sin * i;
            if (i > 9) line(a, b, a - sin * 6, b + cos * 6, i % 7 === 0 ? '#b67751' : '#ffeccc', 2);
            rect(a, b, 2, 2, wood);
        }
    }
    oval(x, y, 4, 4, wood);
    oval(x, y, 2, 2, '#ffd069');
}
function air(map, t, night, visible, minutes, dusk) {
    const [u, v] = map.clock;
    for (const [period, r] of [
        [720, 5],
        [60, 7],
    ]) {
        const angle = (2 * Math.PI * minutes) / period;
        line(u, v, u + Math.sin(angle) * r, v - Math.cos(angle) * r, ink, 2);
    }
    for (const [x, y] of map.ripples) {
        if (!visible(x, y)) continue;
        const a = (t * 1.5 + x + y) % 4;
        rect(x, y + a, 1 + Math.sin(a * 1.5) * 2, 1, '#c7fff3');
    }
    for (const [x, y] of map.smoke) {
        if (!visible(x, y)) continue;
        for (let j = 0; j < 3; j++) {
            const d = (t * 6 + j * 8 + x) % 24,
                r = Math.floor(2 + d / 6);
            c.globalAlpha = (1 - d / 24) * 0.55;
            oval(x + Math.sin(d / 5) * 3 + d / 3, y - d - 2, r, r, '#fffae9');
        }
    }
    c.globalAlpha = 1;
    for (const [x, y] of map.mills) if (visible(x, y)) windmill(x, y, t * 0.65);
    for (let i = 0; i < 16; i++) {
        const a = (t * 1.4 + i / 8) % 1;
        rect(cx + (i % 2 ? 1 : -1) * a * 14, cy - 19 + 42 * a * a - 28 * a, 2, 2, i % 3 ? '#ceffff' : '#65dffb');
    }
    if (dusk > 0) {
        c.globalAlpha = dusk * 0.32;
        rect(0, 0, W, H, '#ff764c');
        c.globalAlpha = 1;
    }
    if (night > 0) {
        c.globalAlpha = night;
        rect(0, 0, W, H, '#122261aa');
        c.globalCompositeOperation = 'lighter';
        for (const [x, y, w, h] of map.lights) {
            if (!visible(x, y)) continue;
            c.drawImage(map.gold, x + w / 2 - 28, y + h / 2 - 28, 56, 56);
            c.globalCompositeOperation = 'source-over';
            rect(x, y, w, h, '#ffdc72');
            if (w > 7) {
                rect(x + w / 2 - 1, y, 2, h, '#75442e');
                rect(x, y + 5, w, 1, '#75442e');
            }
            c.globalCompositeOperation = 'lighter';
        }
        c.globalCompositeOperation = 'source-over';
        c.globalAlpha = 1;
    }
    for (let i = 0; i < 730; i++) {
        const x = ((i * 239) % W) + Math.sin(i + t) * 9,
            y = ((i * 181) % H) + Math.cos(i * 65 + t / 2) * 8;
        if (!visible(x, y)) continue;
        if (night > 0.35) {
            c.globalAlpha = Math.max(0, Math.sin(t * 2 + i));
            rect(x, y, 2, 2, '#fff67d');
            c.drawImage(map.gold, x - 5, y - 5, 12, 12);
            c.globalAlpha = 1;
        } else if (i % 6 === 0) {
            rect(x, y, 1, 2, wood);
            rect(x - 2, y - Math.sin(t * 10 + i), 2, 2, '#fff9dc');
            rect(x + 1, y - Math.sin(t * 10 + i), 2, 2, '#fff9dc');
        }
    }
}
function eye(x, y) {
    const red = '#ff3939';
    rect(x - 4, y - 2, 9, 5, ink);
    rect(x - 6, y - 1, 13, 3, ink);
    rect(x - 3, y - 3, 7, 7, ink);
    rect(x - 3, y - 1, 7, 3, red);
    rect(x - 4, y, 9, 1, red);
    rect(x - 2, y - 2, 5, 5, red);
    rect(x - 1, y - 1, 3, 3, ink);
    rect(x, y - 1, 1, 1, 'white');
}
function dots(x, y, t) {
    rect(x - 7, y - 4, 15, 9, ink);
    rect(x - 8, y - 3, 17, 7, ink);
    rect(x - 7, y - 3, 15, 7, '#fffce5');
    rect(x - 1, y + 4, 3, 2, ink);
    rect(x, y + 3, 1, 2, '#fffce5');
    for (let k = 0; k < 3; k++) rect(x - 5 + k * 4, y - 1 - Number(Math.floor(t * 4) % 3 === k), 2, 2, ink);
}

export function art() {
    const map = buildMap();
    map.gold = glow(255, 146, 39);
    map.red = glow(255, 23, 40);
    map.nodes = ['#d4e5e7', '#ff3434'].map((color) => {
        c = surface(20, 20);
        oval(10, 10, 9, 9, ink);
        oval(10, 10, 7, 7, color);
        return c.canvas;
    });
    map.actors = Array.from({ length: 256 }, (_, i) => character(i));
    return map;
}

export function place(map, town, time, animate = true, cycle = CYCLE) {
    // Stage departures on the last stretch of night and arrivals at dawn.
    // Nova stays at the fountain while the other residents change places.
    const leave = animate && town.count <= 128 ? Math.max(0, 1 - (cycle - time) / 1.35) : 0;
    const enter = animate && town.day > 1 ? Math.max(0, 1 - time / 2.2) : 0;
    town.pairs.forEach(({ a, b }, idx) => {
        const [x, y] = map.spots[idx];
        for (const [p, side] of [
            [a, -1],
            [b, 1],
        ]) {
            const distance = p.id === 0 ? 0 : Math.max(leave, enter);
            const stride = Math.round(distance * (idx === 0 ? 34 : 9 + (p.id % 6)));
            p.x = x + side * (13 + stride);
            p.y = y + Math.round(stride * (idx === 0 ? 0.24 : leave > 0 ? 0.18 : -0.12));
            p.walking = distance > 0;
            p.side = side;
            p.departing = leave > 0 && p.id !== 0;
        }
    });
}

// Render at the world's native pixel density, then nearest-neighbor scale.
export function draw(ctx, map, town, view) {
    const { x, y, t, night, lens, selected, hover, phase, burst, speaking, overview } = view;
    c = ctx;
    const scale = view.zoom / view.scale;
    const w = c.canvas.width / scale,
        h = c.canvas.height / scale;
    const visible = (a, b) => Math.abs(a - x) < w / 2 + 42 && Math.abs(b - y) < h / 2 + 42;
    c.save();
    c.scale(scale, scale);
    c.translate(Math.round(w / 2 - x), Math.round(h / 2 - y));
    if (lens) {
        c.fillStyle = '#0c172a';
        c.fillRect(x - w / 2 - 1, y - h / 2 - 1, w + 2, h + 2);
    }
    c.drawImage(map.image, 0, 0);
    if (!lens || !overview) air(map, t, night, visible, view.minutes, view.dusk);
    if (lens) {
        rect(0, 0, W, H, '#06152cce');
        for (let i = 0; i < W; i += 16) rect(i, 0, 1, H, '#65ffe111');
        for (let i = 0; i < H; i += 16) rect(0, i, W, 1, '#65ffe111');
        // Reconnect past changes to the residents' current locations.
        for (const p of town.people) {
            for (const m of p.history) {
                if (m.before === m.awake) continue;
                const q = town.people[m.other];
                const dx = p.x - q.x,
                    dy = p.y - q.y;
                const recent = m.day === town.rounds.length;
                const color = m.awake ? '#ff5848' : '#6bfff1';
                const midX = (p.x + q.x) / 2 + dy * 0.19;
                const midY = (p.y + q.y) / 2 - 10 - dx * 0.13;
                c.globalAlpha = recent ? 0.95 : 0.48;
                c.beginPath();
                c.moveTo(q.x, q.y - 10);
                c.quadraticCurveTo(midX, midY, p.x, p.y - 10);
                c.strokeStyle = color;
                c.lineWidth = recent ? 3 : 1.7;
                c.stroke();
                if (recent) {
                    const a = (t * 0.48 + 0.2 * p.id) % 1,
                        b = 1 - a;
                    const at = (start, mid, end) => b * b * start + 2 * a * b * mid + a * a * end;
                    oval(at(q.x, midX, p.x), at(q.y - 10, midY, p.y - 10), 4, 4, '#ffefbb');
                }
                c.globalAlpha = 1;
            }
        }
        // Short links show today's pairs.
        for (const { a, b } of town.pairs) {
            if (!visible(a.x, a.y)) continue;
            const awake = a.awake || b.awake;
            line(a.x, a.y - 10, b.x, b.y - 10, awake ? '#ff5949' : '#c9eade99', overview ? 3 : 1);
            const u = (t * 0.65 + a.id) % 1;
            rect(a.x + (b.x - a.x) * u, a.y - 11 + (b.y - a.y) * u, 3, 3, awake ? '#ffeb96' : 'white');
        }
    }
    for (const p of town.people) {
        if (!visible(p.x, p.y)) continue;
        const bob = Math.sin(t * 3 + p.id);
        const x = p.x,
            y = p.y + (p.walking ? Math.round(Math.sin(t * 14 + p.id) * 2) : Math.round(bob * 0.65));
        const active = selected === p || hover === p;
        if (lens && overview) {
            c.drawImage(map.nodes[Number(p.awake)], x - 10, y - 20);
            if (p.awake) c.drawImage(map.red, x - 25, y - 35, 50, 50);
            if (!active) continue;
        }
        if (p.awake) {
            c.drawImage(map.red, x - 24, y - 36, 48, 48);
            oval(x, y - 1, 12, 4, '#ffe197');
            oval(x, y - 1, 11, 3, '#ff3d3d');
        } else oval(x, p.y, 9, 3, '#40274357');
        if (active) {
            oval(x, y, 12, 4, '#fffde3');
            oval(x, y, 10, 3, '#f3aa3e');
        }
        c.save();
        c.translate(x, y);
        c.scale(p.departing ? p.side : -p.side, 1);
        c.globalAlpha = 1 - night * (p.awake ? 0 : 0.19);
        c.drawImage(map.actors[p.id], -10, -23);
        c.restore();
        if (p.awake) eye(x, y - 31 + Math.round(bob));
        else if (phase === 'day' && !lens && speaking(p) && (active || (p.id * 13 + Math.floor(t / 3)) % 5 === 0))
            dots(x, y - 30, t);
        else if (phase === 'night' && !lens && p.id % 3 === 0) {
            rect(x - 1, y - 30, 3, 3, '#fbf3ce');
            rect(x - 1, y - 31, 2, 2, '#3c437c');
        }
        const last = p.history.at(-1);
        if (burst > 0 && last && last.before !== last.awake) {
            c.globalAlpha = burst;
            for (let k = 0; k < 20; k++) {
                const a = k * 2.4,
                    r = (1 - burst) * 46;
                rect(x + Math.sin(a) * r, y - 10 + Math.cos(a) * r, 3, 3, p.awake ? '#ff4637' : '#d8feff');
            }
            c.globalAlpha = 1;
        }
    }
    c.restore();
}
