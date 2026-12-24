const $ = (id) => document.getElementById(id);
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
