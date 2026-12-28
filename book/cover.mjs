// 표지: 층 6개는 6부, 노드 28개는 28장을 뜻한다. 단위는 mm(B5 182x257)
const parts = [ // 아래에서 위로 [이름, 장 개수, 강조할 노드]
  ['딥러닝 기초', 7, 0], ['이미지, 시계열, 텍스트', 6, 1], ['머신러닝', 3, 1],
  ['PyTorch', 3, 1], ['LLM 애플리케이션', 5, 3], ['FuriosaAI NPU', 4, 3],
];
const L = 74, R = 162, BOTTOM = 220, STEP = 21.5;
const pos = parts.map(([, n], r) => Array.from({ length: n }, (_, k) => {
  const w = (R - L) * (n === 3 ? .62 : 1);
  return [(L + R) / 2 - w / 2 + (w * k) / (n - 1), BOTTOM - r * STEP];
}));
const line = (a, b, extra) => `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" ${extra}/>`;
let g = '';
for (let r = 0; r < 5; r++) for (const a of pos[r]) for (const b of pos[r + 1]) g += line(a, b, 'stroke="#fff" stroke-opacity=".3" stroke-width=".22"');
for (let r = 0; r < 5; r++) g += line(pos[r][parts[r][2]], pos[r + 1][parts[r + 1][2]], 'stroke="#ff7a45" stroke-width="1.1" stroke-linecap="round"');
pos.forEach((row, r) => row.forEach(([x, y], k) => {
  const on = k === parts[r][2], fill = on ? '#ff7a45' : '#1d3fbe', st = `fill="${fill}" stroke="${on ? '#ff7a45' : '#fff'}" stroke-width=".55"`;
  if (r < 5) { g += `<circle cx="${x}" cy="${y}" r="${on ? 3 : 2.5}" ${st}/>`; return; }
  const h = 3.6; // 6부는 칩 모양
  for (const d of [-1.9, 0, 1.9]) for (const s of [-1, 1]) {
    const c = `stroke="${on ? '#ff7a45' : '#fff'}" stroke-width=".55"`;
    g += line([x + d, y + s * h], [x + d, y + s * (h + 1.5)], c) + line([x + s * h, y + d], [x + s * (h + 1.5), y + d], c);
  }
  g += `<rect x="${x - h}" y="${y - h}" width="${2 * h}" height="${2 * h}" rx=".7" ${st}/>`;
}));
parts.forEach(([name], r) => {
  const y = BOTTOM - r * STEP;
  g += `<text x="20" y="${y - .6}" class="no">${r + 1}부</text><text x="20" y="${y + 4.2}" class="part">${name}</text>`;
});

export const cover = `<div class="cover"><svg viewBox="0 0 182 257" xmlns="http://www.w3.org/2000/svg">
<rect width="182" height="257" fill="#1d3fbe"/>${g}
<text x="19.3" y="42" class="title">노드 하나에서</text><text x="19.3" y="68" class="title">NPU까지</text>
<text x="20" y="83" class="sub">케라스와 PyTorch로 배우는 딥러닝</text>
<text x="20" y="90" class="sub">그리고 RAG와 에이전트, NPU 서빙</text>
<text x="20" y="243" class="by">lmszz114 지음</text></svg></div>`;
