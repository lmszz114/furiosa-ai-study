// 한 장만:       node build.mjs ch02          -> pdf/ch02.pdf
// 여러 장 묶기:  node build.mjs ch01 ch02     -> pdf/book.pdf (표지와 차례 포함)
// 책 전체:       node build.mjs intro $(seq -f 'ch%02g' 1 28) appA appB appC
// 먼저 npm install을 실행한다. playwright(chromium)와 poppler(pdftotext)가 필요하다.
import { createRequire } from 'module';
import { readFileSync, writeFileSync, mkdirSync, rmSync } from 'fs';
import { execFileSync } from 'child_process';
import { dirname, resolve } from 'path';
import { fileURLToPath, pathToFileURL } from 'url';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';
import katex from 'katex';
import { cover, parts } from './cover.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const root = dirname(fileURLToPath(import.meta.url));
const chapters = process.argv.slice(2);
if (!chapters.length) throw new Error('장 이름을 적어야 한다. 예: node build.mjs ch02');
const multi = chapters.length > 1;
const ch = multi ? 'book' : chapters[0];
const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');

const md = new MarkdownIt({ html: true });
md.renderer.rules.fence = (t, i) => {
  const [lang, ...rest] = t[i].info.trim().split(/\s+/);
  const title = rest.join(' ');
  if (lang === 'math') return `<div class="math">${katex.renderToString(t[i].content, { displayMode: true })}</div>`;
  const body = lang && hljs.getLanguage(lang) ? hljs.highlight(t[i].content, { language: lang }).value : esc(t[i].content);
  const cap = lang === 'output' ? '실행 결과' : title;
  const long = t[i].content.split('\n').length > 26; // 긴 코드는 쪽을 넘겨 이어 싣는다
  return `<div class="code ${lang === 'output' ? 'output' : ''} ${long ? 'long' : ''}">${cap ? `<div class="cap">${esc(cap)}</div>` : ''}<pre>${body}</pre></div>`;
};

const src = chapters.map(c => readFileSync(resolve(root, `${c}.md`), 'utf8'));
const footer = multi ? '' : src[0].match(/^# (.+)$/m)[1];
// 코드 블록 안의 # 주석은 제목이 아니므로 먼저 걷어 낸다
const heads = src.flatMap(s => [...s.replace(/^```[\s\S]*?^```/gm, '').matchAll(/^(#{1,2}) (.+)$/gm)].map(m => ({ level: m[1].length, text: m[2] })));
let n = 0;
md.renderer.rules.heading_open = (t, i) => t[i].tag === 'h1' || t[i].tag === 'h2' ? `<${t[i].tag} id="h${n++}">` : `<${t[i].tag}>`;
const body = src.map(s => `<section>${md.render(s)}</section>`).join('');
// 부의 첫 장 앞에 부 이름을 넣는다
const partAt = t => { if (t.startsWith('부록 A.')) return '<p class="part">부록</p>'; let no = 1; for (const [r, [name, k]] of parts.entries()) { if (t.startsWith(`${no}장.`)) return `<p class="part">${r + 1}부 ${name}</p>`; no += k; } return ''; };
const toc = pages => multi ? `<nav class="toc"><p class="toc-title">차례</p>${heads.map((h, i) =>
  `${h.level === 1 ? partAt(h.text) : ''}<a class="l${h.level}" href="#h${i}"><span>${esc(h.text)}</span><i></i><b>${pages[i] ?? '00'}</b></a>`).join('')}</nav>` : '';
const tmp = resolve(root, `.${ch}.html`);
const out = resolve(root, `pdf/${ch}.pdf`);
mkdirSync(resolve(root, 'pdf'), { recursive: true });
const b = await chromium.launch();

async function render(pages) {
  writeFileSync(tmp, `<!doctype html><html lang="ko"><meta charset="utf-8"><title>${footer || '노드 하나에서 NPU까지'}</title>
<base href="${pathToFileURL(root)}/">
<link rel="stylesheet" href="node_modules/katex/dist/katex.min.css"><link rel="stylesheet" href="style.css"><style>@page { @bottom-left { content: "${footer}"; } }</style>
<body>${multi ? cover : ''}${toc(pages)}${body}</body></html>`.replace(/href="#/g, `href="${pathToFileURL(tmp).href}#`));
  const p = await b.newPage();
  await p.goto(pathToFileURL(tmp).href);
  await p.evaluate(() => document.fonts.ready);
  await p.pdf({
    path: out, preferCSSPageSize: true, printBackground: true, outline: true, tagged: true,
  });
  await p.close();
}

await render([]);
if (multi) { // 한 번 찍어 제목이 놓인 쪽을 찾고 차례에 채워 다시 찍는다
  const squash = s => s.replace(/\s/g, '');
  const text = execFileSync('pdftotext', ['-layout', out, '-'], { encoding: 'utf8' }).split('\f').map(squash);
  let from = text.findIndex((s, i) => i > 1 && s.includes(squash(heads[0].text)));
  const pages = heads.map(h => {
    const at = text.findIndex((s, i) => i >= from && s.includes(squash(h.text)));
    if (at < 0) throw new Error(`차례에 넣을 제목을 찾지 못했다: ${h.text}`);
    from = at;
    return at + 1;
  });
  await render(pages);
}
await b.close();
rmSync(tmp);
