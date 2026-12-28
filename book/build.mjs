// 사용법: npm install && node build.mjs ch02
// playwright(chromium)가 설치되어 있어야 한다.
import { createRequire } from 'module';
import { readFileSync, writeFileSync, mkdirSync, rmSync } from 'fs';
import { dirname, resolve } from 'path';
import { fileURLToPath, pathToFileURL } from 'url';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';
import katex from 'katex';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const root = dirname(fileURLToPath(import.meta.url));
const ch = process.argv[2] ?? 'ch02';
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

const src = readFileSync(resolve(root, `${ch}.md`), 'utf8');
const title = src.match(/^# (.+)$/m)[1];
const html = `<!doctype html><html lang="ko"><meta charset="utf-8"><title>${title}</title>
<base href="${pathToFileURL(root)}/">
<link rel="stylesheet" href="node_modules/katex/dist/katex.min.css"><link rel="stylesheet" href="style.css">
<body>${md.render(src)}</body></html>`;
const tmp = resolve(root, `.${ch}.html`);
writeFileSync(tmp, html);
mkdirSync(resolve(root, 'pdf'), { recursive: true });
const b = await chromium.launch();
const p = await b.newPage();
await p.goto(pathToFileURL(tmp).href);
await p.evaluate(() => document.fonts.ready);
await p.pdf({
  path: resolve(root, `pdf/${ch}.pdf`), width: '182mm', height: '257mm', printBackground: true, displayHeaderFooter: true,
  outline: true, tagged: true,
  margin: { top: '22mm', bottom: '20mm', left: '22mm', right: '20mm' }, headerTemplate: '<span></span>',
  footerTemplate: `<div style="width:100%;padding:0 20mm 0 22mm;font:8px Pretendard,sans-serif;color:#777;display:flex;justify-content:space-between"><span>${title}</span><span class="pageNumber"></span></div>`,
});
await b.close();
rmSync(tmp);
