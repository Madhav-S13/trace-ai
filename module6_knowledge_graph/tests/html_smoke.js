// Runs the script embedded in knowledge_graph.html against a tiny fake DOM and clicks every observation dot.
// Usage: node html_smoke.js knowledge_graph.html   -> prints a JSON summary; exits non-zero on any error.
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const blocks = [...html.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)];
const dataBlock = blocks.find(b => /application\/json/.test(b[1]));
const codeBlock = blocks.find(b => !/application\/json/.test(b[1]));
if (!dataBlock || !codeBlock) { console.error("script blocks not found"); process.exit(2); }

class El {
  constructor(tag) { this.tag = tag; this.children = []; this.attrs = {}; this.style = {}; this.listeners = {};
    this._text = ""; this.dataset = {}; this.className = ""; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  appendChild(c) { this.children.push(c); return c; }
  addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text; }
}
const ids = {};
["graph-data", "summary", "notice", "tl", "legend", "details", "thumb"].forEach(i => ids[i] = new El("el:" + i));
ids["graph-data"]._text = dataBlock[2];
const document = {
  getElementById: id => ids[id],
  createElementNS: (ns, tag) => new El(tag),
  createElement: tag => new El(tag),
  createTextNode: t => { const e = new El("#text"); e._text = t; return e; },
};
new Function("document", codeBlock[2])(document);

function walk(e, f) { f(e); e.children.forEach(c => walk(c, f)); }
const circles = []; let rects = 0, lines = 0, texts = 0;
walk(ids["tl"], e => { if (e.tag === "circle") circles.push(e); if (e.tag === "rect") rects++; if (e.tag === "line") lines++; if (e.tag === "text") texts++; });
circles.forEach(c => (c.listeners.click || []).forEach(f => f()));
let detailRows = 0; walk(ids["details"], e => { if (e.tag === "dt") detailRows++; });
const data = JSON.parse(dataBlock[2]);
const nObs = data.graph.nodes.filter(n => n.type === "Observation").length;
const out = { circles: circles.length, observations: nObs, event_rects: rects, lines, texts, detail_rows_after_last_click: detailRows,
              summary: ids["summary"].textContent, notice_present: ids["notice"].textContent.length > 0 };
console.log(JSON.stringify(out));
if (circles.length !== nObs) { console.error("dot count != observation count"); process.exit(3); }
