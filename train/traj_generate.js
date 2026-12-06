// Corpus-wide emotion-trajectory generator: 8 frames -> traj[8](-1..1) + turn/turn_index/irony
// Usage: node train/traj_generate.js [--limit N] [--conc 8] [--model deepseek-v4.1-flash] [--resume] [--tiers target,long_tail]
// Output: train/dataset/trajectories.jsonl (appended per record, resumable) + train/dataset/trajectories.csv (matrix, readable and comparable)
const fs = require('fs');
const path = require('path');
const { endpoint, chatJSON } = require(path.join(__dirname, '..', 'Gameclip-SNA', 'scripts', 'llm_endpoints.js'));

const ROOT = path.join(__dirname, '..');
const CLIPS = path.join(ROOT, 'Gameclip-SNA', 'data', 'clips.csv');
const LABELS = path.join(ROOT, '_probe', 'live_labels.csv');
const BOARD = 'D:/ua_data/feed_meta_board.jsonl';
const FRAMES_DIR = 'D:/ua_data/frames_v2';
const OUT_DIR = path.join(__dirname, 'dataset');
const OUT_JSONL = path.join(OUT_DIR, 'trajectories.jsonl');
const OUT_CSV = path.join(OUT_DIR, 'trajectories.csv');

function arg(name, dflt) {
  const i = process.argv.indexOf('--' + name);
  if (i < 0) return dflt;
  const v = process.argv[i + 1];
  if (!v || v.startsWith('--')) return true;
  return v;
}
const LIMIT = parseInt(arg('limit', 0), 10) || 0;
const CONC = parseInt(arg('conc', 8), 10);
const MODEL = String(arg('model', 'deepseek-v4.1-flash'));
const RESUME = !!arg('resume', false);
const TIERS = String(arg('tiers', 'target,long_tail')).split(',');

function key() {
  if (process.env.OPENCODE_API_KEY) return process.env.OPENCODE_API_KEY;
  const p = path.join(process.env.USERPROFILE || 'C:/Users/12275', '.dsh', '.credentials.yaml');
  return fs.readFileSync(p, 'utf8').match(/^\s*OPENCODE_API_KEY:\s*(\S+)\s*$/m)[1];
}
process.env.OPENCODE_API_KEY = key();

// ---- CSV read/write (clips.csv contains quoted embedded JSON) ----
function parseCSV(txt) {
  const rows = [];
  let row = [], cell = '', q = false;
  for (let i = 0; i < txt.length; i++) {
    const c = txt[i];
    if (q) {
      if (c === '"') { if (txt[i + 1] === '"') { cell += '"'; i++; } else q = false; }
      else cell += c;
    } else {
      if (c === '"') q = true;
      else if (c === ',') { row.push(cell); cell = ''; }
      else if (c === '\n') { row.push(cell); rows.push(row); row = []; cell = ''; }
      else if (c === '\r') { /* skip */ }
      else cell += c;
    }
  }
  if (cell.length || row.length) { row.push(cell); rows.push(row); }
  return rows;
}
function normDate(ts) {
  if (!ts) return null;
  const d = new Date(Number(ts) * 1000);
  if (isNaN(d)) return null;
  return new Date(d.getTime() + 8 * 3600 * 1000).toISOString().slice(0, 10);
}
function yearOf(dateStr) { return dateStr ? Number(dateStr.slice(0, 4)) : null; }

// ---- Load data ----
const rows = parseCSV(fs.readFileSync(CLIPS, 'utf8').replace(/^\uFEFF/, ''));
const head = rows[0];
const idx = Object.fromEntries(head.map((h, i) => [h.trim(), i]));
const clips = rows.slice(1).filter(r => r.length > 5).map(r => {
  const o = {};
  head.forEach((h, i) => { o[h.trim()] = r[i]; });
  return o;
});

const board = new Map();
for (const line of fs.readFileSync(BOARD, 'utf8').split('\n')) {
  if (!line.trim()) continue;
  try { const o = JSON.parse(line); if (o.aweme_id) board.set(String(o.aweme_id), o); } catch (e) { }
}

// Human stance labels (deduplicated, keeping the latest)
const labels = new Map();
const lrows = parseCSV(fs.readFileSync(LABELS, 'utf8').replace(/^\uFEFF/, ''));
const lhead = lrows[0].map(h => h.trim());
for (const r of lrows.slice(1)) {
  const o = {}; lhead.forEach((h, i) => { o[h] = (r[i] || '').trim(); });
  const cid = o.clip_id, a = o.annotator;
  if (!cid || cid === '__probe__' || a === 'test' || a === 'probe') continue;
  const prev = labels.get(cid);
  if (!prev || (o.annotated_at || '') >= (prev.annotated_at || '')) labels.set(cid, o);
}

// Tier classification (same logic as portfolio/eval/tiers.py)
const LONG_TAIL_GAMES = new Set(['逆水寒手游']);
function tierOf(c) {
  const flag = (c.flag || '').trim();
  if (flag) return 'out_of_scope';
  const b = board.get(c.clip_id) || {};
  const date = normDate(b.create_time);
  const y = yearOf(date);
  if (y !== null && y < 2026) return 'out_of_scope';
  const digg = b.digg;
  if (digg != null && digg < 1000) return 'long_tail';
  if (LONG_TAIL_GAMES.has(c.game)) return 'long_tail';
  return 'target';
}

const wantTiers = new Set(TIERS);
const todo = [];
for (const c of clips) {
  const t = tierOf(c);
  if (!wantTiers.has(t)) continue;
  const dir = path.join(FRAMES_DIR, c.clip_id);
  if (!fs.existsSync(dir)) continue;
  const frames = fs.readdirSync(dir).filter(f => /\.(jpg|jpeg|png)$/i.test(f)).sort();
  if (frames.length < 4) continue;
  todo.push({ clip_id: c.clip_id, game: c.game, tier: t, frames: frames.slice(0, 8).map(f => path.join(dir, f)), label: labels.get(c.clip_id) || null, digg: (board.get(c.clip_id) || {}).digg ?? null });
}

// --manifest: extra crawl list (new videos not in clips.csv); tier is recorded as new_crawl
if (arg('manifest')) {
  const mpath = arg('manifest');
  const seen = new Set(todo.map(x => x.clip_id));
  const mlines = fs.readFileSync(mpath, 'utf8').split('\n').filter(l => l.trim());
  for (const line of mlines) {
    let o;
    try { o = JSON.parse(line); } catch (e) { continue; }
    const cid = String(o.aweme_id || '');
    if (!cid || seen.has(cid)) continue;
    const dir = path.join(FRAMES_DIR, cid);
    if (!fs.existsSync(dir)) continue;
    const frames = fs.readdirSync(dir).filter(f => /\.(jpg|jpeg|png)$/i.test(f)).sort();
    if (frames.length < 4) continue;
    todo.push({
      clip_id: cid, game: o.game || '?', tier: 'new_crawl',
      frames: frames.slice(0, 8).map(f => path.join(dir, f)),
      label: labels.get(cid) || null, digg: o.digg ?? null,
    });
    seen.add(cid);
  }
}

// resume: skip already-generated entries
let done = new Set();
if (RESUME && fs.existsSync(OUT_JSONL)) {
  for (const line of fs.readFileSync(OUT_JSONL, 'utf8').split('\n')) {
    if (!line.trim()) continue;
    try { done.add(JSON.parse(line).clip_id); } catch (e) { }
  }
  console.log('resume: 已有', done.size, '条');
}
const queue = todo.filter(x => !done.has(x.clip_id));
const work = LIMIT ? queue.slice(0, LIMIT) : queue;
console.log(`候选 ${todo.length}，已完成 ${done.size}，本次处理 ${work.length}，模型 ${MODEL}，并发 ${CONC}`);

const PROMPT = (n) => [
  `你是短视频情绪分析员。下面按时间顺序给出同一个视频的 ${n} 张关键帧（第1张最早，第${n}张最晚）。`,
  '请判断视频内容本身的情绪效价（valence）随时间的变化。看的是内容表达的情绪，不是评论区反应。',
  '刻度：+1.0=强烈正向（喜悦/爽感/温暖/燃/甜），0=中性（陈述/平淡/无明显情绪），-1.0=强烈负向（悲伤/愤怒/恐惧/失望/尴尬/压抑）。',
  '要求：',
  `1) v：长度 ${n} 的数组，依次对应 ${n} 帧，取值 -1.00~1.00，保留两位小数。`,
  '2) turn：整体是否有情绪转折，只能是 none / pos_to_neg / neg_to_pos / interleaved。',
  `3) turn_index：转折主要发生在第几帧（1-${n}）；无转折填 0。`,
  '4) irony：是否反讽（明褒暗贬或明贬暗褒），0 或 1。',
  '5) note：不超过 20 字说明依据。',
  '只输出一个 JSON 对象，不要任何其他文字：{"v":[...],"turn":"none","turn_index":0,"irony":0,"note":""}'
].join('\n');

function dataURL(fp) {
  const ext = /\.png$/i.test(fp) ? 'png' : 'jpeg';
  return `data:image/${ext};base64,` + fs.readFileSync(fp).toString('base64');
}
function parseObj(txt) {
  if (!txt) return null;
  let s = String(txt).trim().replace(/^```(?:json)?/i, '').replace(/```$/, '').trim();
  const a = s.indexOf('{'), b = s.lastIndexOf('}');
  if (a < 0 || b < a) return null;
  try { return JSON.parse(s.slice(a, b + 1)); } catch (e) { return null; }
}

// Resample all curves to 8 buckets (videos have 5–8 frames; keeps matrix columns aligned and comparable)
function resample8(v) {
  const n = 8;
  if (v.length === n) return v.slice();
  if (v.length === 1) return new Array(n).fill(v[0]);
  const out = [];
  for (let i = 0; i < n; i++) {
    const pos = (i * (v.length - 1)) / (n - 1);
    const lo = Math.floor(pos), hi = Math.min(v.length - 1, lo + 1), f = pos - lo;
    out.push(v[lo] * (1 - f) + v[hi] * f);
  }
  return out;
}

// Derive the turn type from the curve (same source as mixed_type, to avoid the model contradicting itself)
function deriveTurn(v) {
  const thr = 0.15;
  const signs = v.map(x => (x > thr ? 1 : x < -thr ? -1 : 0));
  const seq = [];
  for (const s of signs) if (s !== 0 && (seq.length === 0 || seq[seq.length - 1] !== s)) seq.push(s);
  if (seq.length <= 1) return 'none';
  if (seq.length >= 4) return 'interleaved';
  return seq[0] > 0 ? 'pos_to_neg' : 'neg_to_pos';
}

// Derive mixed_type from the curve (when both signs occur, use their order)
function mixedType(v, turn) {
  const pos = v.some(x => x > 0.15), neg = v.some(x => x < -0.15);
  if (!pos || !neg) return 'none';
  if (turn === 'interleaved') return 'interleaved';
  const firstSign = v.find(x => Math.abs(x) > 0.15);
  const lastSign = [...v].reverse().find(x => Math.abs(x) > 0.15);
  if (firstSign > 0 && lastSign < 0) return 'pos_to_neg';
  if (firstSign < 0 && lastSign > 0) return 'neg_to_pos';
  return 'interleaved';
}

const ep = endpoint(MODEL);
const ts = new Date().toISOString();
fs.mkdirSync(OUT_DIR, { recursive: true });
const outFd = fs.openSync(OUT_JSONL, 'a');

let n = 0, fails = 0, tokIn = 0, tokOut = 0;
const t0 = Date.now();
const results = [];
const pending = [];
let cursor = 0;

async function worker() {
  while (cursor < work.length) {
    const item = work[cursor++];
    const content = [{ type: 'text', text: PROMPT(item.frames.length) }];
    for (const f of item.frames) content.push({ type: 'image_url', image_url: { url: dataURL(f) } });
    let rec = null;
    for (let attempt = 0; attempt < 3 && !rec; attempt++) {
      try {
        const r = await chatJSON(ep, {
          messages: [{ role: 'user', content }],
          max_tokens: 300,
          temperature: 0,
          reasoning_effort: 'none',
        }, 120000);
        const u = r.usage || {};
        tokIn += u.prompt_tokens || 0; tokOut += u.completion_tokens || 0;
        const obj = parseObj(r.choices?.[0]?.message?.content);
        if (obj && Array.isArray(obj.v) && obj.v.length === item.frames.length) {
          const v = resample8(obj.v.map(x => Math.max(-1, Math.min(1, Number(x) || 0))));
          rec = {
            clip_id: item.clip_id, game: item.game, tier: item.tier,
            digg: item.digg,
            stance_human: item.label ? item.label.stance : null,
            v: v.map(x => +x.toFixed(2)),
            mean: +(v.reduce((s, a) => s + a, 0) / v.length).toFixed(3),
            delta: +(v[v.length - 1] - v[0]).toFixed(3),
            turn: obj.turn || 'none',
            turn_index: (() => {
              const ti = Number(obj.turn_index) || 0;
              const n0 = item.frames.length;
              if (!ti || n0 === 8) return ti;
              return Math.max(1, Math.min(8, Math.round(1 + ((ti - 1) * 7) / Math.max(1, n0 - 1))));
            })(),
            irony: Number(obj.irony) ? 1 : 0,
            note: String(obj.note || '').slice(0, 40),
            frames: item.frames.length,
            model: MODEL, generated_at: ts,
          };
          rec.turn_model = rec.turn;            // the model's self-reported turn (kept for reference)
          rec.turn = deriveTurn(v);             // derived from the curve for consistency with mixed_type
          rec.turn_index = rec.turn === 'none' ? 0 : rec.turn_index;
          rec.mixed_type = mixedType(v, rec.turn);
          fs.writeSync(outFd, JSON.stringify(rec) + '\n');
          results.push(rec);
        }
      } catch (e) {
        const msg = String(e && e.message || e);
        if (/429|rate_limit|rate limit/i.test(msg) && attempt < 2) {
          // Rate-limit backoff: 8s / 24s, to avoid saturating the whole batch
          await new Promise(r => setTimeout(r, 8000 * (attempt + 1) * 3));
          continue;
        }
        if (attempt === 2) { fails++; console.log('FAIL', item.clip_id, msg.slice(0, 80)); }
      }
    }
    n++;
    if (n % 20 === 0) {
      const el = Math.round((Date.now() - t0) / 1000);
      console.log(`[${n}/${work.length}] ${el}s  ${Math.round(n / Math.max(el, 1) * 60)} 条/分  fails=${fails}  tok=${tokIn}/${tokOut}`);
    }
  }
}

(async () => {
  await Promise.all(Array.from({ length: CONC }, worker));
  fs.closeSync(outFd);

  // Rebuild the CSV matrix (reading all records)
  const recs = new Map();
  for (const line of fs.readFileSync(OUT_JSONL, 'utf8').split('\n')) {
    if (!line.trim()) continue;
    try { const o = JSON.parse(line); recs.set(o.clip_id, o); } catch (e) { }
  }
  const all = [...recs.values()];
  const cols = ['clip_id', 'game', 'tier', 'digg', 'stance_human', 't1', 't2', 't3', 't4', 't5', 't6', 't7', 't8', 'mean', 'delta', 'turn', 'turn_index', 'mixed_type', 'irony', 'note'];
  const lines = [cols.join(',')];
  for (const r of all.sort((a, b) => a.clip_id.localeCompare(b.clip_id))) {
    const row = [r.clip_id, r.game, r.tier, r.digg ?? '', r.stance_human || '',
      ...r.v.map(x => x.toFixed(2)), r.mean.toFixed(3), r.delta.toFixed(3), r.turn, r.turn_index, r.mixed_type, r.irony, '"' + (r.note || '').replace(/"/g, '""') + '"'];
    lines.push(row.join(','));
  }
  fs.writeFileSync(OUT_CSV, lines.join('\n') + '\n');

  // Distribution stats
  const dist = {};
  for (const r of all) { dist[r.stance_human || '-'] = dist[r.stance_human || '-'] || { n: 0, mean: 0 }; dist[r.stance_human || '-'].n++; dist[r.stance_human || '-'].mean += r.mean; }
  for (const k of Object.keys(dist)) dist[k].mean = +(dist[k].mean / dist[k].n).toFixed(3);
  const mixedDist = {};
  for (const r of all) mixedDist[r.mixed_type] = (mixedDist[r.mixed_type] || 0) + 1;
  const summary = {
    total: all.length, fails, elapsed_s: Math.round((Date.now() - t0) / 1000),
    tokens_in: tokIn, tokens_out: tokOut, model: MODEL,
    mean_by_stance: dist, mixed_type_dist: mixedDist,
    irony_count: all.filter(r => r.irony).length,
    turn_dist: all.reduce((m, r) => (m[r.turn] = (m[r.turn] || 0) + 1, m), {}),
  };
  fs.writeFileSync(path.join(OUT_DIR, 'trajectories_summary.json'), JSON.stringify(summary, null, 2));
  console.log('\n=== DONE ===');
  console.log(JSON.stringify(summary, null, 2));
})().catch(e => { console.error('FATAL', e); process.exit(1); });
