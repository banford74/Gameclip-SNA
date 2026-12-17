// 点映厅 Preview Room — 本地测试代理（Node，等价于 cloud/proxy.js 的新逻辑）
// 用法：$env:UPSTREAM_KEY="<DeepSeek key>"; node cloud/proxy_server.js  (默认 8766 端口)
// 环境变量：UPSTREAM_BASE(默认 https://api.deepseek.com/v1) / UPSTREAM_KEY / UPSTREAM_MODEL(默认 deepseek-flash) / PORT
// 2026-12-17 上游默认改为 DeepSeek 官方 API（原 OpenCode Go 额度已用完）；仅当 base 含 "opencode" 时才带 x-opencode-session 头。
const http = require("http");

const SYSTEM_PROMPT = "你是短视频情绪分析 Agent。用户会给你一条手机游戏短视频的关键帧（按时间顺序）以及元信息。你要判断：这条视频发出去后，观众看完的第一反应是什么。只输出一个 JSON 对象，不要输出任何解释或 Markdown。";

function userTemplate(meta, n) {
  meta = meta || {};
  return [
    "元信息：", "游戏：" + (meta.game || "未知"), "标题/描述：" + (meta.desc || "无"),
    "时长：" + (meta.duration || "未知") + "s", "帧数：" + n + "（f_00 为开头，依次到结尾）", "",
    "请输出 JSON，字段：",
    '- stance: "positive" | "mixed" | "negative" | "neutral"',
    "- intensity: 1-5 的整数（情绪强度）",
    '- mixed_type: stance=mixed 时为 "pos_to_neg" | "neg_to_pos" | "interleaved" | "coexist"，否则 null',
    "- trace: 长度为 " + n + " 的数组，逐帧效价 -1.00~1.00（两位小数）",
    '- comment: {"dist": {"positive": 0-1, "neutral": 0-1, "negative": 0-1}, "dominant": "positive|neutral|negative"}',
    "- summary: 一两句话概括视频里实际发生了什么（画面内容：谁/在做什么/什么场景，中文，≤80 字）",
    "- reaction: 一两句话描述观众看完后的第一反应和感受（中文，≤60 字）"
  ].join("\n");
}

function parseModelJson(text) {
  if (!text) return null;
  const s = String(text).replace(/```json/gi, "").replace(/```/g, "").trim();
  const start = s.indexOf("{");
  if (start < 0) return null;
  const body = s.slice(start);
  try { return JSON.parse(body); } catch (e) { /* fall through */ }
  const end = body.lastIndexOf("}");
  if (end > 0) { try { return JSON.parse(body.slice(0, end + 1)); } catch (e2) { /* fall through */ } }
  let depth = 0, inStr = false, esc = false;
  for (let i = 0; i < body.length; i++) {
    const c = body[i];
    if (inStr) {
      if (esc) esc = false;
      else if (c === "\\") esc = true;
      else if (c === '"') inStr = false;
      continue;
    }
    if (c === '"') inStr = true;
    else if (c === "{") depth++;
    else if (c === "}") {
      depth--;
      if (depth === 0) {
        try { return JSON.parse(body.slice(0, i + 1)); } catch (e3) { return null; }
      }
    }
  }
  return null;
}

function send(res, status, obj) {
  res.writeHead(status, { "Content-Type": "application/json; charset=utf-8",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type" });
  res.end(JSON.stringify(obj));
}

const SESSION = process.env.OPENCODE_SESSION || ("gameclip-local-" + require("crypto").randomUUID());

const DEFAULT_BASE = "https://api.deepseek.com/v1";
const DEFAULT_MODEL = "deepseek-flash";

async function callUpstream(base, content, maxTokens) {
  const payload = { model: process.env.UPSTREAM_MODEL || DEFAULT_MODEL,
    messages: [{ role: "system", content: SYSTEM_PROMPT }, { role: "user", content }],
    max_tokens: maxTokens, temperature: 0.2 };
  const headers = { "Content-Type": "application/json",
    "Authorization": "Bearer " + (process.env.UPSTREAM_KEY || "") };
  if (base.indexOf("opencode") >= 0) headers["x-opencode-session"] = process.env.OPENCODE_SESSION || SESSION;
  const r = await fetch(base + "/chat/completions", { method: "POST",
    headers: headers,
    body: JSON.stringify(payload) });
  const data = await r.json().catch(() => null);
  return { res: r, data, payload };
}

const server = http.createServer((req, res) => {
  if (req.method === "OPTIONS") { send(res, 204, {}); return; }
  if (req.method !== "POST" || !req.url.endsWith("/api/predict")) { send(res, 404, { ok: false, error: "not found" }); return; }
  let raw = "";
  req.on("data", c => { raw += c; if (raw.length > 12 * 1024 * 1024) req.destroy(); });
  req.on("end", async () => {
    let body; try { body = JSON.parse(raw || "{}"); } catch (e) { send(res, 400, { ok: false, error: "bad json" }); return; }
    const frames = (body && body.frames) || [];
    if (!Array.isArray(frames) || frames.length < 1 || frames.length > 8) { send(res, 400, { ok: false, error: "frames: 1-8 required" }); return; }
    const content = [{ type: "text", text: userTemplate(body.meta, frames.length) }];
    let total = 0;
    for (let f of frames) {
      f = String(f || "");
      if (f.indexOf("data:image") !== 0) f = "data:image/jpeg;base64," + f;
      total += f.length;
      if (f.length > 400000) { send(res, 413, { ok: false, error: "frame too large" }); return; }
      content.push({ type: "image_url", image_url: { url: f } });
    }
    if (total > 2200000) { send(res, 413, { ok: false, error: "payload too large" }); return; }
    const base = (process.env.UPSTREAM_BASE || DEFAULT_BASE).replace(/\/$/, "");
    let lastErr = null;
    for (let attempt = 0; attempt < 2; attempt++) {
      let r;
      try { r = await callUpstream(base, content, 3500); }
      catch (e) { lastErr = { status: 502, obj: { ok: false, error: "upstream unreachable: " + String(e && e.message || e).slice(0, 120) } }; continue; }
      if (!r.res.ok) {
        const msg = (r.data && r.data.error && r.data.error.message) || ("upstream " + r.res.status);
        send(res, 502, { ok: false, error: String(msg).slice(0, 200) }); return;
      }
      const msg0 = r.data && r.data.choices && r.data.choices[0] && r.data.choices[0].message;
      let text = msg0 && msg0.content;
      if ((!text || !String(text).trim()) && msg0 && msg0.reasoning_content) text = msg0.reasoning_content;
      const pred = parseModelJson(text);
      if (pred && typeof pred === "object") { send(res, 200, { ok: true, prediction: pred, model: r.payload.model }); return; }
      const usage = (r.data && r.data.usage) || {};
      lastErr = { status: 502, obj: { ok: false, error: "model did not return JSON",
        finish_reason: r.data && r.data.choices && r.data.choices[0] && r.data.choices[0].finish_reason,
        completion_tokens: usage.completion_tokens,
        reasoning_tokens: (usage.completion_tokens_details && usage.completion_tokens_details.reasoning_tokens) || 0,
        raw: String(text || "").slice(0, 300) } };
    }
    send(res, lastErr.status, lastErr.obj);
  });
});

const port = parseInt(process.env.PORT || "8766", 10);
server.listen(port, "127.0.0.1", () => console.log("proxy server on http://127.0.0.1:" + port));
