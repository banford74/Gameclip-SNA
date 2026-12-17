/**
 * 点映厅 Preview Room — 云端推理代理（Cloudflare Worker）
 * 部署：复制本文件到 CF Workers 控制台（或 wrangler deploy），设置环境变量：
 *   UPSTREAM_BASE   https://api.deepseek.com/v1   （DeepSeek 官方 API；默认值）
 *   UPSTREAM_KEY    <你的 key，只放服务端>
 *   UPSTREAM_MODEL  deepseek-flash                （默认值）
 *   ALLOW_ORIGIN    https://banford74.github.io
 *   （可选）OPENCODE_SESSION  仅当上游仍是 OpenCode Go 网关时用；DeepSeek 直连不需要
 *
 * 2026-12-17 上游改用 DeepSeek 官方 API（OpenCode Go 额度用完）：
 *   - 默认 base/model 已改为 https://api.deepseek.com/v1 与 deepseek-flash；
 *   - 只有 base 含 "opencode" 时才附加 x-opencode-session 头（DeepSeek 直连不需要）；
 *   - 旧部署若仍在 Cloudflare Variables 里留着 UPSTREAM_BASE/UPSTREAM_MODEL 的
 *     opencode 值，请改成上面的 DeepSeek 值或直接删除这两项（走默认值）。
 * 前端调用：POST {BASE}/api/predict  body: { frames: [dataURL...], meta: {game, desc, duration} }
 *
 * 2026-12-06 修复：8 帧时模型推理（reasoning_tokens）会耗尽 max_tokens，导致 content 为空、
 * 返回 502 "model did not return JSON"。对策：max_tokens 1024→3500；content 为空时回退
 * reasoning_content；JSON 截断修复；失败自动重试 1 次。
 */

const SYSTEM_PROMPT = [
  "你是短视频情绪分析 Agent。用户会给你一条手机游戏短视频的关键帧（按时间顺序）以及元信息。",
  "你要判断：这条视频发出去后，观众看完的第一反应是什么。",
  "只输出一个 JSON 对象，不要输出任何解释或 Markdown。"
].join("");

const USER_TEMPLATE = (meta, n) => [
  "元信息：",
  "游戏：" + (meta && meta.game || "未知"),
  "标题/描述：" + (meta && meta.desc || "无"),
  "时长：" + (meta && meta.duration || "未知") + "s",
  "帧数：" + n + "（f_00 为开头，依次到结尾）",
  "",
  "请输出 JSON，字段：",
  '- stance: "positive" | "mixed" | "negative" | "neutral"',
  "- intensity: 1-5 的整数（情绪强度）",
  '- mixed_type: stance=mixed 时为 "pos_to_neg" | "neg_to_pos" | "interleaved" | "coexist"，否则 null',
  "- trace: 长度为 " + n + " 的数组，逐帧效价 -1.00~1.00（两位小数）",
  '- comment: {"dist": {"positive": 0-1, "neutral": 0-1, "negative": 0-1}, "dominant": "positive|neutral|negative"}',
  '- summary: 一两句话概括视频里实际发生了什么（画面内容：谁/在做什么/什么场景，中文，≤80 字）',
  '- reaction: 一两句话描述观众看完后的第一反应和感受（中文，≤60 字）'
].join("\n");

function cors(origin) {
  return {
    "Access-Control-Allow-Origin": origin || "*",
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Max-Age": "86400"
  };
}

function json(obj, status, origin) {
  return new Response(JSON.stringify(obj), {
    status: status || 200,
    headers: Object.assign({ "Content-Type": "application/json; charset=utf-8" }, cors(origin))
  });
}

// 宽松 JSON 提取：去围栏、从第一个 { 起、逐级回退到最后一个完整 }。
function parseModelJson(text) {
  if (!text) return null;
  var s = String(text).replace(/```json/gi, "").replace(/```/g, "").trim();
  var start = s.indexOf("{");
  if (start < 0) return null;
  var body = s.slice(start);
  try { return JSON.parse(body); } catch (e) { /* fall through */ }
  var end = body.lastIndexOf("}");
  if (end > 0) {
    try { return JSON.parse(body.slice(0, end + 1)); } catch (e2) { /* fall through */ }
  }
  // 括号平衡抢救：逐字符找到第一个配平的位置
  var depth = 0, inStr = false, esc = false;
  for (var i = 0; i < body.length; i++) {
    var c = body[i];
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

var RATE = {}; // 实例内 best-effort 限流

// OpenCode Go 网关要求 x-opencode-session 路由头；没有它上游会 502 MissingSessionID。
// 注意：Workers 的 global scope 禁止随机数/IO，所以 session id 必须在 handler 里惰性生成并缓存
// （曾经在模块顶层调用 crypto.randomUUID()，导致 Deploy 报
//  "Disallowed operation called within global scope"）。
var _sessionCache = null;
function sessionId(env) {
  if (env && env.OPENCODE_SESSION) return env.OPENCODE_SESSION;
  if (!_sessionCache) {
    var rand;
    try {
      rand = (typeof crypto !== "undefined" && crypto.randomUUID)
        ? crypto.randomUUID()
        : String(Math.random()).slice(2);
    } catch (e) {
      rand = String(Date.now());
    }
    _sessionCache = "gameclip-demo-" + rand;
  }
  return _sessionCache;
}

var DEFAULT_BASE = "https://api.deepseek.com/v1";
var DEFAULT_MODEL = "deepseek-flash";

async function callUpstream(base, env, content, maxTokens) {
  var payload = {
    model: (env && env.UPSTREAM_MODEL) || DEFAULT_MODEL,
    messages: [
      { role: "system", content: SYSTEM_PROMPT },
      { role: "user", content: content }
    ],
    max_tokens: maxTokens,
    temperature: 0.2
  };
  var headers = {
    "Content-Type": "application/json",
    "Authorization": "Bearer " + ((env && env.UPSTREAM_KEY) || "")
  };
  if (base.indexOf("opencode") >= 0) headers["x-opencode-session"] = sessionId(env);
  var res = await fetch(base + "/chat/completions", {
    method: "POST",
    headers: headers,
    body: JSON.stringify(payload)
  });
  var data = null;
  try { data = await res.json(); } catch (e) { data = null; }
  return { res: res, data: data, payload: payload };
}

export default {
  async fetch(request, env) {
    const origin = (env && env.ALLOW_ORIGIN) || "*";
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: cors(origin) });
    }
    const url = new URL(request.url);
    if (request.method !== "POST" || !url.pathname.endsWith("/api/predict")) {
      return json({ ok: false, error: "not found" }, 404, origin);
    }

    // 限流：每 IP 每小时 30 次（实例内，重启归零，best-effort）
    var ip = request.headers.get("CF-Connecting-IP") || "anon";
    var now = Date.now();
    RATE[ip] = (RATE[ip] || []).filter(function (t) { return now - t < 3600 * 1000; });
    if (RATE[ip].length >= 30) return json({ ok: false, error: "rate limited" }, 429, origin);
    RATE[ip].push(now);

    let body;
    try { body = await request.json(); } catch (e) { return json({ ok: false, error: "bad json" }, 400, origin); }
    var frames = body && body.frames;
    if (!Array.isArray(frames) || frames.length < 1 || frames.length > 8) {
      return json({ ok: false, error: "frames: 1-8 required" }, 400, origin);
    }
    var content = [];
    var total = 0;
    for (var i = 0; i < frames.length; i++) {
      var f = String(frames[i] || "");
      if (f.indexOf("data:image") !== 0) f = "data:image/jpeg;base64," + f;
      total += f.length;
      if (f.length > 400000) return json({ ok: false, error: "frame too large" }, 413, origin);
      content.push({ type: "image_url", image_url: { url: f } });
    }
    if (total > 2200000) return json({ ok: false, error: "payload too large" }, 413, origin);
    content.unshift({ type: "text", text: USER_TEMPLATE((body && body.meta) || {}, frames.length) });

    var base = (env.UPSTREAM_BASE || DEFAULT_BASE).replace(/\/$/, "");
    var lastErr = null;
    for (var attempt = 0; attempt < 2; attempt++) {
      var r;
      try {
        r = await callUpstream(base, env, content, 3500);
      } catch (e) {
        lastErr = { status: 502, obj: { ok: false, error: "upstream unreachable" } };
        continue;
      }
      var data = r.data;
      if (!r.res.ok) {
        var msg = (data && data.error && data.error.message) || ("upstream " + r.res.status);
        return json({ ok: false, error: String(msg).slice(0, 200) }, 502, origin);
      }
      var msg0 = data && data.choices && data.choices[0] && data.choices[0].message;
      var text = msg0 && msg0.content;
      // 推理模型可能把内容写进 reasoning_content（或 content 为空时）
      if ((!text || !String(text).trim()) && msg0 && msg0.reasoning_content) {
        text = msg0.reasoning_content;
      }
      var pred = parseModelJson(text);
      if (pred && typeof pred === "object") {
        return json({ ok: true, prediction: pred, model: r.payload.model }, 200, origin);
      }
      var usage = (data && data.usage) || {};
      lastErr = {
        status: 502,
        obj: {
          ok: false,
          error: "model did not return JSON",
          finish_reason: data && data.choices && data.choices[0] && data.choices[0].finish_reason,
          completion_tokens: usage.completion_tokens,
          reasoning_tokens: (usage.completion_tokens_details && usage.completion_tokens_details.reasoning_tokens) || 0,
          raw: String(text || "").slice(0, 300)
        }
      };
    }
    return json(lastErr.obj, lastErr.status, origin);
  }
};
