# 点映厅云端推理代理（Cloud Function Proxy）

把点映厅的「演示模式」升级为「实时推理」：浏览器只发 **8 帧图片**（~300KB），由云函数带着 API key 调用 MLLM，返回结构化报告 JSON。**key 永远只在服务端**。

当前上游（2026-12-17 起）：**DeepSeek 官方 API**（`https://api.deepseek.com/v1`），模型 `deepseek-flash`。
（之前用的 OpenCode Go 网关额度已用完；`cloud/proxy.js` 与 `cloud/proxy_server.js` 的默认 base/model 已切到 DeepSeek，
只有上游 base 含 `opencode` 时才附加 `x-opencode-session` 头，DeepSeek 直连不需要该头。）

## 文件

| 文件 | 用途 |
|---|---|
| `cloud/proxy.js` | Cloudflare Worker 版本（生产部署用这个） |
| `cloud/proxy_server.js` | Node 本地版（同样的逻辑，本地测试用） |

## 部署（Cloudflare Workers，约 2 分钟）

1. 登录 https://dash.cloudflare.com → Workers & Pages → 打开 `gameclip-sna` Worker
2. 把 `cloud/proxy.js` 全部内容粘贴到代码编辑器 → Deploy
3. Worker 设置 → **Settings → Variables and Secrets**，把这三项改成：
   - `UPSTREAM_BASE` = `https://api.deepseek.com/v1`
   - `UPSTREAM_KEY` = 你的 DeepSeek API key（**Secret 类型**，不要明文）
   - `UPSTREAM_MODEL` = `deepseek-flash`
   - `ALLOW_ORIGIN` = `https://banford74.github.io`（保持）
   - `OPENCODE_SESSION` 可删掉（DeepSeek 直连用不到）
4. 保存后直接访问 `https://gameclip-sna.chuzhaoyin0704.workers.dev` 对应页面即可（`Gameclip-SNA/docs/previewroom.html` 里的 `PROXY_URL` 不需要动）。
   只改环境变量、不重新粘贴代码也能生效：`proxy.js` 本来就全部读 env；但建议连代码一起更新（去掉 opencode 默认值）。

## 本地测试

```powershell
cd <本仓库>
$env:HTTPS_PROXY=""; $env:HTTP_PROXY=""
$env:UPSTREAM_KEY="<DeepSeek key>"                 # 仅测试用，别写进任何文件
node cloud/proxy_server.js                         # 起在 127.0.0.1:8766（默认 DeepSeek 上游）
```

或直接跑 `python _probe/test_proxy_deepseek.py`（起本地代理 + 发 8 帧 + 打印 summary/reaction/latency）。
2026-12-17 本机实测：8 帧 → 见 `_probe/test_proxy_deepseek.py` 输出，返回 `{ok:true, model:"deepseek-flash", prediction:{stance,intensity,trace,comment,summary,reaction}}`。

## 说明

- 模型名不要混用：DeepSeek 官方 API 用 `deepseek-flash`（或 `deepseek-v4-pro`）；OpenCode Go 网关才是 `deepseek-v4.1-flash`，写错会 400。
- 单次请求 ≈ 2–3.5k token（8 帧 512px）；Worker 免费额度 10 万请求/天，足够展台使用。
- 代理自带：CORS、每 IP 每小时 30 次限流（best-effort）、帧数 1–8 校验、payload 上限、JSON 截断修复与 1 次自动重试。
