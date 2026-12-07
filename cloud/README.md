# 点映厅云端推理代理（Cloud Function Proxy）

把点映厅的「演示模式」升级为「实时推理」：浏览器只发 **8 帧图片**（~300KB），由云函数带着 API key 调用 MLLM，返回结构化报告 JSON。**key 永远只在服务端**。

当前上游：**OpenCode Go 网关**（`https://opencode.ai/inference/go/openai/v1`），模型 `deepseek-v4.1-flash`。
Go 端点要求请求头带 `x-opencode-session`，否则上游返回 `502 Request is missing x-opencode-session`；
`cloud/proxy.js` 与 `cloud/proxy_server.js` 已自动生成并带上该头（可用 `OPENCODE_SESSION` 环境变量固定）。

## 文件

| 文件 | 用途 |
|---|---|
| `cloud/proxy.js` | Cloudflare Worker 版本（生产部署用这个） |
| `cloud/proxy_server.js` | Node 本地版（同样的逻辑，本地测试用） |

## 部署（Cloudflare Workers，约 2 分钟）

1. 登录 https://dash.cloudflare.com → Workers & Pages → Create → Worker
2. 把 `cloud/proxy.js` 全部内容粘贴进去 → Deploy
3. Worker 设置 → **Settings → Variables and Secrets**，添加：
   - `UPSTREAM_BASE` = `https://opencode.ai/inference/go/openai/v1`
   - `UPSTREAM_KEY` = 你的 OpenCode Go key（**Secret 类型**，不要明文）
   - `UPSTREAM_MODEL` = `deepseek-v4.1-flash`
   - `ALLOW_ORIGIN` = `https://banford74.github.io`
   - （可选）`OPENCODE_SESSION` = 固定会话 id；不设则每个 Worker 实例自动生成
4. 得到形如 `https://precheck.xxx.workers.dev` 的地址
5. 打开 `Gameclip-SNA/docs/precheck.html`，把 `var PROXY_URL = "";` 改成你的 Worker 地址，推送到 GitHub Pages

## 本地测试

```powershell
cd <本仓库>
$env:HTTPS_PROXY=""; $env:HTTP_PROXY=""
$env:UPSTREAM_KEY="oc_sk_..."                     # 仅测试用，别写进任何文件
$env:UPSTREAM_MODEL="deepseek-v4.1-flash"
$env:UPSTREAM_BASE="https://opencode.ai/inference/go/openai/v1"
node cloud/proxy_server.js                        # 起在 127.0.0.1:8766
```

另开一个窗口发测试请求（替换帧路径）：

```powershell
$b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes("Gameclip-SNA/docs/lens/frames/7676341063330784494/f_01.jpg"))
$body = @{ frames=@("data:image/jpeg;base64,$b64"); meta=@{ game="和平精英"; desc="测试"; duration=15 } } | ConvertTo-Json -Depth 4 -Compress
Invoke-RestMethod -Method Post -Headers @{"Content-Type"="application/json"} -Body $body "http://127.0.0.1:8766/api/predict" | ConvertTo-Json -Depth 6
```

也可以直接跑 `node _probe/test_proxy_opencode.js`（起本地代理 + 发 8 帧 + 打印 summary/reaction）。
2026-12-07 本机实测：8 帧 → 17.8s，返回 `{ok:true, model:"deepseek-v4.1-flash", prediction:{stance,intensity,trace,comment,summary,reaction}}`。

## 说明

- OpenCode Go 网关可用模型：`deepseek-v4.1-flash`（订阅额度）；直连 `api.deepseek.com` 时模型名为 `deepseek-flash` / `deepseek-v4-pro`，两者不要混用（会 400）。
- 单次请求 ≈ 2–3.5k token（8 帧 512px）；Worker 免费额度 10 万请求/天，足够展台使用。
- 代理自带：CORS、每 IP 每小时 30 次限流（best-effort）、帧数 1–8 校验、payload 上限、JSON 截断修复与 1 次自动重试。
