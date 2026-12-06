"""Serve minfer as a public OpenAI-compatible demo on Modal (scale to zero).

    modal deploy deploy/modal_app.py

Two functions share one app:

- ``MinferServer`` (GPU, one L40S, at most one container): runs ``minfer serve`` with
  Qwen2.5-7B-Instruct on localhost and relays HTTP requests to it through a Modal method.
  It has no public URL, so nothing can start the GPU container except the frontend below.
  Weights and JIT caches live in a Modal volume; a cold start loads them from the volume
  instead of the Hub.

- ``frontend`` (CPU, public): serves the demo page at ``/`` and proxies
  ``/v1/chat/completions`` and ``/v1/completions`` to the GPU container — after enforcing
  the demo's cost guards. Page loads, crawlers and health checks never touch the GPU.

Cost guards (all enforced in the frontend, before the GPU is woken):

- at most ``DAILY_MAX`` generation requests per UTC day across all visitors, persisted in
  a Modal Dict so restarts don't reset it;
- at most ``RATE_MAX`` generation requests per ``RATE_WINDOW`` seconds per client IP;
- ``max_tokens`` clamped to ``MAX_TOKENS_CAP``; request bodies capped at ``MAX_BODY`` bytes;
  prompts capped by the engine's ``--max-model-len``.

With one container, a 180 s idle window and the daily cap, worst-case GPU time is bounded:
200 × (cold start + generation + idle window) — see the README's demo section.

    from openai import OpenAI
    client = OpenAI(base_url="https://<workspace>--minfer-demo.modal.run/v1", api_key="-")
"""

import json
import subprocess
import time
from collections.abc import AsyncIterator, Generator
from pathlib import Path
from typing import Any

import modal

REPO = Path(__file__).resolve().parent.parent
REMOTE = "/root/minfer"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
GPU = "L40S"
ENGINE_PORT = 8001
ENGINE_ARGS = ["--max-num-seqs", "16", "--max-model-len", "4096"]
# ``deploy`` is excluded so demo-page edits don't invalidate the image's uv-sync layer.
IGNORE = [".git", ".venv*", "**/__pycache__", "bench", "tests", "deploy", ".ruff_cache"]

DAILY_MAX = 200  # generation requests per UTC day, all visitors together
RATE_MAX = 6  # generation requests per client IP ...
RATE_WINDOW = 60.0  # ... per this many seconds
MAX_TOKENS_CAP = 512  # hard ceiling on tokens generated per request
MAX_BODY = 32_768  # bytes of request body (bounds prompt length with margin)
SCALEDOWN_SECONDS = 180  # idle time before the GPU container stops

LIMIT_MESSAGE = (
    f"The public demo is capped at {DAILY_MAX} requests per day across all visitors, and "
    "today's budget is used up. It resets at midnight UTC. To run minfer yourself, see "
    "https://github.com/visshbala21/minfer#readme"
)

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "ninja-build")
    .pip_install("uv==0.13.4", "httpx==0.28.1", "huggingface-hub==2.4.0")
    .env(
        {
            "HF_HOME": "/cache/hf",
            "FLASHINFER_CACHE_DIR": "/cache/jit/flashinfer",
            "TRITON_CACHE_DIR": "/cache/jit/triton",
            "UV_LINK_MODE": "copy",
            "CUDA_HOME": "/usr/local/cuda",
        }
    )
    .add_local_dir(REPO, REMOTE, copy=True, ignore=IGNORE)
    .workdir(REMOTE)
    .run_commands("uv sync --frozen --no-dev --python 3.12")
)

frontend_image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi==0.165.0")

app = modal.App("minfer")
weights = modal.Volume.from_name("minfer-hf-cache", create_if_missing=True)
usage = modal.Dict.from_name("minfer-demo-usage", create_if_missing=True)


@app.cls(
    image=gpu_image,
    gpu=GPU,
    cpu=8,
    memory=32_768,
    volumes={"/cache": weights},
    scaledown_window=SCALEDOWN_SECONDS,
    max_containers=1,
    timeout=900,
)
@modal.concurrent(max_inputs=16)
class MinferServer:
    """One L40S container running ``minfer serve`` on localhost."""

    @modal.enter()
    def start(self) -> None:
        """Download weights into the volume if needed, start the server, wait for health."""
        import httpx
        from huggingface_hub import snapshot_download

        # Keep JIT caches on the volume even if a library ignores the *_CACHE_DIR vars.
        for name in ("flashinfer", "triton"):
            target = Path("/cache/jit") / name
            target.mkdir(parents=True, exist_ok=True)
            link = Path.home() / ".cache" / name
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.exists():
                link.symlink_to(target)

        fresh = snapshot_download(MODEL)
        print(f"weights at {fresh}")
        weights.commit()

        command = [".venv/bin/python", "-m", "minfer.cli", "serve", "--model", MODEL]
        command += ["--host", "127.0.0.1", "--port", str(ENGINE_PORT), *ENGINE_ARGS]
        self.process = subprocess.Popen(command, cwd=REMOTE)

        deadline = time.monotonic() + 600
        self.client = httpx.Client(base_url=f"http://127.0.0.1:{ENGINE_PORT}", timeout=630)
        while True:
            if self.process.poll() is not None:
                raise RuntimeError(f"minfer serve exited with {self.process.returncode}")
            try:
                if self.client.get("/health", timeout=2).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("minfer serve did not become healthy in time")
            time.sleep(1)
        weights.commit()  # persist JIT caches compiled during startup

    @modal.exit()
    def stop(self) -> None:
        """Terminate the server; commit any JIT cache written since startup."""
        self.process.terminate()
        weights.commit()

    @modal.method()
    def relay(self, method: str, path: str, body: bytes | None) -> Generator[Any, None, None]:
        """Forward one HTTP request to the local server.

        Yields a ``{"status", "content_type"}`` dict first, then the response body as raw
        byte chunks (SSE frames stream through unbuffered).
        """
        request = self.client.build_request(
            method, path, content=body, headers={"content-type": "application/json"}
        )
        response = self.client.send(request, stream=True)
        try:
            yield {
                "status": response.status_code,
                "content_type": response.headers.get("content-type", "application/json"),
            }
            yield from response.iter_bytes()
        finally:
            response.close()


def _client_ip(request: Any) -> str:
    """The client IP Modal saw (first hop of X-Forwarded-For)."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.function(
    image=frontend_image,
    max_containers=1,
    scaledown_window=300,
    timeout=600,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app(label="minfer-demo")
def frontend() -> Any:
    """Public demo app: HTML page plus a guarded OpenAI-compatible passthrough."""
    import asyncio
    from collections import defaultdict, deque

    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

    web = FastAPI(title="minfer demo")
    counter_lock = asyncio.Lock()
    recent: dict[str, deque[float]] = defaultdict(deque)

    def error(status: int, message: str, kind: str = "invalid_request_error") -> JSONResponse:
        return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status)

    async def admit(request: Request) -> JSONResponse | None:
        """Per-IP rate limit, then the global daily budget. None means admitted."""
        now = time.monotonic()
        window = recent[_client_ip(request)]
        while window and now - window[0] > RATE_WINDOW:
            window.popleft()
        if len(window) >= RATE_MAX:
            return error(
                429,
                f"Rate limit: at most {RATE_MAX} requests per minute per IP on this demo.",
                "rate_limit_exceeded",
            )
        window.append(now)

        today = time.strftime("%Y-%m-%d", time.gmtime())
        async with counter_lock:
            try:
                used = await usage.get.aio(today) or 0
            except KeyError:
                used = 0
            if used >= DAILY_MAX:
                return error(429, LIMIT_MESSAGE, "rate_limit_exceeded")
            await usage.put.aio(today, used + 1)
        return None

    async def forward(method: str, path: str, body: bytes | None) -> StreamingResponse:
        """Relay through the GPU container, streaming the body back as it arrives."""
        stream = MinferServer().relay.remote_gen.aio(method, path, body)
        meta = await stream.__anext__()

        async def chunks() -> AsyncIterator[bytes]:
            async for chunk in stream:
                yield chunk

        return StreamingResponse(
            chunks(), status_code=meta["status"], media_type=meta["content_type"]
        )

    async def generation(request: Request, path: str) -> Any:
        body = await request.body()
        if len(body) > MAX_BODY:
            return error(413, f"Request bodies are capped at {MAX_BODY} bytes on this demo.")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return error(400, "Request body is not valid JSON.")
        if not isinstance(payload, dict):
            return error(400, "Request body must be a JSON object.")
        denied = await admit(request)
        if denied is not None:
            return denied
        for field in ("max_tokens", "max_completion_tokens"):
            if isinstance(payload.get(field), int):
                payload[field] = min(payload[field], MAX_TOKENS_CAP)
        payload.setdefault("max_tokens", MAX_TOKENS_CAP)
        payload["model"] = MODEL
        return await forward("POST", path, json.dumps(payload).encode())

    @web.get("/", response_class=HTMLResponse)
    async def page() -> str:
        return PAGE

    @web.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "note": "frontend only; the GPU container starts on demand"}

    @web.get("/v1/models")
    async def models() -> dict[str, Any]:
        # Served statically so bots listing models cannot wake the GPU container.
        return {
            "object": "list",
            "data": [{"id": MODEL, "object": "model", "owned_by": "minfer"}],
        }

    @web.post("/v1/chat/completions")
    async def chat(request: Request) -> Any:
        return await generation(request, "/v1/chat/completions")

    @web.post("/v1/completions")
    async def completions(request: Request) -> Any:
        return await generation(request, "/v1/completions")

    return web


PAGE = (
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>minfer demo</title>
<style>
  :root { color-scheme: dark; }
  body { background: #0d1117; color: #e6edf3; font: 16px/1.5 system-ui, sans-serif;
         max-width: 44rem; margin: 2rem auto; padding: 0 1rem; }
  h1 { font-size: 1.4rem; } h1 code { color: #7ee787; }
  a { color: #58a6ff; } .dim { color: #8b949e; font-size: .85rem; }
  textarea { width: 100%; box-sizing: border-box; min-height: 5.5rem; border-radius: 8px;
             background: #161b22; color: inherit; border: 1px solid #30363d;
             padding: .6rem; font: inherit; }
  button { margin-top: .5rem; padding: .45rem 1.2rem; border-radius: 8px; border: 0;
           background: #238636; color: #fff; font: inherit; cursor: pointer; }
  button:disabled { background: #30363d; cursor: wait; }
  #status { margin: .8rem 0 .3rem; min-height: 1.2rem; }
  #out { white-space: pre-wrap; background: #161b22; border: 1px solid #30363d;
         border-radius: 8px; padding: .8rem; min-height: 6rem; }
</style>
</head>
<body>
<h1><code>minfer</code> — live demo</h1>
<p class="dim">__MODEL__ served by
<a href="https://github.com/visshbala21/minfer">minfer</a>, an inference engine built from
scratch, on one Modal L40S that scales to zero.
<b>The first request may take about a minute</b> while a GPU container cold-starts; after
that, responses start quickly.</p>
<textarea id="prompt"
placeholder="Ask anything&hellip;">Explain what a paged KV cache is in two sentences.</textarea>
<br><button id="send">Send</button>
<div id="status" class="dim"></div>
<div id="out"></div>
<p class="dim">Demo limits: __DAILY__ requests/day for all visitors, 6/min per IP,
__CAP__ output tokens per request. The same endpoint speaks the OpenAI API:
<code>POST /v1/chat/completions</code> with <code>stream: true</code>.</p>
<script>
const btn = document.getElementById('send');
const status = document.getElementById('status');
const out = document.getElementById('out');
async function run() {
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) return;
  btn.disabled = true; out.textContent = '';
  status.textContent = 'Waiting for the GPU… a cold start can take about a minute.';
  const t0 = performance.now();
  try {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST', headers: {'content-type': 'application/json'},
      body: JSON.stringify({ model: '__MODEL__', stream: true,
        messages: [{ role: 'user', content: prompt }] })
    });
    if (!res.ok) {
      const err = await res.json().catch(() => null);
      throw new Error(err && err.error ? err.error.message : 'HTTP ' + res.status);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '', first = true;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split('\\n\\n'); buffer = events.pop();
      for (const event of events) {
        const line = event.split('\\n').find(l => l.startsWith('data:'));
        if (!line) continue;
        const data = line.slice(5).trim();
        if (data === '[DONE]') continue;
        const delta = JSON.parse(data).choices?.[0]?.delta?.content;
        if (delta) {
          if (first) {
            first = false;
            const dt = ((performance.now() - t0) / 1000).toFixed(1);
            status.textContent = 'First token after ' + dt + ' s';
          }
          out.textContent += delta;
        }
      }
    }
    status.textContent += ' — done in ' + ((performance.now() - t0) / 1000).toFixed(1) + ' s';
  } catch (e) {
    status.textContent = '';
    out.textContent = '⚠️ ' + e.message;
  } finally {
    btn.disabled = false;
  }
}
btn.addEventListener('click', run);
</script>
</body>
</html>""".replace("__MODEL__", MODEL)
    .replace("__DAILY__", str(DAILY_MAX))
    .replace("__CAP__", str(MAX_TOKENS_CAP))
)
