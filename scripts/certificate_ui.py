"""Local page to try the certificate AI check (MMP-149). Dev tool only: app/ never imports it.

    uv run python -m scripts.certificate_ui          # then open http://127.0.0.1:8765

Upload certificates (images or PDFs). Each file goes through the same check as the worker
(metadata tags, PDF page 1, Smaug with certificate_ai.crops) and shows its score; the slider
shows what each one gets at any threshold.
Files are read from a temporary copy that is deleted at once; nothing is stored or sent anywhere.
Listens on 127.0.0.1 only: certificates carry people's names.
"""
import base64
import io
import sys
import tempfile
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from app.certificates import ai_check
from app.core.config import settings
from app.ml.smaug import SmaugDetector

HOST, PORT = "127.0.0.1", 8765
PREVIEW_SIDE = 360

app = FastAPI(title="Certificate AI check", docs_url=None, redoc_url=None, openapi_url=None)
state = {"model": None, "error": None}


def load_model() -> None:
    try:
        detector = SmaugDetector(settings.ml.ai_model)
        detector.load()
        state["model"] = detector
        ai_check.get_ai_model = lambda: detector  # the page's own copy, not the worker's registry
    except Exception as exc:  # shown on the page instead of a crash
        state["error"] = f"{type(exc).__name__}: {exc}"


def preview_of(path: Path) -> str | None:
    try:
        image, _ = ai_check.read_certificate(path)
    except Exception:
        return None
    image.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


@app.get("/status")
def status():
    cfg = settings.certificate_ai
    return {"ready": state["model"] is not None, "error": state["error"], "threshold": cfg.threshold,
            "crops": cfg.crops, "device": settings.ml.device}


@app.post("/check")
def check(file: UploadFile = File(...)):
    if state["model"] is None:
        return JSONResponse(status_code=503, content={"error": state["error"] or "model still loading"})
    data = file.file.read()
    if len(data) > settings.certificate_ai.max_bytes:
        return {"value": settings.certificate_ai.failed_value, "score": None, "source": "unreadable",
                "hints": [], "reason": "file too large", "ms": 0, "preview": None}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "certificate"
        path.write_bytes(data)
        started = time.perf_counter()
        result = ai_check.check_certificate(path)
        ms = round((time.perf_counter() - started) * 1000)
        preview = preview_of(path)
    return {"value": result.value, "score": result.score, "source": result.source, "hints": result.hints,
            "reason": result.reason, "ms": ms, "preview": preview}


@app.get("/", response_class=HTMLResponse)
def page():
    return PAGE.replace("{THRESHOLD}", f"{settings.certificate_ai.threshold:.2f}")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Certificate AI Check</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--text:#1b1f24;--muted:#5d6672;--line:#d9dee4;--accent:#2563eb;
--ok:#0f7b4f;--ai:#c2410c;--bad:#b91c1c;--soft:#eef2f7}
@media (prefers-color-scheme:dark){:root{--bg:#111418;--card:#1a1f25;--text:#e6e9ed;--muted:#9aa4b0;--line:#2c333b;
--accent:#60a5fa;--ok:#34d399;--ai:#fb923c;--bad:#f87171;--soft:#222930}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,Segoe UI,Arial,sans-serif}
main{max-width:1000px;margin:0 auto;padding:20px 16px 60px}
h1{font-size:20px;margin:0 0 4px}.sub{color:var(--muted);margin:0 0 16px}
.drop{display:block;border:2px dashed var(--line);border-radius:10px;padding:28px;text-align:center;cursor:pointer;background:var(--card);margin-bottom:14px}
.drop.over{border-color:var(--accent)}.drop b{display:block;font-size:16px;margin-bottom:2px}.drop small{color:var(--muted)}
input[type=file]{display:none}
.bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:16px}
.bar input[type=range]{flex:1 1 220px;accent-color:var(--accent)}.thr{font:600 20px/1 ui-monospace,Consolas,monospace}
.note{color:var(--muted);font-size:12px}
.list{display:flex;flex-direction:column;gap:10px}
.item{display:flex;gap:14px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px;align-items:center}
.item img,.item .noimg{width:110px;height:140px;object-fit:contain;background:var(--soft);border-radius:6px;flex:none}
.item .noimg{display:flex;align-items:center;justify-content:center;color:var(--muted);font-size:12px}
.info{flex:1;min-width:0;display:flex;flex-direction:column;gap:5px}
.name{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.verdict{font-weight:700;font-size:15px}.verdict.true{color:var(--ai)}.verdict.false{color:var(--ok)}.verdict.failed{color:var(--bad)}
.score{font:600 15px ui-monospace,Consolas,monospace}
.meter{height:7px;background:var(--soft);border-radius:4px;position:relative;max-width:420px}
.meter i{position:absolute;left:0;top:0;bottom:0;border-radius:4px;background:var(--accent)}
.meter b{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--text)}
.meta{color:var(--muted);font-size:12px}
</style></head><body><main>
<h1>Certificate AI check</h1>
<p class="sub" id="status">Loading the model…</p>

<label class="drop" id="drop"><b>Upload certificates</b><small>images or PDFs · drop here or click</small>
  <input id="file" type="file" multiple accept="image/*,.heic,.heif,application/pdf"></label>

<div class="bar"><span>Threshold</span><input id="thr" type="range" min="0.01" max="0.99" step="0.01" value="{THRESHOLD}">
  <span class="thr" id="thrv">{THRESHOLD}</span><span class="note" id="progress"></span></div>

<div class="list" id="list"></div>
</main>
<script>
const items = [], queue = []; let busy = false;
const $ = id => document.getElementById(id);
const thr = () => parseFloat($("thr").value);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));

async function status() {
  try {
    const s = await (await fetch("/status")).json();
    $("status").textContent = s.error ? "Model failed to load: " + s.error
      : s.ready ? `Ready · Smaug on ${s.device}, ${s.crops} crops · a score at or above the threshold = AI-made`
      : "Loading the model…";
    if (!s.ready && !s.error) setTimeout(status, 2000);
  } catch { setTimeout(status, 2000); }
}

function add(files) {
  for (const f of files) { const it = {name: f.name, pending: true}; items.unshift(it); queue.push([f, it]); }
  render(); pump();
}

async function pump() {
  if (busy) return; busy = true;
  while (queue.length) {
    const [file, it] = queue.shift();
    $("progress").textContent = `checking ${it.name}…${queue.length ? " " + queue.length + " more waiting" : ""}`;
    const body = new FormData(); body.append("file", file);
    try {
      const r = await fetch("/check", {method: "POST", body}); const j = await r.json();
      if (!r.ok) it.error = j.error || r.status; else Object.assign(it, j);
    } catch (e) { it.error = String(e); }
    it.pending = false; render();
  }
  $("progress").textContent = ""; busy = false;
}

function verdict(it, t) {
  if (it.source === "unreadable") return "failed";
  if (it.source === "metadata") return "true";
  return it.score >= t ? "true" : "false";
}

function render() {
  const t = thr(); $("thrv").textContent = t.toFixed(2);
  $("list").innerHTML = items.map(it => {
    if (it.pending) return `<div class="item"><div class="noimg">checking…</div><div class="info"><div class="name">${esc(it.name)}</div></div></div>`;
    if (it.error) return `<div class="item"><div class="noimg">error</div><div class="info"><div class="name">${esc(it.name)}</div><div class="meta">${esc(it.error)}</div></div></div>`;
    const v = verdict(it, t), label = {true: "AI-made", false: "Genuine", failed: "Can't read the file"}[v];
    const img = it.preview ? `<img src="${it.preview}" alt="">` : `<div class="noimg">no preview</div>`;
    const why = it.source === "metadata" ? "AI tag in the file: " + esc(it.hints.join(", "))
      : it.source === "unreadable" ? esc(it.reason) : `Smaug · ${(it.ms / 1000).toFixed(1)} s`;
    return `<div class="item">${img}<div class="info">
      <div class="name" title="${esc(it.name)}">${esc(it.name)}</div>
      <div><span class="verdict ${v}">${label}</span> <span class="meta">· ai_generated = ${v}</span></div>
      ${it.score == null ? "" : `<div class="score">${it.score.toFixed(3)}</div>
      <div class="meter"><i style="width:${it.score * 100}%"></i><b style="left:${t * 100}%"></b></div>`}
      <div class="meta">${why}</div></div></div>`;
  }).join("");
}

const drop = $("drop"), input = $("file");
input.addEventListener("change", () => { add([...input.files]); input.value = ""; });
drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", e => { e.preventDefault(); drop.classList.remove("over"); add([...e.dataTransfer.files]); });
$("thr").addEventListener("input", render);
status(); render();
</script></body></html>
"""


def main() -> None:
    print(f"Loading Smaug ({settings.ml.ai_model}) on {settings.ml.device}...", flush=True)
    load_model()
    if state["error"]:
        print("Model failed to load:", state["error"], file=sys.stderr, flush=True)
    print(f"Open http://{HOST}:{PORT}", flush=True)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
