"""TRACE-AI backend: wraps run_pipeline.py with an HTTP API.

Set TRACE_IMPL_DIR to the folder that contains run_pipeline.py
(default: the parent of this backend folder).
"""
from __future__ import annotations

import hashlib, json, os, re, shutil, subprocess, sys, threading
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

IMPL = Path(os.environ.get("TRACE_IMPL_DIR", Path(__file__).resolve().parent.parent)).resolve()
PIPELINE = IMPL / "run_pipeline.py"
PROJECT = IMPL.parent
OUTPUT = Path(os.environ.get("TRACE_OUTPUT_DIR", PROJECT / "output")).resolve()
UPLOADS = PROJECT / "sample" / "uploads"
UI = OUTPUT / ".ui"  # sidecar data; kept outside run folders so --run-id never collides
for d in (OUTPUT, UPLOADS, UI):
    d.mkdir(parents=True, exist_ok=True)

MODULES = {
    1: ("Frame extraction", "frame_manifest.json"),
    2: ("Preprocessing", "preprocessing_manifest.json"),
    3: ("Face detection", "detection_manifest.json"),
    4: ("Embedding and clustering", "clustering_manifest.json"),
    5: ("Evidence indexing", "evidence_index.json"),
    6: ("Knowledge graph", "knowledge_graph.json"),
}
DATA_FILES = {
    "frame_manifest", "preprocessing_manifest", "detection_manifest", "clustering_manifest",
    "evidence_index", "evidence_summary", "knowledge_graph", "event_correlation",
}
ARTIFACTS = {
    "Evidence index": "metadata/evidence_index.json", "Evidence CSV": "metadata/evidence_index.csv",
    "Evidence summary": "metadata/evidence_summary.json", "Knowledge graph": "metadata/knowledge_graph.json",
    "Event correlation": "metadata/event_correlation.json", "GraphML": "graph/knowledge_graph.graphml",
    "HTML timeline": "graph/knowledge_graph.html", "Contact sheet": "clusters/contact_sheet.jpg",
}

app = FastAPI(title="TRACE-AI")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])
PROCS: dict[str, subprocess.Popen] = {}
CANCELLED: set[str] = set()


# ---------- helpers ----------
def jpath(rid): return UI / rid / "job.json"
def lpath(rid): return UI / rid / "pipeline.log"
def npath(rid): return UI / rid / "notes.json"

def valid_id(rid: str):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", rid):
        raise HTTPException(400, "Invalid run id")

def read_job(rid) -> Optional[dict]:
    p = jpath(rid)
    return json.loads(p.read_text("utf-8")) if p.exists() else None

def write_job(rid, job):
    jpath(rid).parent.mkdir(parents=True, exist_ok=True)
    jpath(rid).write_text(json.dumps(job, indent=2), "utf-8")

def read_log(rid) -> str:
    p = lpath(rid)
    return p.read_text("utf-8", errors="replace") if p.exists() else ""

def module_states(rid: str, run_dir: Path, running: bool) -> list[dict]:
    log, out, seen_running = read_log(rid), [], False
    for n, (name, manifest) in MODULES.items():
        if re.search(rf"\[FAILED\] MODULE {n}\b", log):
            s = "failed"
        elif re.search(rf"\[SUCCESS\] MODULE {n} - Verification", log):
            s = "warning" if re.search(rf"\[WARNING\] MODULE {n} - (?!Verification)", log) else "done"
        elif running and re.search(rf"^\s*MODULE {n} - ", log, re.M) and not seen_running:
            s, seen_running = "running", True
        elif (run_dir / "metadata" / manifest).exists():
            s = "done"
        else:
            s = "pending"
        out.append({"n": n, "name": name, "state": s})
    return out

def summarize(rid: str) -> dict:
    run_dir = OUTPUT / rid
    job = read_job(rid)
    running = bool(job and job.get("status") == "running")
    mods = module_states(rid, run_dir, running)
    if job:
        status = job["status"]
    else:
        status = "completed" if mods[-1]["state"] == "done" else "partial"
    created = job["created"] if job else datetime.fromtimestamp(run_dir.stat().st_mtime).isoformat()
    return {"id": rid, "status": status, "created": created, "modules": mods,
            "case_name": (job or {}).get("case_name") or rid,
            "video_name": (job or {}).get("video_name"), "has_video": bool(job)}

def build_cmd(rid: str, job: dict, resume_from: Optional[int]) -> list[str]:
    o = job["options"]
    c = [sys.executable, "-u", str(PIPELINE)]
    c += [f"--from-module{resume_from}"] if resume_from else [job["video_path"]]
    c += ["--run-id", rid, "--output-dir", str(OUTPUT), "--no-open"]
    if resume_from or o.get("overwrite"): c.append("--overwrite")
    if not resume_from:
        c += ["--interval", str(o["interval"])]
        if o["denoise"]: c.append("--denoise")
        if o["full_res"]: c.append("--full-res")
        c += ["--min-face-size", str(o.get("min_face_size", 20))]
        c += ["--min-crop-size", str(o.get("min_crop_size", 40))]
    c += ["--burst-gap-ms", str(o["burst_gap_ms"])]
    if o["candidate_matching"]:
        c += ["--candidate-matching", "--candidate-min-similarity", str(o["candidate_min_similarity"]),
              "--candidate-min-members", str(o["candidate_min_members"])]
    if o.get("camera_metadata"): c += ["--camera-metadata", o["camera_metadata"]]
    if o.get("events"): c += ["--events", o["events"]]
    return c

def launch(rid: str, job: dict, resume_from: Optional[int] = None):
    cmd = build_cmd(rid, job, resume_from)
    lpath(rid).parent.mkdir(parents=True, exist_ok=True)
    log = open(lpath(rid), "a", encoding="utf-8", buffering=1)
    log.write(f"\n$ {subprocess.list2cmdline(cmd)}\n")
    proc = subprocess.Popen(cmd, cwd=IMPL, stdout=log, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
    PROCS[rid] = proc
    job.update(status="running", started=datetime.now().isoformat(), finished=None, returncode=None, pid=proc.pid)
    write_job(rid, job)

    def watch():
        code = proc.wait()
        log.close()
        j = read_job(rid) or job
        j.update(finished=datetime.now().isoformat(), returncode=code,
                 status="stopped" if rid in CANCELLED else ("completed" if code == 0 else "failed"))
        CANCELLED.discard(rid)
        write_job(rid, j)
    threading.Thread(target=watch, daemon=True).start()

@app.on_event("startup")
def mark_stale():
    for d in UI.iterdir():
        j = read_job(d.name) if d.is_dir() else None
        if j and j.get("status") == "running":
            j["status"] = "stopped"; write_job(d.name, j)

async def save_upload(up: UploadFile, dest: Path) -> tuple[str, int]:
    h, size = hashlib.sha256(), 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        while chunk := await up.read(1 << 20):
            f.write(chunk); h.update(chunk); size += len(chunk)
    return h.hexdigest(), size


# ---------- routes ----------
@app.get("/api/runs")
def list_runs():
    UI.mkdir(parents=True, exist_ok=True)
    ids = {d.name for d in OUTPUT.iterdir() if d.is_dir() and not d.name.startswith(".")}
    ids |= {d.name for d in UI.iterdir() if d.is_dir()}
    runs = [summarize(i) for i in ids]
    return sorted(runs, key=lambda r: r["created"], reverse=True)

@app.post("/api/runs")
async def create_run(
    video: UploadFile = File(...), case_name: str = Form(""), interval: float = Form(1.0),
    denoise: bool = Form(False), full_res: bool = Form(False), candidate_matching: bool = Form(False),
    candidate_min_similarity: float = Form(0.5), candidate_min_members: int = Form(2),
    burst_gap_ms: int = Form(3000), min_face_size: int = Form(20), min_crop_size: int = Form(40), camera_metadata: Optional[UploadFile] = File(None),
    events: Optional[UploadFile] = File(None),
):
    if interval <= 0: raise HTTPException(400, "Interval must be greater than zero")
    if min_face_size < 0: raise HTTPException(400, "Minimum face size cannot be negative")
    if min_crop_size < 0: raise HTTPException(400, "Minimum crop size cannot be negative")
    clean = lambda t: re.sub(r"[^A-Za-z0-9_-]+", "_", t).strip("_-")[:60]
    base = clean(case_name) or clean(Path(video.filename or "video").stem) or "case"
    rid, n = base, 2
    while any(d.exists() for d in (OUTPUT / rid, UI / rid, UPLOADS / rid)):
        rid, n = f"{base}_{n}", n + 1
    folder = UPLOADS / rid
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", video.filename or "video.mp4")
    sha, size = await save_upload(video, folder / safe_name)
    options = dict(interval=interval, denoise=denoise, full_res=full_res, overwrite=False,
                   candidate_matching=candidate_matching, candidate_min_similarity=candidate_min_similarity,
                   candidate_min_members=candidate_min_members, burst_gap_ms=burst_gap_ms,
                   min_face_size=min_face_size, min_crop_size=min_crop_size)
    for key, up in (("camera_metadata", camera_metadata), ("events", events)):
        if up and up.filename:
            await save_upload(up, folder / up.filename)
            options[key] = str(folder / up.filename)
    job = {"id": rid, "case_name": case_name.strip() or base, "video_name": video.filename,
           "video_path": str(folder / safe_name), "sha256": sha, "size": size,
           "created": datetime.now().isoformat(), "options": options}
    launch(rid, job)
    return {"id": rid}

@app.get("/api/runs/{rid}")
def get_run(rid: str):
    valid_id(rid)
    run_dir = OUTPUT / rid
    if not run_dir.exists() and not read_job(rid):
        raise HTTPException(404, "Run not found")
    s = summarize(rid)
    s["job"] = read_job(rid)
    s["artifacts"] = [
        {"label": k, "path": v, "size": (run_dir / v).stat().st_size}
        for k, v in ARTIFACTS.items() if (run_dir / v).exists()
    ]
    return s

@app.delete("/api/runs/{rid}")
def delete_run(rid: str):
    valid_id(rid)
    p = PROCS.get(rid)
    job = read_job(rid)
    if (job and job.get("status") == "running") or (p and p.poll() is None):
        raise HTTPException(409, "Stop the analysis before deleting this case")
    errors = []
    # the sidecar folder goes last, so a case that failed to delete stays visible
    for d in (OUTPUT / rid, UPLOADS / rid, UI / rid):
        if d.exists():
            try:
                shutil.rmtree(d)
            except OSError as e:
                errors.append(str(e))
    if errors:
        raise HTTPException(500, f"Could not delete everything (is a file open elsewhere?): {errors[0]}")
    PROCS.pop(rid, None)
    return {"ok": True}

@app.post("/api/runs/{rid}/resume")
def resume(rid: str, from_module: int):
    valid_id(rid)
    job = read_job(rid)
    if not job: raise HTTPException(400, "Only runs started from this app can be resumed")
    if job["status"] == "running": raise HTTPException(409, "Run is already in progress")
    if from_module not in (5, 6): raise HTTPException(400, "from_module must be 5 or 6")
    launch(rid, job, from_module)
    return {"ok": True}

@app.post("/api/runs/{rid}/cancel")
def cancel(rid: str):
    valid_id(rid)
    p = PROCS.get(rid)
    if not p or p.poll() is not None: raise HTTPException(409, "No active process")
    CANCELLED.add(rid)
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    else:
        p.terminate()
    return {"ok": True}

@app.get("/api/runs/{rid}/log")
def get_log(rid: str, offset: int = 0):
    valid_id(rid)
    text = read_log(rid)
    return {"text": text[offset:], "offset": len(text)}

@app.get("/api/runs/{rid}/data/{name}")
def get_data(rid: str, name: str):
    valid_id(rid)
    if name not in DATA_FILES: raise HTTPException(404)
    p = OUTPUT / rid / "metadata" / f"{name}.json"
    if not p.exists(): raise HTTPException(404, f"{name}.json not produced yet")
    return json.loads(p.read_text("utf-8"))

@app.get("/api/runs/{rid}/file/{path:path}")
def get_file(rid: str, path: str):
    valid_id(rid)
    base = (OUTPUT / rid).resolve()
    p = (base / path).resolve()
    if not p.is_relative_to(base) or not p.is_file(): raise HTTPException(404)
    return FileResponse(p)

@app.get("/api/runs/{rid}/video")
def get_video(rid: str):
    valid_id(rid)
    job = read_job(rid)
    if not job or not Path(job["video_path"]).is_file(): raise HTTPException(404)
    return FileResponse(job["video_path"])  # supports range requests, so seeking works

@app.get("/api/runs/{rid}/notes")
def get_notes(rid: str):
    valid_id(rid)
    p = npath(rid)
    return json.loads(p.read_text("utf-8")) if p.exists() else {"notes": "", "flagged": []}

@app.put("/api/runs/{rid}/notes")
def put_notes(rid: str, body: dict):
    valid_id(rid)
    data = {"notes": str(body.get("notes", "")), "flagged": list(body.get("flagged", [])),
            "updated": datetime.now().isoformat()}
    npath(rid).parent.mkdir(parents=True, exist_ok=True)
    npath(rid).write_text(json.dumps(data, indent=2), "utf-8")
    return data
