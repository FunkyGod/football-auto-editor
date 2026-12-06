from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .pipeline import Config, SUFFIXES, read_json, write_json

MAX_SOURCES = 8
AUDIO_SUFFIXES = {".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg", ".opus"}

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("FOOTBALL_DATA_DIR", str(ROOT / "data"))).resolve()
DATA.mkdir(parents=True, exist_ok=True)
STOP = threading.Event()
WAKE = threading.Event()


@contextmanager
def db():
    connection = sqlite3.connect(DATA / "jobs.sqlite", timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def init_db():
    with db() as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, name TEXT NOT NULL, state TEXT NOT NULL, created REAL NOT NULL)")


def get_job(job_id: str):
    with db() as connection:
        row = connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "任务不存在")
    return dict(row)


def worker():
    while not STOP.is_set():
        with db() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY created LIMIT 1").fetchone()
            if row:
                connection.execute("UPDATE jobs SET state='running' WHERE id=?", (row["id"],))
        if row is None:
            WAKE.wait(1)
            WAKE.clear()
            continue
        folder = DATA / row["id"]
        try:
            request = read_json(folder / "request.json")
            sources = request.get("sources") or [request["source"]]
            command = [sys.executable, "-m", "football.cli", "--input", *sources,
                       "--out", str(folder), "--config", str(folder / "config.json")]
            with (folder / "run.log").open("ab") as log:
                process = subprocess.Popen(command,
                                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                code = process.wait()
            status = read_json(folder / "status.json")
            state = status["state"]
            if state not in {"completed", "empty", "failed", "cancelled"}:
                # 子进程被系统或外部终止时，状态会停留在 running；把退出码和日志尾部带回报告。
                tail = ""
                log_path = folder / "run.log"
                if log_path.exists():
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-800:]
                raise RuntimeError(f"处理进程意外退出（退出码 {code}，状态 {state}）：{tail}")
        except Exception as exc:
            state = "failed"
            write_json(folder / "status.json", {"state": state, "message": str(exc), "progress": 0})
        with db() as connection:
            connection.execute("UPDATE jobs SET state=? WHERE id=?", (state, row["id"]))


@asynccontextmanager
async def lifespan(app):
    init_db()
    STOP.clear()
    with db() as connection:
        connection.execute("UPDATE jobs SET state='interrupted' WHERE state='running'")
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    yield
    STOP.set()
    with db() as connection:
        for row in connection.execute("SELECT id FROM jobs WHERE state='running'"):
            (DATA / row["id"] / "cancel.request").touch()
    # 不在服务重启后同时运行两个推理进程；正常退出等待当前阶段处理完。
    WAKE.set()
    thread.join()


app = FastAPI(title="本地足球集锦", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


@app.middleware("http")
async def local_only(request: Request, call_next):
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        if request.headers.get("X-Football-Client") != "local":
            return JSONResponse({"detail": "请通过本地工具页面操作"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
            return JSONResponse({"detail": "不接受跨站请求"}, status_code=403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.get("/")
def index():
    # 界面文件很小且改动频繁：禁掉缓存，避免浏览器继续用旧版
    return FileResponse(ROOT / "football/ui.html",
                        headers={"Cache-Control": "no-store, must-revalidate",
                                 "Pragma": "no-cache"})


@app.get("/api/health")
def health():
    """真实体检：模型文件、GPU 设备、编码器可用性。不跑推理，保证接口秒回。"""
    import importlib.metadata
    from .models import compute_info
    from .render import _usable_encoders
    from .media import find_ffmpeg
    compute = compute_info()
    try:
        encoders = _usable_encoders(find_ffmpeg())
    except Exception as exc:
        encoders = {"x264": True, "nvenc": False, "error": str(exc)}
    return {"status": "ok",
            "models": {"detection": (ROOT / "models/yolo11s.pt").is_file(),
                       "review": (ROOT / "models/qwen3-vl-2b/config.json").is_file()},
            "compute": {"cuda": compute.get("cuda", False),
                        "device": compute.get("device", "cpu"),
                        "dtype": compute.get("dtype", "float32"),
                        "gpu": compute.get("gpu", "-"),
                        "memory_gb": compute.get("memory_gb"),
                        "encoder": "h264_nvenc" if encoders.get("nvenc") else "libx264"},
            "versions": {k: importlib.metadata.version(k) for k in ["torch", "transformers", "ultralytics", "av"]}}


@app.get("/api/jobs")
def jobs():
    with db() as connection:
        rows = connection.execute("SELECT * FROM jobs ORDER BY created DESC LIMIT 100").fetchall()
    result = []
    for row in rows:
        item = dict(row)
        status_path = DATA / item["id"] / "status.json"
        item["status"] = read_json(status_path) if status_path.exists() else {"state": item["state"], "progress": 0}
        # 数据库记录决定是否允许恢复；避免中断任务显示成仍在运行。
        item["status"]["state"] = item["state"]
        result.append(item)
    return result


@app.post("/api/jobs")
async def create(files: list[UploadFile] = File(...), config: str = Form("{}"),
                 bgm: UploadFile | None = File(None)):
    try:
        raw = json.loads(config)
        if not isinstance(raw, dict):
            raise ValueError("配置必须是 JSON 对象")
        # 只接受当前版本的配置字段；旧客户端带来的 ai 等历史字段直接忽略。
        allowed = set(Config.__dataclass_fields__)
        cfg = Config(**{k: v for k, v in raw.items() if k in allowed})
        cfg.validate()
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    if not files:
        raise HTTPException(400, "至少选择一个视频")
    if len(files) > MAX_SOURCES:
        raise HTTPException(400, f"一次最多 {MAX_SOURCES} 个素材")
    for item in files:
        suffix = Path((item.filename or "video.mp4").replace("\\", "/")).name.rsplit(".", 1)
        if len(suffix) < 2 or "." + suffix[1].lower() not in SUFFIXES:
            raise HTTPException(400, f"{item.filename}：请上传普通平面视频；影石原始文件请先导出")
    job_id = uuid.uuid4().hex
    folder = DATA / job_id
    folder.mkdir()
    names, saved = [], []
    try:
        for position, item in enumerate(files):
            display = Path((item.filename or "video.mp4").replace("\\", "/")).name
            suffix = Path(display).suffix.lower()
            target = folder / f"source_{position + 1:03d}{suffix}"
            with target.open("wb") as handle:
                while chunk := await item.read(8 * 1024 * 1024):
                    if shutil.disk_usage(DATA).free < len(chunk) + 512 * 1024 * 1024:
                        raise HTTPException(507, "磁盘空间不足，至少需要保留512MB；请清理后重试")
                    handle.write(chunk)
            if not target.stat().st_size:
                raise HTTPException(400, f"{display} 是空文件")
            saved.append(str(target))
            names.append(display)
        # 背景音乐：存到任务目录，路径写进 config，由渲染阶段混音
        if bgm is not None and bgm.filename:
            suffix = Path(bgm.filename).suffix.lower()
            if suffix not in AUDIO_SUFFIXES:
                raise HTTPException(400, f"背景音乐格式不支持：{suffix or '未知'}；"
                                         f"支持 {', '.join(sorted(AUDIO_SUFFIXES))}")
            target = folder / f"bgm{suffix}"
            with target.open("wb") as handle:
                while chunk := await bgm.read(4 * 1024 * 1024):
                    handle.write(chunk)
            if not target.stat().st_size:
                raise HTTPException(400, "背景音乐文件为空")
            cfg.bgm = str(target)
            cfg.validate()
        write_json(folder / "request.json", {"sources": saved, "source": saved[0],
                                             "original_names": names,
                                             "original_name": names[0] if len(names) == 1 else " + ".join(names[:3])})
        write_json(folder / "config.json", cfg.__dict__)
        write_json(folder / "status.json", {"state": "queued", "progress": 0,
                                            "message": "等待处理" if len(saved) == 1 else f"等待处理（{len(saved)} 个素材）"})
        if len(saved) == 1:
            label = names[0]
        elif len(saved) == 2:
            label = f"{names[0]} + {names[1]}"
        else:
            label = f"{names[0]} 等 {len(saved)} 个素材"
        with db() as connection:
            connection.execute("INSERT INTO jobs VALUES (?,?,?,?)", (job_id, label, "queued", time.time()))
    except BaseException:
        # 只清理由本次请求直接创建的明确任务目录。
        for child in folder.iterdir():
            if child.is_file():
                child.unlink()
        folder.rmdir()
        raise
    finally:
        for item in files:
            await item.close()
        if bgm is not None:
            await bgm.close()
    WAKE.set()
    return {"id": job_id}


@app.post("/api/jobs/{job_id}/resume")
def resume(job_id: str):
    get_job(job_id)
    with db() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT state FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row["state"] not in {"failed", "cancelled", "interrupted"}:
            raise HTTPException(409, "只有失败、停止或中断的任务可以恢复")
        folder = DATA / job_id
        (folder / "cancel.request").unlink(missing_ok=True)
        write_json(folder / "status.json", {"state": "queued", "progress": 0, "message": "等待恢复"})
        updated = connection.execute("UPDATE jobs SET state='queued' WHERE id=? AND state IN ('failed','cancelled','interrupted')", (job_id,)).rowcount
    if not updated:
        raise HTTPException(409, "只有失败、停止或中断的任务可以恢复")
    WAKE.set()
    return {"id": job_id, "state": "queued"}


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    row = get_job(job_id)
    if row["state"] not in {"queued", "running"}:
        raise HTTPException(409, "当前任务无需停止")
    (DATA / job_id / "cancel.request").touch()
    with db() as connection:
        connection.execute("UPDATE jobs SET state='cancelled' WHERE id=? AND state='queued'", (job_id,))
    return {"message": "已请求停止，将在阶段或候选窗口边界生效"}


@app.get("/api/jobs/{job_id}/report")
def report(job_id: str):
    get_job(job_id)
    path = DATA / job_id / "report.json"
    if not path.exists():
        raise HTTPException(404, "报告尚未生成")
    return read_json(path)


@app.get("/api/jobs/{job_id}/files/{name}")
def result_file(job_id: str, name: str):
    row = get_job(job_id)
    if name not in {"highlight.mp4", "report.json", "events.json", "timeline.json", "timeline.csv", "run.log"}:
        raise HTTPException(404, "文件不可访问")
    if name == "highlight.mp4" and row["state"] != "completed":
        raise HTTPException(409, "成片尚未完成校验")
    path = DATA / job_id / name
    if not path.is_file():
        raise HTTPException(404, "文件尚未生成")
    return FileResponse(path)


def main():
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8765)


if __name__ == "__main__":
    main()
