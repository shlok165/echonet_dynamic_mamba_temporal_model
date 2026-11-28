"""EchoSync demo server (local only): serves the 3D interface and runs the final Sync model on an uploaded echo video.

    E:\\echo_project\\venv\\Scripts\\python.exe app\\server.py      then open http://127.0.0.1:8765

Binds to 127.0.0.1 only, so no other machine can reach it. Uploads are written to a temporary file on E:, decoded and
deleted at once; results live in memory only (the last few jobs). Nothing is written to the dataset folder."""
import json
import mimetypes
import os
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
STATIC = HERE / "static"
TMP = Path(os.environ.get("ECHOSYNC_TMP", "E:/echo_project/app_tmp"))
HOST, PORT = "127.0.0.1", int(os.environ.get("ECHOSYNC_PORT", "8765"))
MAX_UPLOAD = 200 * 1024 * 1024
# Official TEST split result of this exact configuration (paper Table IX, scripts/paper_test_table.py, 10 seeds)
TEST_MAE = 4.002

STATE = {"engine": None, "error": None, "examples": []}
JOBS = {}
JOBS_LOCK = threading.Lock()


def load_engine():
    try:
        from engine import Engine
        e = Engine()
        STATE["examples"] = e.example_videos()
        STATE["engine"] = e
        print(f"engine ready on {e.dev}; open http://{HOST}:{PORT}", flush=True)
    except Exception as ex:  # noqa: BLE001
        STATE["error"] = f"{type(ex).__name__}: {ex}"
        traceback.print_exc()


def run_job(jid, path, cleanup, label_ef):
    job = JOBS[jid]

    def status(stage, frac=None):
        job["stage"] = stage
        job["stages"].append([stage, time.time()])

    try:
        while STATE["engine"] is None and STATE["error"] is None:
            job["stage"] = "loading"
            time.sleep(0.2)
        if STATE["error"]:
            raise RuntimeError(STATE["error"])
        res, imgs, sals = STATE["engine"].predict(path, status)
        res["label_ef"] = label_ef
        job.update(result=res, imgs=imgs, sals=sals, stage="done")
    except Exception as ex:  # noqa: BLE001
        traceback.print_exc()
        job.update(error=f"{ex}", stage="error")
    finally:
        if cleanup:
            try:
                os.remove(path)
            except OSError:
                pass
        with JOBS_LOCK:
            for k in sorted(JOBS, key=lambda k: JOBS[k]["t"])[:-4]:
                JOBS.pop(k, None)


def new_job(path, cleanup, label_ef=None):
    jid = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[jid] = {"t": time.time(), "stage": "queued", "stages": [], "result": None, "error": None}
    threading.Thread(target=run_job, args=(jid, path, cleanup, label_ef), daemon=True).start()
    return jid


class Handler(BaseHTTPRequestHandler):
    server_version = "EchoSync/1.0"

    def log_message(self, fmt, *args):
        if "/api/job/" not in self.path:
            sys.stderr.write("%s - %s\n" % (self.log_date_time_string(), fmt % args))

    def _send(self, code, body, ctype="application/json", cache=False):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        p = u.path
        if p == "/api/info":
            e = STATE["engine"]
            return self._send(200, {
                "ready": e is not None, "error": STATE["error"],
                "device": (e and (__import__("torch").cuda.get_device_name(0) if e.dev.type == "cuda" else "CPU")),
                "n_params": e and e.n_params, "seeds": e and len(e.models),
                "clock_period_frames": e and float(sum(e.periods) / len(e.periods) * 2),
                "test_mae": TEST_MAE,
                "examples": [{"id": f"ex{i + 1}", "label_ef": x["label_ef"]} for i, x in enumerate(STATE["examples"])],
            })
        if p.startswith("/api/job/"):
            parts = p.split("/")
            job = JOBS.get(parts[3])
            if job is None:
                return self._send(404, {"error": "unknown job"})
            if len(parts) == 6 and parts[4] in ("frame", "sal"):
                arr = job.get("imgs" if parts[4] == "frame" else "sals") or []
                i = int(parts[5].split(".")[0])
                if not 0 <= i < len(arr):
                    return self._send(404, {"error": "no such image"})
                return self._send(200, arr[i], "image/jpeg", cache=True)
            return self._send(200, {k: job[k] for k in ("stage", "stages", "result", "error")})
        if p == "/":
            p = "/index.html"
        f = (STATIC / p.lstrip("/")).resolve()
        if STATIC.resolve() not in f.parents or not f.is_file():
            return self._send(404, "not found", "text/plain")
        ctype = mimetypes.guess_type(str(f))[0] or "application/octet-stream"
        if f.suffix == ".js":
            ctype = "text/javascript"
        return self._send(200, f.read_bytes(), ctype)

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/api/predict":
            return self._send(404, {"error": "not found"})
        q = parse_qs(u.query)
        if "example" in q:
            ex = {f"ex{i + 1}": x for i, x in enumerate(STATE["examples"])}.get(q["example"][0])
            if ex is None:
                return self._send(400, {"error": "unknown example (engine still loading?)"})
            from cardiac import config
            return self._send(200, {"job": new_job(f"{config.VIDEO_DIR}/{ex['name']}.avi", False, ex["label_ef"])})
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_UPLOAD:
            return self._send(413, {"error": f"upload must be 1 byte to {MAX_UPLOAD >> 20} MB"})
        ext = Path(self.headers.get("X-Filename", "video.avi")).suffix.lower()
        if ext not in (".avi", ".mp4", ".mov", ".mkv", ".webm", ".m4v", ".wmv", ".mpg", ".mpeg"):
            ext = ".avi"
        TMP.mkdir(parents=True, exist_ok=True)
        path = TMP / f"{uuid.uuid4().hex}{ext}"
        remaining = n
        with open(path, "wb") as fh:
            while remaining:
                chunk = self.rfile.read(min(remaining, 1 << 20))
                if not chunk:
                    break
                fh.write(chunk)
                remaining -= len(chunk)
        return self._send(200, {"job": new_job(str(path), True)})


def main():
    threading.Thread(target=load_engine, daemon=True).start()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"EchoSync serving http://{HOST}:{PORT} (loading models...)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
