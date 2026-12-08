"""HTTPS relay origin for the Android app and a private GPU notebook."""

import argparse
import hmac
import json
import os
import re
import shutil
import threading
import time
import uuid
from http.server import ThreadingHTTPServer
from pathlib import Path

from serve_android import Handler, UploadError, save_upload


WORKER_ROUTE = re.compile(r"/v1/worker/([a-f0-9]{32})/(video|progress|scene\.ply|mesh\.ply|benchmark\.json|finish)")
LEASE_SECONDS = 180
PROGRESS_FIELDS = {"phase", "frames_processed", "frames_total", "progress_percent", "eta_seconds"}


def atomic_text(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value, encoding="utf-8")
    temp.replace(path)


class Relay(ThreadingHTTPServer):
    def __init__(self, address, args, app_token, worker_token):
        super().__init__(address, RelayHandler)
        self.args = args
        self.token = ("Bearer " + app_token).encode()
        self.worker_token = ("Bearer " + worker_token).encode()
        self.slot = threading.Lock()
        self.lock = threading.Lock()
        self.lease = None
        self.pending = next((p.parent for p in args.jobs.glob("*/state")
                             if p.read_text(encoding="utf-8") == "running"), None)
        if self.pending is not None:
            self.slot.acquire()

    def submit(self, folder):
        with self.lock:
            atomic_text(folder / "state", "running")
            atomic_text(folder / "progress.json", '{"phase":"queued"}')
            self.pending = folder

    def claim(self):
        with self.lock:
            if self.pending is None or self.lease and self.lease[1] > time.monotonic():
                return {}
            folder = self.pending
            shutil.rmtree(folder / "result", ignore_errors=True)
            (folder / "result").mkdir()
            atomic_text(folder / "progress.json", '{"phase":"preparing"}')
            ident = uuid.uuid4().hex
            self.lease = ident, time.monotonic() + LEASE_SECONDS
            return {"id": folder.name, "lease": ident, **json.loads((folder / "request.json").read_text())}

    def leased(self, ident, secret):
        if self.pending is None or self.pending.name != ident or self.lease is None:
            return None
        if not secret.isascii() or not hmac.compare_digest(self.lease[0], secret) or self.lease[1] <= time.monotonic():
            return None
        self.lease = self.lease[0], time.monotonic() + LEASE_SECONDS
        return self.pending

    def finish(self, folder, state):
        atomic_text(folder / "state", state)
        self.pending = self.lease = None
        try:
            (folder / "video").unlink(missing_ok=True)
        finally:
            self.slot.release()


class RelayHandler(Handler):
    def worker_authorized(self):
        value = self.headers.get("Authorization", "").encode()
        if hmac.compare_digest(self.server.worker_token, value):
            return True
        self.send_json(401, {"error": "authorization_required"})
        return False

    def do_GET(self):
        if not self.path.startswith("/v1/worker/"):
            return super().do_GET()
        match = WORKER_ROUTE.fullmatch(self.path)
        if not self.worker_authorized():
            return
        if match is None or match[2] != "video":
            return self.send_json(404, {"error": "not_found"})
        with self.server.lock:
            folder = self.server.leased(match[1], self.headers.get("X-LingBot-Lease", ""))
            if folder is None:
                return self.send_json(409, {"error": "lease_expired"})
            source = (folder / "video").open("rb")
        with source:
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(os.fstat(source.fileno()).st_size))
            self.end_headers()
            shutil.copyfileobj(source, self.wfile)

    def do_POST(self):
        if self.path != "/v1/worker/claim":
            return super().do_POST()
        if self.worker_authorized():
            self.send_json(200, self.server.claim())

    def do_PUT(self):
        if not self.worker_authorized():
            return
        match = WORKER_ROUTE.fullmatch(self.path)
        if match is None or match[2] == "video":
            return self.send_json(404, {"error": "not_found"})
        with self.server.lock:
            folder = self.server.leased(match[1], self.headers.get("X-LingBot-Lease", ""))
            if folder is None:
                return self.send_json(409, {"error": "lease_expired"})
            try:
                self.worker_update(folder, match[2])
            except (TypeError, ValueError):
                return self.send_json(400, {"error": "invalid_payload"})
            self.send_json(200, {"ok": True})

    def read_small_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 8192:
            raise ValueError("Invalid request length")
        value = json.loads(self.rfile.read(length))
        if not isinstance(value, dict):
            raise ValueError("Expected object")
        return value

    def worker_update(self, folder, action):
        if action in ("scene.ply", "mesh.ply", "benchmark.json"):
            pending = folder / "result" / (action + ".part")
            try:
                with pending.open("wb") as file:
                    save_upload(self.headers, self.rfile, file)
                pending.replace(folder / "result" / action)
                self.server.lease = self.server.lease[0], time.monotonic() + LEASE_SECONDS
            finally:
                pending.unlink(missing_ok=True)
        elif action == "progress":
            progress = self.read_small_json()
            atomic_text(folder / "progress.json", json.dumps({
                key: value for key, value in progress.items() if key in PROGRESS_FIELDS
            }))
        else:
            state = self.read_small_json().get("state")
            if state not in ("failed", "complete"):
                raise ValueError("Invalid completion state")
            if state == "complete" and not all((folder / "result" / name).is_file()
                                                 for name in ("scene.ply", "benchmark.json")):
                raise ValueError("Both output files required")
            self.server.finish(folder, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    app = os.environ.get("LINGBOT_APP_TOKEN", "")
    worker = os.environ.get("LINGBOT_WORKER_TOKEN", "")
    if len(app) < 24 or len(worker) < 24 or app == worker:
        parser.error("Configure two distinct LINGBOT_APP_TOKEN and LINGBOT_WORKER_TOKEN values")
    args.jobs.mkdir(parents=True, exist_ok=True)
    with Relay(("127.0.0.1", args.port), args, app, worker) as server:
        print(f"Relay listening on 127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
