"""Expose the local LingBot runner to the app through an authenticated loopback API."""

import argparse
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lingbot_object import parse_region

RUNTIME = Path.home() / ".local/share/lingbot-map-android"
JOB_ROUTE = re.compile(r"/v1/jobs/([a-f0-9]{32})(?:/(scene\.ply|mesh\.ply|benchmark\.json))?")
MAX_VIDEO_BYTES = 1024**3


class UploadError(ValueError):
    pass


def save_upload(headers, source, output):
    def copy_bytes(remaining):
        while remaining:
            data = source.read(min(remaining, 65536))
            if not data:
                raise UploadError("Incomplete video")
            output.write(data)
            remaining -= len(data)

    length = headers.get("Content-Length")
    transfer = headers.get("Transfer-Encoding", "").lower()
    if length is not None and not transfer:
        if not length.isascii() or not length.isdecimal() or len(length) > 10:
            raise UploadError("Invalid video length")
        size = int(length)
        if not 0 < size <= MAX_VIDEO_BYTES:
            raise UploadError("Unsupported video size")
        copy_bytes(size)
        return
    if transfer != "chunked" or length is not None:
        raise UploadError("Missing video length")
    total = 0
    while True:
        line = source.readline(64)
        if not re.fullmatch(rb"[0-9a-fA-F]{1,8}\r\n", line):
            raise UploadError("Invalid video chunk")
        size = int(line, 16)
        if not size:
            if not total or source.read(2) != b"\r\n":
                raise UploadError("Invalid video ending")
            return
        total += size
        if total > MAX_VIDEO_BYTES:
            raise UploadError("Video exceeds the upload limit")
        copy_bytes(size)
        if source.read(2) != b"\r\n":
            raise UploadError("Incomplete video chunk")


class LocalEngine(ThreadingHTTPServer):
    def __init__(self, address, args, token):
        super().__init__(address, Handler)
        self.args = args
        self.token = ("Bearer " + token).encode()
        self.slot = threading.Lock()

    def submit(self, folder):
        (folder / "state").write_text("running", encoding="ascii")
        threading.Thread(target=self.run_job, args=(folder,), daemon=True).start()

    def run_job(self, folder):
        source = folder / "video"
        result = folder / "result"
        state = "failed"
        command = [
            sys.executable, str(ROOT / "lingbot_android.py"), "--weights", str(self.args.weights),
            "--video", str(source), "--image-size", "224", "--threads", "4", "--cache-frames", "4",
            "--output", str(result), "--progress-file", str(folder / "progress.json"),
        ]
        if not self.args.cpu:
            for flag, name in (
                ("dino", "dino"), ("frames", "frames"), ("global-mlp", "global-mlp"), ("depth", "depth")
            ):
                command.extend((f"--vulkan-{flag}", str(self.args.assets / f"vulkan-{name}224")))
            command.extend(("--vulkan-runtime", str(self.args.runtime), "--overlap-dino", "--overlap-heads"))
        try:
            with (folder / "request.json").open(encoding="utf-8") as file:
                region = json.load(file).get("object_region")
            if region:
                command.extend(("--object-region", ",".join(map(str, region))))
            with (folder / "engine.log").open("wb") as log:
                run = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, check=False)
            if run.returncode == 0 and (result / "scene.ply").is_file() and (result / "benchmark.json").is_file():
                state = "complete"
        except OSError as error:
            print(f"Failed to start the engine: {error}", file=sys.stderr)
        finally:
            try:
                temp = folder / "state.tmp"
                temp.write_text(state, encoding="ascii")
                temp.replace(folder / "state")
                source.unlink(missing_ok=True)
            finally:
                self.slot.release()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(35)
        super().setup()

    def send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        provided = self.headers.get("Authorization", "").encode()
        if hmac.compare_digest(self.server.token, provided):
            return True
        self.send_json(401, {"error": "authorization_required"})
        return False

    def do_POST(self):
        if not self.authorized():
            return
        if self.path != "/v1/jobs":
            return self.send_json(404, {"error": "not_found"})
        if not self.server.slot.acquire(blocking=False):
            return self.send_json(409, {"error": "worker_busy"})
        ident = uuid.uuid4().hex
        folder = self.server.args.jobs / ident
        running = False
        try:
            region = self.headers.get("X-LingBot-Object-Region")
            request = {"object_region": parse_region(region)} if region is not None else {}
            folder.mkdir(mode=0o700)
            (folder / "request.json").write_text(json.dumps(request), encoding="utf-8")
            with (folder / "video").open("xb") as output:
                save_upload(self.headers, self.rfile, output)
            self.server.submit(folder)
            running = True
            self.send_json(202, {"id": ident, "state": "running"})
        except ValueError:
            self.send_json(400, {"error": "invalid_video_upload"})
        except OSError:
            if not running:
                self.send_json(500, {"error": "upload_failed"})
        finally:
            if not running:
                shutil.rmtree(folder, ignore_errors=True)
                self.server.slot.release()

    def do_GET(self):
        if not self.authorized():
            return
        if self.path == "/v1/capabilities":
            return self.send_json(200, {"object_region": True})
        match = JOB_ROUTE.fullmatch(self.path)
        if match is None:
            return self.send_json(404, {"error": "not_found"})
        ident, artifact = match.groups()
        folder = self.server.args.jobs / ident
        try:
            state = (folder / "state").read_text(encoding="ascii")
        except FileNotFoundError:
            return self.send_json(404, {"error": "not_found"})
        if artifact is None:
            status = {"id": ident, "state": state}
            if state == "running":
                try:
                    status.update(json.loads((folder / "progress.json").read_text(encoding="utf-8")))
                except FileNotFoundError:
                    status["phase"] = "preparing"
            elif state == "complete":
                status.update(progress_percent=100, eta_seconds=0,
                              mesh_available=(folder / "result" / "mesh.ply").is_file())
            return self.send_json(200, status)
        if state != "complete":
            return self.send_json(409, {"error": "result_unavailable"})
        path = folder / "result" / artifact
        if not path.is_file():
            return self.send_json(404, {"error": "artifact_not_found"})
        with path.open("rb") as source:
            media_type = "application/json" if artifact.endswith(".json") else "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(os.fstat(source.fileno()).st_size))
            self.end_headers()
            shutil.copyfileobj(source, self.wfile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "lingbot-map.pt")
    parser.add_argument("--assets", type=Path, default=ROOT)
    parser.add_argument("--runtime", type=Path, default=RUNTIME / "vulkan-local")
    parser.add_argument("--jobs", type=Path, default=RUNTIME / "jobs")
    parser.add_argument("--cpu", action="store_true", help="Run the full CPU model")
    args = parser.parse_args()
    for name in ("weights", "assets", "runtime", "jobs"):
        setattr(args, name, getattr(args, name).resolve())
    if not args.weights.is_file():
        parser.error(f"Checkpoint not found: {args.weights}")
    if not args.cpu:
        assets = [args.assets / f"vulkan-{part}224" for part in ("dino", "frames", "global-mlp", "depth")]
        missing = [str(path) for path in [*assets, args.runtime / "runner-all.jar"] if not path.exists()]
        if missing:
            parser.error("Missing Vulkan files: " + ", ".join(missing))
    args.jobs.mkdir(mode=0o700, parents=True, exist_ok=True)
    token_file = args.jobs / ".token"
    try:
        with os.fdopen(os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
            file.write(secrets.token_urlsafe(24))
    except FileExistsError:
        pass
    token = token_file.read_text(encoding="ascii").strip()
    if not token:
        parser.error("The pairing code file is empty")
    with LocalEngine(("127.0.0.1", 8765), args, token) as server:
        for state in args.jobs.glob("*/state"):
            if state.read_text(encoding="ascii") == "running":
                state.write_text("failed", encoding="ascii")
                (state.parent / "video").unlink(missing_ok=True)
        print(f"Local engine ready. Pairing code: {token}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
