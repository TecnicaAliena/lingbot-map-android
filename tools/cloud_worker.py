"""Process a queued LingBot job from a private Jupyter GPU session."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests


ROOT = Path(__file__).resolve().parents[1]


def process_one(relay, token, weights, image_size=224, device="cuda", max_frames=None, mesh="tsdf"):
    endpoint = urlsplit(relay)
    if not endpoint.hostname or endpoint.username or endpoint.query or endpoint.fragment:
        raise ValueError("Invalid relay address")
    if endpoint.scheme != "https" and not (endpoint.scheme == "http" and endpoint.hostname == "127.0.0.1"):
        raise ValueError("The remote relay requires HTTPS")
    with requests.Session() as session:
        session.headers["Authorization"] = f"Bearer {token}"

        def call(method, route, **kwargs):
            response = session.request(method, relay.rstrip("/") + "/v1/worker/" + route,
                                       timeout=(10, 90), allow_redirects=False, **kwargs)
            if not 200 <= response.status_code < 300:
                status = response.status_code
                response.close()
                raise RuntimeError(f"The relay returned HTTP {status}")
            return response

        with call("POST", "claim") as response:
            job = response.json()
        if not job:
            return None
        ident = job["id"]
        if len(ident) != 32 or any(char not in "0123456789abcdef" for char in ident):
            raise RuntimeError("The relay returned an invalid job ID")
        session.headers["X-LingBot-Lease"] = job["lease"]
        with tempfile.TemporaryDirectory(prefix="lingbot-worker-") as directory:
            temporary = Path(directory)
            source = temporary / "video"
            progress = temporary / "progress.json"
            result = temporary / "result"
            try:
                with call("GET", f"{ident}/video", stream=True) as response, source.open("wb") as file:
                    for chunk in response.iter_content(chunk_size=65536):
                        file.write(chunk)
                command = [
                    sys.executable, str(ROOT / "lingbot_android.py"), "--video", str(source),
                    "--weights", str(weights), "--output", str(result), "--progress-file", str(progress),
                    "--device", device, "--image-size", str(image_size), "--mesh", mesh,
                ]
                if max_frames is not None:
                    command.extend(("--max-frames", str(max_frames)))
                if job.get("object_region"):
                    command.extend(("--object-region", ",".join(map(str, job["object_region"]))))
                with subprocess.Popen(command, cwd=ROOT) as engine:
                    try:
                        while engine.poll() is None:
                            try:
                                payload = json.loads(progress.read_text())
                            except FileNotFoundError:
                                payload = {"phase": "preparing"}
                            with call("PUT", f"{ident}/progress", json=payload):
                                pass
                            time.sleep(2)
                    finally:
                        if engine.poll() is None:
                            engine.terminate()
                    if engine.returncode:
                        raise RuntimeError(f"LingBot exited with code {engine.returncode}")
                artifacts = ["scene.ply", "benchmark.json"]
                if (result / "mesh.ply").is_file():
                    artifacts.append("mesh.ply")
                for name in artifacts:
                    with (result / name).open("rb") as file, call("PUT", f"{ident}/{name}", data=file):
                        pass
                with call("PUT", f"{ident}/finish", json={"state": "complete"}):
                    pass
            except Exception:
                try:
                    with call("PUT", f"{ident}/finish", json={"state": "failed"}):
                        pass
                except (OSError, RuntimeError):
                    pass
                raise
        return ident


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relay", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--mesh", choices=("grid", "tsdf", "off"), default="tsdf")
    args = parser.parse_args()
    token = os.environ.get("LINGBOT_WORKER_TOKEN", "")
    if not token:
        parser.error("Configure LINGBOT_WORKER_TOKEN")
    ident = process_one(args.relay, token, args.weights.resolve(), args.image_size, args.device, args.max_frames,
                        args.mesh)
    print(f"Job complete: {ident}" if ident else "No jobs queued.")


if __name__ == "__main__":
    main()
