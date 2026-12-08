"""Build the portable private notebook from the project sources."""

import base64
import io
from pathlib import Path
import zipfile

import nbformat as nb


ROOT = Path(__file__).resolve().parents[1]
archive = io.BytesIO()
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
    for name in (
        "lingbot_android.py", "lingbot_object.py", "lingbot_mesh.py", "tools/cloud_worker.py",
        "tools/prepare_upstream.py", "tools/lingbot-map-android.patch", "licenses/lingbot-map-APACHE-2.0.txt",
    ):
        bundle.write(ROOT / name, name)
payload = base64.b64encode(archive.getvalue()).decode("ascii")

cells = [
    nb.v4.new_markdown_cell(
        "# LingBot map for Android — private GPU worker\n\n"
        "Attach a private dataset containing `video.mp4` and run the notebook with GPU and Internet access enabled. "
        "Dataset mode saves the reconstruction to the notebook outputs. Job mode receives work from an HTTPS relay.\n\n"
        "**Kaggle integration is completely untested.**"
    ),
    nb.v4.new_code_cell("""import os
from pathlib import Path

MODE = os.environ.get("LINGBOT_NOTEBOOK_MODE", "dataset")
DATASET = os.environ.get("LINGBOT_DATASET", "")
INPUT_ROOT = Path(os.environ.get("LINGBOT_INPUT_ROOT", "/kaggle/input"))
RELAY = os.environ.get("LINGBOT_RELAY_URL", "")
WORKDIR = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
WORKDIR = WORKDIR / "lingbot-map"
WORKDIR.mkdir(parents=True, exist_ok=True)
WEIGHTS = os.environ.get("LINGBOT_WEIGHTS")
IMAGE_SIZE = 224
MESH = os.environ.get("LINGBOT_NOTEBOOK_MESH", "tsdf")
assert MODE in ("dataset", "job") and MESH in ("grid", "tsdf")"""),
    nb.v4.new_markdown_cell("## Environment and source code"),
    nb.v4.new_code_cell("""import importlib.util
import shutil
import subprocess
import sys
import torch

packages = ["einops", "scipy", "numpy", "tqdm", "PIL", "requests", "huggingface_hub"]
missing = [("Pillow" if name == "PIL" else name) for name in packages if importlib.util.find_spec(name) is None]
if MESH == "tsdf" and importlib.util.find_spec("open3d") is None:
    missing.append("open3d-cpu==0.20.0" if sys.platform == "linux" else "open3d==0.20.0")
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
assert shutil.which("ffmpeg") and shutil.which("ffprobe"), "Video processing requires FFmpeg and ffprobe."
assert shutil.which("git"), "Git is required to fetch the upstream model code."
assert torch.cuda.is_available(), "Enable a GPU accelerator for this notebook."
print(torch.cuda.get_device_name(0))"""),
    nb.v4.new_code_cell(
        "import base64, io, zipfile\n"
        "from pathlib import Path\n"
        f"source_archive = {payload!r}\n"
        "with zipfile.ZipFile(io.BytesIO(base64.b64decode(source_archive))) as bundle:\n"
        "    bundle.extractall(WORKDIR)\n"
        "subprocess.run([sys.executable, str(WORKDIR / 'tools/prepare_upstream.py')], check=True)\n"
        "sys.path.insert(0, str(WORKDIR))\n"
        "print('Source code ready.')",
        metadata={"jupyter": {"source_hidden": True}},
    ),
    nb.v4.new_markdown_cell("## Checkpoint\n\nThe notebook verifies the SHA-256 hash of the official checkpoint."),
    nb.v4.new_code_cell("""import hashlib
from huggingface_hub import hf_hub_download

expected = "ee665103348e07e6b826d529b8e61de8f413d5432a4f2e84970d6c8fd2e1cd72"
if WEIGHTS is None:
    WEIGHTS = hf_hub_download(repo_id="robbyant/lingbot-map", filename="lingbot-map.pt")
WEIGHTS = Path(WEIGHTS).resolve()
with WEIGHTS.open("rb") as file:
    actual = hashlib.file_digest(file, "sha256").hexdigest()
assert actual == expected, "The checkpoint does not match the expected SHA-256 hash."
print("Checkpoint verified.")"""),
    nb.v4.new_markdown_cell("## Run a reconstruction\n\nFor Kaggle Direct, use `MODE = 'dataset'` and attach a private dataset "
        "containing `video.mp4`. For Object mode, include a `request.json` with `object_region` as a list of four coordinates. "
        "Outputs include `scene.ply`, `mesh.ply` when available, and reconstruction metadata. "
        "For an HTTPS relay, set `MODE = 'job'`, enter the relay URL, and add `LINGBOT_WORKER_TOKEN` to notebook secrets."),
    nb.v4.new_code_cell("""import json
import subprocess
import sys

if MODE == "dataset":
    slug = DATASET.rsplit("/", 1)[-1]
    clips = [path for path in INPUT_ROOT.rglob("video.mp4") if not slug or slug in path.parent.parts]
    assert len(clips) == 1, "Attach a private dataset containing exactly one video.mp4 file."
    run = WORKDIR / "result"
    command = [
        sys.executable, str(WORKDIR / "lingbot_android.py"),
        "--weights", str(WEIGHTS), "--device", "cuda", "--image-size", str(IMAGE_SIZE),
        "--mesh", MESH, "--output", str(run),
        "--video", str(clips[0]), "--progress-file", str(WORKDIR / "progress.json"), "--progress-log",
    ]
    request = clips[0].with_name("request.json")
    if request.is_file():
        assert request.stat().st_size <= 8192, "request.json exceeds the size limit."
        region = json.loads(request.read_text()).get("object_region")
        if region:
            command.extend(("--object-region", ",".join(map(str, region))))
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as engine:
        for line in engine.stdout:
            print(line, end="", flush=True)
        if engine.wait():
            raise RuntimeError(f"LingBot exited with code {engine.returncode}")
    summary = json.loads((run / "benchmark.json").read_text())
    assert summary["frames"] > 0 and summary["vertices"] > 0
    print({name: summary[name] for name in ("backend", "frames", "vertices", "mesh", "processing_seconds")})
else:
    sys.path.insert(0, str(WORKDIR / "tools"))
    from cloud_worker import process_one
    token = os.environ.get("LINGBOT_WORKER_TOKEN")
    if not token:
        if Path("/kaggle/input").is_dir():
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("LINGBOT_WORKER_TOKEN")
        else:
            from google.colab import userdata
            token = userdata.get("LINGBOT_WORKER_TOKEN")
    assert RELAY and token, "Configure the HTTPS relay URL and the worker secret."
    result = process_one(RELAY, token, WEIGHTS, IMAGE_SIZE, mesh=MESH)
    print("Result sent to the app." if result else "No jobs queued.")"""),
]
metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
document = nb.v4.new_notebook(cells=cells, metadata=metadata)
nb.validate(document)
nb.write(document, ROOT / "notebooks/lingbot-gpu.ipynb")
