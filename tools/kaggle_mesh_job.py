"""Submit a private mesh job to Kaggle and download its output without a relay."""

import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile
import time
import uuid

import nbformat
from kaggle.api.kaggle_api_extended import KaggleApi

from serve_android import parse_region


ROOT = Path(__file__).resolve().parents[1]


def prepare_kernel(folder, owner, dataset, title, mesh):
    notebook = nbformat.read(ROOT / "notebooks/lingbot-gpu.ipynb", as_version=4)
    parameters = notebook.cells[1]
    parameters.source += f"\nMODE = 'dataset'\nDATASET = {dataset!r}\nMESH = {mesh!r}\n"
    nbformat.validate(notebook)
    filename = "lingbot-gpu.ipynb"
    nbformat.write(notebook, folder / filename)
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{owner}/{slug}", "title": title,
        "code_file": filename, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [dataset], "competition_sources": [], "kernel_sources": [],
    }), encoding="utf-8")
    return f"{owner}/{slug}"


def submit(api, args):
    owner = api.get_config_value(KaggleApi.CONFIG_NAME_USER)
    if not owner:
        raise RuntimeError("The Kaggle client did not return an account name")
    dataset = args.dataset
    with tempfile.TemporaryDirectory(prefix="lingbot-kaggle-") as directory:
        staging = Path(directory)
        if dataset is None:
            slug = f"lingbot-mesh-input-{uuid.uuid4().hex[:12]}"
            dataset = f"{owner}/{slug}"
            input_dir = staging / "input"
            input_dir.mkdir()
            shutil.copyfile(args.video, input_dir / "video.mp4")
            if args.object_region:
                (input_dir / "request.json").write_text(
                    json.dumps({"object_region": args.object_region}), encoding="utf-8")
            (input_dir / "dataset-metadata.json").write_text(json.dumps({
                "id": dataset, "title": slug, "licenses": [{"name": "unknown"}],
            }), encoding="utf-8")
            response = api.dataset_create_new(str(input_dir), public=False, quiet=True, convert_to_csv=False)
            if response.error:
                raise RuntimeError(response.error)
            print(f"Private dataset: {dataset}", flush=True)
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                state = str(api.dataset_status(dataset)).lower()
                if "ready" in state or "complete" in state:
                    break
                if "error" in state or "failed" in state:
                    raise RuntimeError(f"Kaggle failed to process the dataset: {state}")
                time.sleep(5)
            else:
                raise RuntimeError(f"Kaggle is still processing the dataset. Reference: {dataset}")
        elif dataset.split("/", 1)[0] != owner:
            raise ValueError("The dataset must belong to the configured Kaggle account")
        kernel = staging / "kernel"
        kernel.mkdir()
        slug = prepare_kernel(kernel, owner, dataset, args.title, args.mesh)
        response = api.kernels_push(str(kernel), timeout=1800, acc="NvidiaTeslaT4")
        if response.error:
            raise RuntimeError(response.error)
        version = getattr(response, "version_number", None)
        print(f"Private notebook: {response.url or slug}")
        print(f"Run reference: {slug}/{version}" if version else f"Notebook reference: {slug}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("submit", help="Upload a private video and request reconstruction on a T4")
    source = create.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--dataset", help="Existing private dataset containing video.mp4")
    create.add_argument("--object-region", type=parse_region)
    create.add_argument("--title", default="LingBot Map Mesh")
    create.add_argument("--mesh", choices=("grid", "tsdf"), default="tsdf")
    status = sub.add_parser("status", help="Show the status of a notebook version")
    status.add_argument("kernel")
    fetch = sub.add_parser("download", help="Download PLY files and poses from the specified notebook version")
    fetch.add_argument("kernel")
    fetch.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "submit" and args.dataset and args.object_region:
        parser.error("For an existing dataset, add the object box to its request.json")
    api = KaggleApi()
    api.authenticate()
    if args.action == "submit":
        submit(api, args)
    elif args.action == "status":
        print(api.kernels_status(args.kernel))
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        api.kernels_output(args.kernel, path=str(args.output),
                           file_pattern=r".*(mesh\.ply|scene\.ply|benchmark\.json)$", quiet=True)
        files = [path for path in args.output.rglob("*.ply") if path.is_file()]
        if not files:
            raise RuntimeError("Kaggle has not returned a PLY file yet")
        for path in files:
            print(path)


if __name__ == "__main__":
    main()
