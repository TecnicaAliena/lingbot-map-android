"""Run the original LingBot-Map model locally with the Android CPU backend."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from itertools import islice
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import torch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "upstream"))

from lingbot_map.models.gct_stream import GCTStream
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri


PATCH_SIZE = 14
VERTEX = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("red", "u1"), ("green", "u1"), ("blue", "u1"),
])


def decode_images(folder, size):
    extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        with Image.open(path) as image:
            oriented = ImageOps.exif_transpose(image).convert("RGBA")
            opaque = Image.new("RGBA", oriented.size, "white")
            rgb = Image.alpha_composite(opaque, oriented).convert("RGB")
            canvas = ImageOps.pad(rgb, (size, size), Image.Resampling.BICUBIC, color="white")
            yield path.name, np.asarray(canvas).copy()


def decode_video(path, size, fps, limit):
    filters = (
        f"fps={fps},scale={size}:{size}:force_original_aspect_ratio=decrease"
        f":force_divisible_by=2:flags=bicubic,pad={size}:{size}:(ow-iw)/2:(oh-ih)/2:white"
    )
    command = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path.resolve()),
        "-map", "0:v:0", "-vf", filters, "-an", "-sn",
    ]
    if limit is not None:
        command.extend(["-frames:v", str(limit)])
    command.extend(["-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            frame_bytes = size * size * 3
            index = 0
            while data := process.stdout.read(frame_bytes):
                if len(data) != frame_bytes:
                    raise ValueError(f"Incomplete video frame at index {index}")
                yield index / fps, np.frombuffer(data, np.uint8).reshape(size, size, 3).copy()
                index += 1
            if process.wait():
                raise RuntimeError("FFmpeg did not finish decoding")
        finally:
            if process.poll() is None:
                process.terminate()


def video_frame_estimate(path, fps, limit):
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=duration:format=duration", "-of", "json", str(path.resolve()),
    ]
    try:
        info = json.loads(subprocess.check_output(command, timeout=10, stderr=subprocess.DEVNULL))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    for metadata in [*info.get("streams", []), info.get("format", {})]:
        try:
            duration = float(metadata["duration"])
        except (KeyError, TypeError, ValueError):
            continue
        estimated = duration * fps
        if math.isfinite(estimated) and estimated > 0:
            count = max(1, round(estimated))
            return min(count, limit) if limit else count
    return None


class ReconstructionProgress:
    def __init__(self, path, total, log=False):
        self.path = path
        self.total = total
        self.log = log
        self.pace = None
        self.write(0, "preparing")

    def write(self, done, phase, seconds_per_frame=None):
        if seconds_per_frame is not None:
            self.pace = seconds_per_frame if self.pace is None else .7 * self.pace + .3 * seconds_per_frame
        remaining = max(0, self.total - done) if self.total else None
        eta = math.ceil(self.pace * remaining) if self.pace is not None and remaining else None
        payload = {
            "phase": phase,
            "frames_processed": done,
            "frames_total": done if phase == "exporting" else self.total,
            "progress_percent": (
                99 if phase == "exporting" else min(99, 100 * done // self.total) if self.total else None
            ),
            "eta_seconds": eta if phase == "reconstructing" else None,
        }
        temp = self.path.with_name(self.path.name + ".tmp")
        temp.write_text(json.dumps(payload), encoding="utf-8")
        temp.replace(self.path)
        if self.log:
            print("LINGBOT_PROGRESS " + json.dumps(payload), flush=True)


def load_model(args, scale_frames):
    # The checkpoint stores the DINO position grid for the original resolution.
    # Input sizes below 518 use the interpolation already present in DINO.
    with torch.device("meta"):
        model = GCTStream(
            img_size=518,
            patch_size=PATCH_SIZE,
            enable_3d_rope=False,
            max_frame_num=max(args.max_frames or args.rope_capacity, args.image_size // PATCH_SIZE + 6),
            num_frame_for_scale=scale_frames,
            kv_cache_scale_frames=scale_frames,
            kv_cache_sliding_window=args.cache_frames,
            use_sdpa=True,
            use_gradient_checkpoint=False,
            camera_num_iterations=args.camera_iterations,
        )
    payload = torch.load(args.weights, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(payload.get("model", payload), strict=True, assign=True)
    # RoPE frequencies are generated by the model and are absent from its state dict.
    model.aggregator.enable_3d_rope = True
    model.aggregator._init_3d_rope()
    model.enable_3d_rope = True
    return model.eval()


def rss_kib():
    if sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak / 1024) if sys.platform == "darwin" else peak
    return None


def append_points(stream, depth, confidence, color, camera_to_world, intrinsics, stride, threshold, mask=None):
    height, width = depth.shape
    yy, xx = np.mgrid[:height:stride, :width:stride]
    z = depth[::stride, ::stride]
    certainty = confidence[::stride, ::stride]
    valid = np.isfinite(z) & (z > 0) & np.isfinite(certainty) & (certainty >= threshold)
    if mask is not None:
        valid &= mask[::stride, ::stride]
    z = z[valid]
    x = (xx[valid] - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (yy[valid] - intrinsics[1, 2]) * z / intrinsics[1, 1]
    points = np.column_stack((x, y, z)) @ camera_to_world[:, :3].T + camera_to_world[:, 3]
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    colors = color[::stride, ::stride][valid][finite]
    vertices = np.empty(len(points), dtype=VERTEX)
    for index, field in enumerate(("x", "y", "z")):
        vertices[field] = points[:, index]
    for index, field in enumerate(("red", "green", "blue")):
        vertices[field] = colors[:, index]
    stream.write(vertices.tobytes())
    return len(vertices)


def write_ply(output, payload, count):
    if not count:
        raise ValueError("The confidence filter removed all points from the cloud")
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with output.open("wb") as file, payload.open("rb") as points:
        file.write(header.encode("ascii"))
        shutil.copyfileobj(points, file)


def frames_tensor(batch):
    pixels = np.stack([pixels for _, pixels in batch])
    return torch.from_numpy(pixels).permute(0, 3, 1, 2).float().div_(255).unsqueeze(0)


def forward(model, batch, scale_frames, retain, tensor=None, device="cpu"):
    if tensor is None:
        tensor = frames_tensor(batch)
    if device == "cuda":
        tensor = tensor.to(device)
    model._set_skip_append(not retain)
    started = perf_counter()
    try:
        predictions = model(
            tensor,
            num_frame_for_scale=scale_frames,
            num_frame_per_block=len(batch),
            causal_inference=True,
        )
    finally:
        model._set_skip_append(False)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter() - started
    extrinsics, intrinsics = pose_encoding_to_extri_intri(predictions["pose_enc"], tensor.shape[-2:])
    return (
        predictions["depth"][0, ..., 0].cpu().numpy(),
        predictions["depth_conf"][0].cpu().numpy(),
        extrinsics[0].cpu().numpy(),
        intrinsics[0].cpu().numpy(),
        elapsed,
    )


@torch.inference_mode()
def reconstruct(args, frames, output, dino=None, frame_runner=None, global_mlp=None, depth=None,
                temporal=None, progress=None):
    initial = list(islice(frames, args.scale_frames))
    if not initial:
        raise ValueError("No frames available")
    scale_frames = len(initial)
    started = perf_counter()
    model = load_model(args, scale_frames)
    if args.device == "cuda":
        model = model.to(args.device)
        torch.cuda.synchronize()
    load_seconds = perf_counter() - started
    backend = f"PyTorch {args.device.upper()} SDPA"
    volume = None
    if args.object_region:
        from lingbot_object import ObjectVolume

        volume = ObjectVolume(args.object_region)
    if dino is not None:
        model.aggregator.patch_embed.blocks = torch.nn.ModuleList([dino.eval()])
        backend += " + ExecuTorch Vulkan FP16 (24 blocchi DINO)"
    if frame_runner is not None:
        from vulkan_dino import VulkanIndexedBlock

        model.aggregator.frame_blocks = torch.nn.ModuleList([
            VulkanIndexedBlock(frame_runner, index).eval()
            for index in range(len(model.aggregator.frame_blocks))
        ])
        backend += " + Vulkan FP16 (24 blocchi per frame)"
    if global_mlp is not None:
        from vulkan_dino import VulkanIndexedBlock

        for index, block in enumerate(model.aggregator.global_blocks):
            block.mlp = VulkanIndexedBlock(global_mlp, index).eval()
        backend += " + Vulkan FP16 (24 MLP temporali)"
    if temporal is not None:
        from vulkan_temporal import VulkanTemporalBlock

        model.aggregator.global_blocks = torch.nn.ModuleList([
            VulkanTemporalBlock(block, temporal).eval() for block in model.aggregator.global_blocks
        ])
        backend += " + Vulkan FP16 (24 temporal blocks after scale initialization)"
    if depth is not None:
        model.depth_head = depth.eval()
        backend += " + Vulkan FP16 (depth)"
    print(f"Model loaded in {load_seconds:.2f} s, {backend}", flush=True)

    def batches():
        yield initial, "scale", True
        for index, frame in enumerate(frames):
            if index + scale_frames >= (args.max_frames or args.rope_capacity):
                raise ValueError("The sequence exceeds the RoPE capacity. Increase --rope-capacity")
            retain = index % args.keyframe_interval == 0
            yield [frame], "keyframe" if retain else "frame", retain

    count = 0
    cameras = []
    runs = []
    overlap_waits = []
    payload = output / ".vertices"
    processing_started = perf_counter()
    previous_batch_finished = processing_started
    mesh_result = None
    with ExitStack() as processing, payload.open("wb") as stream:
        mesh = None
        if args.mesh != "off":
            from lingbot_mesh import FusedMesh, GridMesh

            mesh = FusedMesh(processing) if args.mesh == "tsdf" else GridMesh(processing)
        if args.overlap_heads:
            model.camera_executor = processing.enter_context(
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="lingbot-camera")
            )
        if args.overlap_dino:
            from lingbot_overlap import prefetch_batches

            scheduled = processing.enter_context(closing(
                prefetch_batches(batches(), model.aggregator, frames_tensor, overlap_waits)
            ))
        else:
            scheduled = ((*item, None) for item in batches())
        for batch, kind, retain, tensor in scheduled:
            depths, certainties, transforms, calibrations, elapsed = forward(
                model, batch, scale_frames, retain, tensor, args.device
            )
            runs.append({"phase": kind, "frames": len(batch), "seconds": elapsed})
            for index, (source, rgb) in enumerate(batch):
                transform, calibration = transforms[index], calibrations[index]
                if not np.isfinite(transform).all() or not np.isfinite(calibration).all():
                    raise ValueError(f"Non-finite pose or calibration for {source}")
                if np.any(np.diag(calibration)[:2] <= 0):
                    raise ValueError(f"Invalid focal length for {source}")
                mask = (
                    volume.mask(depths[index], certainties[index], transform, calibration, args.min_confidence)
                    if volume is not None else None
                )
                count += append_points(
                    stream, depths[index], certainties[index], rgb, transform,
                    calibration, args.point_stride, args.min_confidence, mask,
                )
                if mesh is not None:
                    mesh.add(depths[index], certainties[index], rgb, transform, calibration, args.min_confidence, mask)
                cameras.append({
                    "source": source, "phase": kind,
                    "camera_to_world": transform.tolist(), "intrinsics": calibration.tolist(),
                })
            print(f"{kind}, {len(cameras)} frames, {elapsed:.2f} s", flush=True)
            if progress is not None:
                finished = perf_counter()
                pace = (finished - previous_batch_finished) / len(batch) if kind != "scale" else None
                progress.write(len(cameras), "reconstructing", pace)
                previous_batch_finished = finished
        if mesh is not None:
            if progress is not None:
                progress.write(len(cameras), "exporting")
            mesh_result = mesh.write(output / "mesh.ply")
    model.clean_kv_cache()
    if progress is not None:
        progress.write(len(cameras), "exporting")
    write_ply(output / "scene.ply", payload, count)
    payload.unlink()
    processing_seconds = perf_counter() - processing_started
    total = sum(run["seconds"] for run in runs)
    metadata = {
        "backend": backend,
        "mode": "object" if volume is not None else "scene",
        "architecture": platform.machine(),
        "torch_version": str(torch.__version__),
        "threads": args.threads,
        "resolution": [args.image_size, args.image_size],
        "camera_iterations": args.camera_iterations,
        "cache_frames": args.cache_frames,
        "scale_frames": scale_frames,
        "keyframe_interval": args.keyframe_interval,
        "frames": len(cameras),
        "vertices": count,
        "mesh": mesh_result,
        "load_seconds": load_seconds,
        "inference_seconds": total,
        "inference_fps": None if args.overlap_dino else len(cameras) / total,
        "inference_scope": "forward_without_prefetched_dino" if args.overlap_dino else "forward_including_dino",
        "processing_seconds": processing_seconds,
        "processing_fps": len(cameras) / processing_seconds,
        "overlap_dino": args.overlap_dino,
        "overlap_heads": args.overlap_heads,
        "dino_wait_seconds": sum(overlap_waits),
        "peak_rss_kib": rss_kib(),
        "peak_rss_scope": "processo Python",
        "runs": runs,
        "cameras": cameras,
    }
    (output / "benchmark.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{len(cameras)} frames, {count} points, {metadata['processing_fps']:.3f} reconstruction FPS", flush=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--images", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--object-region", help="Object box x0,y0,x1,y1 on the first square frame, with coordinates from 0 to 1")
    parser.add_argument("--mesh", choices=("grid", "tsdf", "off"), default="grid")
    parser.add_argument("--progress-file", type=Path)
    parser.add_argument("--progress-log", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--vulkan-dino", type=Path)
    parser.add_argument("--vulkan-frames", type=Path)
    parser.add_argument("--vulkan-global-mlp", type=Path)
    parser.add_argument("--vulkan-depth", type=Path)
    parser.add_argument("--vulkan-temporal", type=Path, help="Experimental export with a fixed-size cache")
    parser.add_argument("--vulkan-runtime", type=Path)
    parser.add_argument("--overlap-dino", action="store_true")
    parser.add_argument("--overlap-heads", action="store_true")
    parser.add_argument("--sample-fps", type=float, default=2)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--rope-capacity", type=int, default=4096)
    parser.add_argument("--scale-frames", type=int, default=2)
    parser.add_argument("--cache-frames", type=int, default=8)
    parser.add_argument("--keyframe-interval", type=int, default=2)
    parser.add_argument("--camera-iterations", type=int, default=4)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--point-stride", type=int, default=4)
    parser.add_argument("--min-confidence", type=float, default=1.5)
    args = parser.parse_args()
    using_vulkan = any((args.vulkan_dino, args.vulkan_frames, args.vulkan_global_mlp, args.vulkan_depth,
                        args.vulkan_temporal))
    if using_vulkan != bool(args.vulkan_runtime):
        parser.error("--vulkan-runtime and at least one Vulkan export are required together")
    if args.device == "cuda" and (using_vulkan or not torch.cuda.is_available()):
        parser.error("--device cuda requires a CUDA-enabled PyTorch build and an available NVIDIA GPU")
    if args.object_region is not None:
        from lingbot_object import parse_region

        try:
            args.object_region = parse_region(args.object_region)
        except ValueError as error:
            parser.error(str(error))
    if args.overlap_dino and not args.vulkan_dino:
        parser.error("--overlap-dino requires --vulkan-dino")
    if args.overlap_heads and not args.vulkan_depth:
        parser.error("--overlap-heads requires --vulkan-depth")
    if args.vulkan_temporal and args.max_frames is None:
        parser.error("--vulkan-temporal requires --max-frames within the export capacity")
    if args.image_size < 56 or args.image_size % PATCH_SIZE:
        parser.error("--image-size must be a multiple of 14 and at least 56")
    for name in ("scale_frames", "cache_frames", "keyframe_interval", "camera_iterations",
                 "threads", "point_stride", "rope_capacity"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if not math.isfinite(args.sample_fps) or args.sample_fps <= 0:
        parser.error("--sample-fps must be finite and positive")
    if not math.isfinite(args.min_confidence) or args.min_confidence < 0:
        parser.error("--min-confidence must be finite and nonnegative")
    return args


def main():
    args = arguments()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    target = args.output.resolve()
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    progress = None
    if args.progress_file:
        total = video_frame_estimate(args.video, args.sample_fps, args.max_frames) if args.video else None
        progress = ReconstructionProgress(args.progress_file, total, args.progress_log)
    frames = (
        decode_video(args.video, args.image_size, args.sample_fps, args.max_frames)
        if args.video else decode_images(args.images, args.image_size)
    )
    if args.images and args.max_frames is not None:
        selected = islice(frames, args.max_frames)
    else:
        selected = frames
    with ExitStack() as evaluation:
        dino = frame_runner = global_mlp = depth = temporal = None
        try:
            if args.vulkan_runtime:
                from vulkan_dino import VulkanDepthHead, VulkanDinoBlocks, VulkanIndexedBlocks

                if args.vulkan_dino:
                    dino = evaluation.enter_context(
                        VulkanDinoBlocks(args.vulkan_dino, args.vulkan_runtime, args.image_size)
                    )
                if args.vulkan_frames:
                    frame_runner = evaluation.enter_context(
                        VulkanIndexedBlocks(args.vulkan_frames, args.vulkan_runtime, args.image_size, "frame")
                    )
                if args.vulkan_global_mlp:
                    global_mlp = evaluation.enter_context(
                        VulkanIndexedBlocks(args.vulkan_global_mlp, args.vulkan_runtime, args.image_size, "global-mlp")
                    )
                if args.vulkan_depth:
                    depth = evaluation.enter_context(
                        VulkanDepthHead(args.vulkan_depth, args.vulkan_runtime, args.image_size)
                    )
                if args.vulkan_temporal:
                    from vulkan_temporal import VulkanTemporalRunner

                    temporal = evaluation.enter_context(VulkanTemporalRunner(
                        args.vulkan_temporal, args.vulkan_runtime, args.image_size, args.scale_frames,
                        args.max_frames, args.keyframe_interval, args.cache_frames,
                    ))
            temp = evaluation.enter_context(
                tempfile.TemporaryDirectory(prefix=".lingbot-", dir=target.parent)
            )
            reconstruct(args, selected, Path(temp), dino, frame_runner, global_mlp, depth, temporal, progress)
            Path(temp).rename(target)
        finally:
            frames.close()


if __name__ == "__main__":
    main()
