"""Measure the wall time of each stage of the regular Android reconstruction."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from functools import wraps
import json
import os
from pathlib import Path
import sys
from threading import Lock, get_ident, local
from time import perf_counter

STARTED = perf_counter()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lingbot_android as runner
from lingbot_map.aggregator.base import AggregatorBase
from lingbot_map.aggregator.stream import AggregatorStream
from lingbot_map.layers.vision_transformer import DinoVisionTransformer
from lingbot_map.models.gct_base import GCTBase
from lingbot_map.models.gct_stream import GCTStream
from vulkan_dino import VulkanDinoBlocks, VulkanTokenRunner


class StageProfiler:
    def __init__(self):
        self.thread = local()
        self.lock = Lock()
        self.main_thread = get_ident()
        self.seconds = defaultdict(float)
        self.calls = defaultdict(int)
        self.worker_seconds = defaultdict(float)

    @contextmanager
    def measure(self, name):
        if not hasattr(self.thread, "stack"):
            self.thread.stack = []
        stack = self.thread.stack
        entry = [perf_counter(), 0.0]
        stack.append(entry)
        try:
            yield
        finally:
            elapsed = perf_counter() - entry[0]
            stack.pop()
            duration = elapsed - entry[1]
            with self.lock:
                self.seconds[name] += duration
                self.calls[name] += 1
                if get_ident() != self.main_thread:
                    self.worker_seconds[name] += duration
            if stack:
                stack[-1][1] += elapsed

    def wrap(self, owner, method, name):
        original = getattr(owner, method)

        @wraps(original)
        def timed(*args, **kwargs):
            with self.measure(name):
                return original(*args, **kwargs)

        setattr(owner, method, timed)

    def wrap_video_decoder(self):
        original = runner.decode_video

        @wraps(original)
        def timed(*args, **kwargs):
            frames = original(*args, **kwargs)
            try:
                while True:
                    with self.measure("video_frame_read"):
                        frame = next(frames, None)
                    if frame is None:
                        return
                    yield frame
            finally:
                with self.measure("video_frame_read"):
                    frames.close()

        runner.decode_video = timed


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--profile-output", required=True, type=Path)
    profile_args, reconstruction_args = parser.parse_known_args()
    sys.argv[1:] = reconstruction_args
    os.environ["LINGBOT_PROFILE_VULKAN"] = "1"

    profile = StageProfiler()
    profile.wrap_video_decoder()
    for owner, method, name in (
        (runner, "load_model", "cpu_model_load"),
        (runner, "forward", "prepare_frame_and_unpack"),
        (runner, "pose_encoding_to_extri_intri", "decode_camera_geometry"),
        (runner, "append_points", "project_and_filter_points"),
        (runner, "write_ply", "write_ply"),
        (VulkanTokenRunner, "__enter__", "vulkan_start"),
        (VulkanTokenRunner, "__exit__", "vulkan_stop"),
        (VulkanDinoBlocks, "forward", "dino_roundtrip"),
        (DinoVisionTransformer, "prepare_tokens_with_masks", "patch_embedding"),
        (DinoVisionTransformer, "forward_features", "dino_normalization"),
        (AggregatorBase, "_embed_images", "normalize_and_special_tokens"),
        (GCTStream, "_aggregate_features", "aggregator_bookkeeping"),
        (AggregatorBase, "forward", "aggregator_bookkeeping"),
        (AggregatorBase, "_process_frame_attention", "frame_attention_blocks"),
        (AggregatorStream, "_process_global_attention", "global_attention_blocks"),
        (GCTBase, "_predict_camera", "camera_head"),
        (GCTBase, "_predict_depth", "depth_head"),
        (GCTBase, "forward", "other_model_work"),
    ):
        profile.wrap(owner, method, name)

    started = perf_counter()
    with profile.measure("reconstruction_bookkeeping"):
        runner.main()
    elapsed = perf_counter() - started
    result = {
        "wall_seconds": elapsed,
        "python_startup_seconds": started - STARTED,
        "worker_seconds": dict(profile.worker_seconds),
        "stages": {name: {"seconds": seconds, "calls": profile.calls[name]}
                   for name, seconds in profile.seconds.items()},
    }
    profile_args.profile_output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
