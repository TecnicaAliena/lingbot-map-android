"""Vulkan temporal blocks for a fixed number of retained frames."""

import json
import struct

import numpy as np
import torch

from vulkan_dino import VulkanTokenRunner


class VulkanTemporalRunner(VulkanTokenRunner):
    def __init__(self, bundle, runtime, image_size, scale_frames, max_frames, interval, cache_frames):
        metadata = json.loads((bundle / "export.json").read_text(encoding="utf-8"))
        tokens = (image_size // 14) ** 2 + 6
        if (metadata["image_size"] != image_size or metadata["tokens_per_frame"] != tokens
                or metadata["channels"] != 1024 or metadata["query_frames"] != 1
                or metadata.get("special_history_frames", 0) != 0
                or metadata["cache_mode"] != "runner"
                or set(metadata["methods"]) != {f"temporal_{index}" for index in range(24)}):
            raise ValueError("A single-frame Vulkan temporal export with 24 blocks is required")
        additional_keys = (max(0, max_frames - scale_frames) + interval - 1) // interval
        self.capacity_frames = metadata["capacity_frames"]
        if (scale_frames > metadata["scale_frames_max"] or additional_keys > cache_frames
                or scale_frames + additional_keys > self.capacity_frames):
            raise ValueError("The sequence may exceed the Vulkan temporal export's fixed window")
        shape = (1, tokens, 1024)
        super().__init__(bundle / "temporal.pte", runtime, shape, "--stream-temporal-explicit")
        self.command.extend((str(self.capacity_frames), "1"))

    def _exchange(self, index, frames, start, payload, expected):
        try:
            self.process.stdin.write(struct.pack(">BBi", index, frames, start))
            for tensor in payload:
                self.process.stdin.write(tensor.numpy().astype("<f4", copy=False).tobytes())
            self.process.stdin.flush()
        except BrokenPipeError as error:
            raise RuntimeError("The Vulkan temporal runtime stopped unexpectedly") from error
        response = self.process.stdout.read(expected)
        if len(response) != expected:
            raise RuntimeError("Incomplete response from the Vulkan temporal runtime")
        return response

    def seed(self, index, key, value):
        frames = key.shape[2]
        tokens = key.shape[3]
        history = torch.cat([
            tensor.permute(0, 2, 3, 1, 4).reshape(1, frames * tokens, self.shape[-1])
            for tensor in (key, value)
        ], dim=-1)
        if self._exchange(index, 0, frames * tokens, (history,), 1) != b"\x01":
            raise RuntimeError("The Vulkan temporal runtime rejected the scale cache")

    def step(self, index, tokens, rope, retained):
        if tuple(tokens.shape) != self.shape:
            raise ValueError(f"Shape is incompatible with Vulkan temporal attention: {tuple(tokens.shape)}")
        frequencies = torch.view_as_real(rope[:, 0]).flatten(-2).float()
        response = self._exchange(
            index, 1, retained * self.shape[1], (tokens, frequencies), tokens.numel() * 4,
        )
        return torch.from_numpy(np.frombuffer(response, dtype="<f4").copy()).reshape(self.shape)


class VulkanTemporalBlock(torch.nn.Module):
    def __init__(self, source, runner):
        super().__init__()
        self.source = source
        self.runner = runner

    def forward(self, tokens, *, pos, kv_cache, global_idx, **options):
        key_name, value_name = f"k_{global_idx}", f"v_{global_idx}"
        key = kv_cache[key_name]
        if key is None:
            result = self.source(tokens, pos=pos, kv_cache=kv_cache, global_idx=global_idx, **options)
            key, value = kv_cache[key_name], kv_cache[value_name]
            self.runner.seed(global_idx, key, value)
            shape = key.shape
        else:
            result = self.runner.step(global_idx, tokens, pos, key.shape[2])
            if kv_cache.get("_skip_append", False):
                return result
            batch, heads, retained, per_frame, dimension = key.shape
            shape = (batch, heads, retained + 1, per_frame, dimension)
        # The aggregator reads cache shape to prepare its special tokens. The runner owns KV data.
        kv_cache[key_name] = torch.empty(shape, dtype=key.dtype, device="meta")
        kv_cache[value_name] = torch.empty(shape, dtype=key.dtype, device="meta")
        return result
