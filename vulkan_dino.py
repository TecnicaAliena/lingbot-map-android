"""ExecuTorch Vulkan transport for DINO and the per-frame transformer blocks."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch


class VulkanTokenRunner(torch.nn.Module):
    def __init__(self, program, runtime, shape, mode, result_shape=None):
        super().__init__()
        self.program = program.resolve(strict=True)
        self.shape = shape
        self.result_shape = result_shape or shape[1:]
        directory = Path(runtime).resolve(strict=True)
        jar = (directory / "runner-all.jar").resolve(strict=True)
        self.command = [
            "/system/bin/app_process", f"-Djava.library.path={directory}",
            "/system/bin", "VulkanBenchmark", mode, str(self.program),
            str(self.shape[1]), str(self.shape[2]),
        ]
        if result_shape is not None:
            self.command.append(str(int(np.prod(result_shape))))
        self.environment = dict(os.environ, LD_LIBRARY_PATH=str(directory), CLASSPATH=str(jar))
        self.environment.pop("LD_PRELOAD", None)
        self.process = None

    def __enter__(self):
        self.process = subprocess.Popen(
            self.command, env=self.environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        if self.process.stdout.read(1) != b"\x01":
            self.__exit__(None, None, None)
            raise RuntimeError("The Vulkan runtime failed to start")
        return self

    def __exit__(self, *_):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=10)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()

    def run_tokens(self, tokens, method=None):
        if tuple(tokens.shape[1:]) != self.shape[1:]:
            raise ValueError(f"Token shape is incompatible with Vulkan {tuple(tokens.shape)}")
        rows = []
        size = int(np.prod(self.result_shape)) * 4
        for frame in tokens:
            tensor = frame.numpy().astype("<f4", copy=False)
            try:
                if method is not None:
                    self.process.stdin.write(bytes([method]))
                self.process.stdin.write(tensor.tobytes())
                self.process.stdin.flush()
            except BrokenPipeError as error:
                raise RuntimeError("The Vulkan runtime stopped unexpectedly") from error
            data = self.process.stdout.read(size)
            if len(data) != size:
                raise RuntimeError("Incomplete response from the Vulkan runtime")
            rows.append(np.frombuffer(data, dtype="<f4").reshape(self.result_shape))
        return torch.from_numpy(np.stack(rows))


class VulkanDinoBlocks(VulkanTokenRunner):
    def __init__(self, bundle, runtime, image_size):
        metadata = json.loads((bundle / "export.json").read_text(encoding="utf-8"))
        shape = (1, (image_size // 14) ** 2 + 5, 1024)
        if (metadata["blocks"] != 24 or metadata["dtype"] != "fp16"
                or not metadata["vulkan_delegate_calls"]
                or tuple(metadata["input_shape"]) != shape):
            raise ValueError(f"A Vulkan FP16 export of all 24 DINO blocks is required for shape {shape}")
        super().__init__(bundle / "dino.pte", runtime, shape, "--stream")

    def forward(self, tokens):
        return self.run_tokens(tokens)


class VulkanIndexedBlocks(VulkanTokenRunner):
    def __init__(self, bundle, runtime, image_size, part):
        metadata = json.loads((bundle / "export.json").read_text(encoding="utf-8"))
        shape = (1, (image_size // 14) ** 2 + 6, 1024)
        program, mode, prefix = {
            "frame": ("frames.pte", "--stream-frame-blocks", "frame_"),
            "global-mlp": ("global-mlp.pte", "--stream-global-mlp", "global_mlp_"),
        }[part]
        if (metadata["blocks"] != 24 or metadata["dtype"] != "fp16"
                or tuple(metadata["input_shape"]) != shape
                or set(metadata["methods"]) != {f"{prefix}{index}" for index in range(24)}):
            raise ValueError(f"A Vulkan FP16 export of {part} is required for shape {shape}")
        super().__init__(bundle / program, runtime, shape, mode)


class VulkanIndexedBlock(torch.nn.Module):
    def __init__(self, runner, index):
        super().__init__()
        self.runner = runner
        self.index = index

    def forward(self, tokens, pos=None):
        blocks = tokens.reshape(-1, *self.runner.shape[1:])
        return self.runner.run_tokens(blocks, self.index).reshape(tokens.shape)


class VulkanDepthHead(VulkanTokenRunner):
    def __init__(self, bundle, runtime, image_size):
        metadata = json.loads((bundle / "export.json").read_text(encoding="utf-8"))
        shape = (1, 4 * (image_size // 14) ** 2, 2048)
        result = (2, image_size, image_size)
        if (metadata["dtype"] != "fp16" or not metadata["delegates"]
                or tuple(metadata["input_shape"]) != shape or tuple(metadata["output_shape"]) != result):
            raise ValueError(f"A Vulkan FP16 depth export is required for shape {shape}")
        super().__init__(bundle / "depth.pte", runtime, shape, "--stream-depth", result)

    def forward(self, features, images, patch_start_idx):
        batch, frames, _, height, width = images.shape
        packed = torch.cat([layer[:, :, patch_start_idx:] for layer in features], dim=2)
        prediction = self.run_tokens(packed.reshape(batch * frames, *self.shape[1:]))
        depth = prediction[:, 0].reshape(batch, frames, height, width, 1)
        confidence = prediction[:, 1].reshape(batch, frames, height, width)
        return depth, confidence
