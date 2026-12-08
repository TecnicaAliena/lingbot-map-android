"""Export the fixed-resolution DPT depth head to ExecuTorch Vulkan."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torchao  # Registers operators referenced by the Vulkan partitioner.
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
from executorch.exir import to_edge_transform_and_lower

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lingbot_android import load_model


class PackedDepthHead(torch.nn.Module):
    def __init__(self, head, size):
        super().__init__()
        self.head = head
        self.size = size
        self.patch_count = (size // 14) ** 2

    @staticmethod
    def position_key(tensor):
        return "position_" + "_".join(str(size) for size in tensor.shape[1:])

    def freeze_positions(self, packed):
        original = self.head._apply_pos_embed

        def capture(tensor, width, height, ratio=0.1):
            name = self.position_key(tensor)
            self.register_buffer(name, original(torch.zeros_like(tensor), width, height, ratio))
            return original(tensor, width, height, ratio)

        self.head._apply_pos_embed = capture
        try:
            with torch.no_grad():
                reference = self(packed)
        finally:
            self.head._apply_pos_embed = original

        def apply(tensor, _width, _height, ratio=0.1):
            return tensor + getattr(self, self.position_key(tensor))

        self.head._apply_pos_embed = apply
        with torch.no_grad():
            torch.testing.assert_close(self(packed), reference, rtol=1e-5, atol=1e-5)

    def forward(self, packed):
        features = [tokens.unsqueeze(1) for tokens in packed.split(self.patch_count, dim=1)]
        image_shape = packed.new_empty((1, 1, 3, self.size, self.size))
        depth, confidence = self.head(features, image_shape, patch_start_idx=0)
        return torch.stack((depth.reshape(self.size, self.size),
                            confidence.reshape(self.size, self.size)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()
    if args.image_size < 56 or args.image_size % 14:
        parser.error("--image-size must be a multiple of 14 and at least 56")

    torch.set_num_threads(4)
    settings = SimpleNamespace(
        weights=args.weights, image_size=args.image_size, max_frames=4,
        rope_capacity=4096, cache_frames=1, camera_iterations=4,
    )
    head = PackedDepthHead(load_model(settings, scale_frames=2).depth_head, args.image_size).eval()
    shape = (1, 4 * (args.image_size // 14) ** 2, 2048)
    packed = torch.randn(shape, generator=torch.Generator().manual_seed(7))
    head.freeze_positions(packed)
    exported = torch.export.export(head, (packed,))
    lowered = to_edge_transform_and_lower(
        exported, partitioner=[VulkanPartitioner({"force_fp16": True})],
    )
    calls = [node for node in lowered.exported_program().graph.nodes if node.op == "call_function"]
    delegates = sum("executorch_call_delegate" in str(node.target) for node in calls)
    if not delegates:
        raise RuntimeError("No Vulkan delegate in the depth head")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "depth.pte").open("wb") as file:
        lowered.to_executorch().write_to_file(file)
    summary = {
        "dtype": "fp16", "input_shape": shape, "output_shape": [2, args.image_size, args.image_size],
        "delegates": delegates,
        "host_calls": [str(node.target) for node in calls if "executorch_call_delegate" not in str(node.target)],
    }
    (args.output / "export.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
