"""Export independent transformer computation from LingBot-Map."""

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


class FixedSpatialRoPE(torch.nn.Module):
    def __init__(self, original, positions, head_dim):
        super().__init__()
        cos, sin = original._compute_frequency_components(
            head_dim // 2, positions.shape[1], positions.device, torch.float32,
        )
        self.register_buffer("cos", torch.cat([cos[positions[..., 0]], cos[positions[..., 1]]], dim=-1))
        self.register_buffer("sin", torch.cat([sin[positions[..., 0]], sin[positions[..., 1]]], dim=-1))

    def forward(self, tokens, _):
        y1, y2, x1, x2 = tokens.chunk(4, dim=-1)
        rotated = torch.cat((-y2, y1, -x2, x1), dim=-1)
        return tokens * self.cos + rotated * self.sin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--blocks", type=int, default=24, choices=range(1, 25), metavar="1-24")
    parser.add_argument("--part", choices=("frame", "global-mlp"), default="frame")
    args = parser.parse_args()
    if args.image_size < 56 or args.image_size % 14:
        parser.error("--image-size must be a multiple of 14 and at least 56")

    torch.set_num_threads(4)
    settings = SimpleNamespace(
        weights=args.weights, image_size=args.image_size, max_frames=4,
        rope_capacity=4096, cache_frames=1, camera_iterations=4,
    )
    aggregator = load_model(settings, scale_frames=2).aggregator
    positions = aggregator._get_positions(1, 1, args.image_size, args.image_size, torch.device("cpu"))
    shape = (1, positions.shape[1], aggregator.embed_dim)
    rng = torch.Generator().manual_seed(7)
    tokens = torch.randn(shape, generator=rng)
    export = {}
    with torch.no_grad():
        if args.part == "frame":
            for index, block in enumerate(aggregator.frame_blocks[:args.blocks]):
                reference = block(tokens, pos=positions)
                block.attn.rope = FixedSpatialRoPE(block.attn.rope, positions, block.attn.head_dim)
                block.attn.fused_attn = False
                torch.testing.assert_close(block(tokens), reference, atol=1e-3, rtol=3e-4)
                export[f"frame_{index}"] = torch.export.export(block, (tokens,))
        else:
            for index, block in enumerate(aggregator.global_blocks[:args.blocks]):
                export[f"global_mlp_{index}"] = torch.export.export(block.mlp, (tokens,))

    lowered = to_edge_transform_and_lower(
        export, partitioner=[VulkanPartitioner({"force_fp16": True})],
    )
    delegated = {}
    for method in export:
        calls = [node for node in lowered.exported_program(method).graph.nodes if node.op == "call_function"]
        delegate_count = sum("executorch_call_delegate" in str(node.target) for node in calls)
        if not delegate_count:
            raise RuntimeError(f"No Vulkan delegate for {method}")
        delegated[method] = {
            "delegates": delegate_count,
            "host_calls": [str(node.target) for node in calls
                           if "executorch_call_delegate" not in str(node.target)],
        }
    args.output.mkdir(parents=True, exist_ok=False)
    program = "frames.pte" if args.part == "frame" else "global-mlp.pte"
    with (args.output / program).open("wb") as file:
        lowered.to_executorch().write_to_file(file)
    summary = {
        "part": args.part, "blocks": args.blocks, "dtype": "fp16",
        "input_shape": shape, "methods": delegated,
    }
    (args.output / "export.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
