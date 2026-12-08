"""Export checkpoint-backed DINO blocks to ExecuTorch Vulkan."""

import argparse
import json
from pathlib import Path
import sys

import torch
import torchao  # Registers operators referenced by the Vulkan partitioner.
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
from executorch.exir import to_edge_transform_and_lower

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lingbot_android import decode_images
from lingbot_map.layers.vision_transformer import vit_large


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--blocks", type=int, default=1, choices=range(1, 25), metavar="1-24")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Export portable FP32 for an on-device reference")
    args = parser.parse_args()
    if args.image_size < 56 or args.image_size % 14:
        parser.error("--image-size must be a multiple of 14 and at least 56")

    torch.set_num_threads(4)
    with torch.device("meta"):
        backbone = vit_large(
            img_size=518, patch_size=14, num_register_tokens=4,
            interpolate_antialias=True, interpolate_offset=0.0, block_chunks=0,
            init_values=1.0,
        )
    backbone.blocks = backbone.blocks[:args.blocks]
    weights = torch.load(args.weights, map_location="cpu", mmap=True, weights_only=True)
    weights = weights.get("model", weights)
    prefix = "aggregator.patch_embed."
    state = {name: weights[prefix + name] for name in backbone.state_dict()}
    backbone.load_state_dict(state, strict=True, assign=True)
    backbone.eval()

    _, rgb = next(decode_images(args.images, args.image_size))
    frame = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    mean = frame.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = frame.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with torch.no_grad():
        tokens = backbone.prepare_tokens_with_masks((frame - mean) / std)
        segment = torch.nn.Sequential(*backbone.blocks).eval()
        reference = segment(tokens)
        for block in segment:
            block.attn.fused_attn = False
        torch.testing.assert_close(segment(tokens), reference, rtol=2e-4, atol=2e-4)

    exported = torch.export.export(segment, (tokens,))
    partitioners = [] if args.cpu else [VulkanPartitioner({"force_fp16": not args.fp32})]
    lowered = to_edge_transform_and_lower(exported, partitioner=partitioners)
    graph = lowered.exported_program().graph_module.graph
    calls = [node for node in graph.nodes if node.op == "call_function"]
    delegate_calls = sum("executorch_call_delegate" in str(node.target) for node in calls)
    if not args.cpu and delegate_calls == 0:
        raise RuntimeError("The export contains no Vulkan delegate")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "dino.pte").open("wb") as file:
        lowered.to_executorch().write_to_file(file)
    tokens.numpy().astype("<f4", copy=False).tofile(args.output / "input.f32")
    reference.numpy().astype("<f4", copy=False).tofile(args.output / "expected.f32")
    summary = {
        "blocks": args.blocks, "dtype": "fp32" if args.fp32 or args.cpu else "fp16",
        "input_shape": list(tokens.shape), "vulkan_delegate_calls": delegate_calls,
        "remaining_calls": [str(node.target) for node in calls
                            if "executorch_call_delegate" not in str(node.target)],
    }
    (args.output / "export.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
