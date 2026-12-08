"""Export temporal transformer blocks with a bounded, append-only Vulkan KV cache."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torchao  # Registers operators referenced by the Vulkan partitioner.
from executorch.extension.llm.custom_ops import custom_ops  # Registers the cached attention op.
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
from executorch.exir import to_edge_transform_and_lower

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lingbot_android import load_model


class TemporalBlock(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.heads = source.attn.num_heads
        self.head_dim = source.attn.head_dim

    @staticmethod
    def rotate(tokens, frequencies):
        cos = frequencies[:, :, None, 0::2]
        sin = frequencies[:, :, None, 1::2]
        even, odd = tokens[..., 0::2], tokens[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).reshape_as(tokens)

    def project(self, tokens, frequencies):
        attn = self.source.attn
        qkv = attn.qkv(self.source.norm1(tokens))
        q, k, v = qkv.reshape(1, tokens.shape[1], 3, self.heads, self.head_dim).unbind(2)
        q = self.rotate(attn.q_norm(q), frequencies)
        k = self.rotate(attn.k_norm(k), frequencies)
        return q, k, v

    def residual(self, tokens, context):
        tokens = tokens + self.source.ls1(self.source.attn.proj(context.reshape_as(tokens)))
        return tokens + self.source.ls2(self.source.mlp(self.source.norm2(tokens)))


class CachedTemporalBlock(TemporalBlock):
    def __init__(self, source, capacity):
        super().__init__(source)
        self.capacity = capacity
        self.register_buffer("key_cache", torch.zeros(1, capacity, self.heads, self.head_dim))
        self.register_buffer("value_cache", torch.zeros_like(self.key_cache))

    def forward(self, tokens, frequencies, position):
        start = position[0].item()
        torch._check(start >= 0)
        length = tokens.shape[1]
        torch._check(start + length <= self.capacity)
        q, k, v = self.project(tokens, frequencies)
        context = torch.ops.llama.sdpa_with_kv_cache(
            q.contiguous(), k.contiguous(), v.contiguous(),
            self.key_cache, self.value_cache, start, length,
            None, 0.0, False, None,
        )
        return self.residual(tokens, context)


class ExplicitTemporalBlock(TemporalBlock):
    def forward(self, tokens, frequencies, history, mask):
        q, k, v = self.project(tokens, frequencies)
        history_k, history_v = history.reshape(1, history.shape[1], 2, self.heads, self.head_dim).unbind(2)
        key = torch.cat((history_k, k), dim=1).transpose(1, 2)
        value = torch.cat((history_v, v), dim=1).transpose(1, 2)
        scores = (q.transpose(1, 2) * (self.head_dim ** -0.5)) @ key.transpose(-2, -1)
        probabilities = (scores + mask).softmax(dim=-1)
        context = (probabilities @ value).transpose(1, 2)
        return torch.cat((self.residual(tokens, context), k.reshape_as(tokens), v.reshape_as(tokens)), dim=-1)


def temporal_positions(aggregator, size, frames, before):
    complex_positions = aggregator._get_3d_positions_streaming(
        frames, size, size, torch.device("cpu"), before, before + frames,
    )
    return complex_positions, torch.view_as_real(complex_positions[:, 0]).flatten(-2).float()


@torch.no_grad()
def validate_cache(aggregator, source, block, size, per_frame, random):
    cache = {"k_0": None, "v_0": None}
    retained = 0
    fixtures = []
    initial_history = None
    for frames, keep in ((2, True), (1, True), (1, False), (1, True)):
        tensor = torch.randn(1, frames * per_frame, aggregator.embed_dim, generator=random)
        frequencies, real_frequencies = temporal_positions(aggregator, size, frames, retained)
        position = torch.tensor([retained * per_frame], dtype=torch.long)
        cache["_skip_append"] = not keep
        expected = source(
            tensor, pos=frequencies, enable_3d_rope=True, kv_cache=cache, num_frame_per_block=frames,
        )
        actual = block(tensor, real_frequencies, position)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        fixtures.append((tensor, real_frequencies, position, expected))
        if initial_history is None:
            initial_history = torch.cat([
                cache[name].permute(0, 2, 3, 1, 4).reshape(1, frames * per_frame, aggregator.embed_dim)
                for name in ("k_0", "v_0")
            ], dim=-1)
        if keep:
            retained += frames
    block.key_cache.zero_()
    block.value_cache.zero_()
    return fixtures, initial_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--capacity-frames", type=int, default=8)
    parser.add_argument("--special-history-frames", type=int, default=0,
                        help="Reserve rows for the special tokens of evicted keyframes")
    parser.add_argument("--blocks", type=int, default=24, choices=range(1, 25), metavar="1-24")
    parser.add_argument("--explicit", action="store_true", help="Store KV in the native runner instead of the delegate")
    parser.add_argument("--query-frames", type=int, default=2, choices=(1, 2))
    parser.add_argument("--fixture", action="store_true", help="Save a sequential native-runtime check using block 0")
    args = parser.parse_args()
    if args.image_size < 56 or args.image_size % 14 or args.capacity_frames < 4:
        parser.error("Use an image size of at least 56 divisible by 14 and capacity of at least four frames")
    if args.query_frames == 1 and not args.explicit:
        parser.error("--query-frames 1 requires --explicit")
    if args.special_history_frames < 0 or (args.special_history_frames and not args.explicit):
        parser.error("--special-history-frames requires explicit history and a nonnegative value")
    torch.set_num_threads(4)
    settings = SimpleNamespace(
        weights=args.weights, image_size=args.image_size, max_frames=args.capacity_frames,
        rope_capacity=args.capacity_frames, cache_frames=args.capacity_frames, camera_iterations=4,
    )
    aggregator = load_model(settings, scale_frames=2).aggregator
    per_frame = (args.image_size // 14) ** 2 + aggregator.num_special_tokens
    history_tokens = per_frame * args.capacity_frames + args.special_history_frames * aggregator.num_special_tokens
    batch_frames = torch.export.Dim("frames", min=1, max=2)
    random = torch.Generator().manual_seed(7)
    program = {}
    fixtures = initial_history = None
    for index, source in enumerate(aggregator.global_blocks[:args.blocks]):
        block = CachedTemporalBlock(source, per_frame * args.capacity_frames).eval()
        if index == 0:
            fixtures, initial_history = validate_cache(aggregator, source, block, args.image_size, per_frame, random)
        tensor = torch.randn(1, args.query_frames * per_frame, aggregator.embed_dim, generator=random)
        _, frequencies = temporal_positions(aggregator, args.image_size, args.query_frames, 0)
        if args.explicit:
            length = history_tokens
            history = torch.zeros(1, length, 2 * aggregator.embed_dim)
            mask = torch.zeros(1, 1, 1, length + args.query_frames * per_frame)
            program[f"temporal_{index}"] = torch.export.export(
                ExplicitTemporalBlock(source).eval(), (tensor, frequencies, history, mask),
            )
        else:
            args_for_export = (tensor, frequencies, torch.tensor([0], dtype=torch.long))
            program[f"temporal_{index}"] = torch.export.export(
                block, args_for_export,
                dynamic_shapes=({1: batch_frames * per_frame}, {1: batch_frames * per_frame}, None),
            )

    lowered = to_edge_transform_and_lower(
        program, partitioner=[VulkanPartitioner({
            "force_fp16": True, "require_dynamic_shapes": not args.explicit,
        })],
    )
    methods = {}
    for name in program:
        graph = lowered.exported_program(name).graph
        calls = [node for node in graph.nodes if node.op == "call_function"]
        delegate_count = sum("executorch_call_delegate" in str(node.target) for node in calls)
        if not delegate_count:
            raise RuntimeError(f"No Vulkan delegate for {name}")
        methods[name] = {
            "delegates": delegate_count,
            "host_calls": [str(node.target) for node in calls if "executorch_call_delegate" not in str(node.target)],
        }
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "temporal.pte").open("wb") as file:
        lowered.to_executorch().write_to_file(file)
    metadata = {
        "image_size": args.image_size, "capacity_frames": args.capacity_frames, "scale_frames_max": 2,
        "cache_mode": "runner" if args.explicit else "delegate",
        "query_frames": args.query_frames,
        "special_history_frames": args.special_history_frames, "history_tokens": history_tokens,
        "tokens_per_frame": per_frame, "channels": aggregator.embed_dim, "methods": methods,
    }
    (args.output / "export.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if args.fixture:
        if args.query_frames == 1:
            initial_history.numpy().astype("<f4", copy=False).tofile(args.output / "seed.f32")
            fixtures = fixtures[1:]
        for index, (tensor, frequencies, position, expected) in enumerate(fixtures):
            root = args.output / f"step-{index}"
            root.mkdir()
            for name, value in (("x", tensor), ("rope", frequencies), ("expected", expected)):
                value.detach().numpy().astype("<f4", copy=False).tofile(root / f"{name}.f32")
            (root / "position.txt").write_text(str(position.item()), encoding="ascii")
    print(metadata)


if __name__ == "__main__":
    main()
