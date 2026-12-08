"""Export the LingBot DINO stem and token preparation for a native Android caller."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from executorch.exir import to_edge_transform_and_lower

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lingbot_android import load_model


class Stem(torch.nn.Module):
    def __init__(self, aggregator, frame):
        super().__init__()
        dino = aggregator.patch_embed
        self.patch = dino.patch_embed
        self.cls = dino.cls_token
        self.registers = dino.register_tokens
        self.register_buffer("mean", aggregator._resnet_mean.reshape(1, 3, 1, 1))
        self.register_buffer("std", aggregator._resnet_std.reshape(1, 3, 1, 1))
        patches = (frame.shape[-1] // aggregator.patch_size) ** 2
        tokens = frame.new_zeros((1, patches + 1, aggregator.embed_dim))
        self.register_buffer("position", dino.interpolate_pos_encoding(tokens, *frame.shape[-2:]))

    def forward(self, image):
        tokens = self.patch((image - self.mean) / self.std)
        tokens = torch.cat((self.cls, tokens), dim=1) + self.position
        return torch.cat((tokens[:, :1], self.registers, tokens[:, 1:]), dim=1)


class PrepareTokens(torch.nn.Module):
    def __init__(self, aggregator, special):
        super().__init__()
        self.norm = aggregator.patch_embed.norm
        self.skip = aggregator.patch_embed.num_register_tokens + 1
        self.register_buffer("special", special)

    def forward(self, tokens):
        return torch.cat((self.special, self.norm(tokens)[:, self.skip:]), dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    size = 224
    settings = SimpleNamespace(weights=args.weights, image_size=size, max_frames=4,
                               rope_capacity=4, cache_frames=4, camera_iterations=4)
    torch.set_num_threads(4)
    aggregator = load_model(settings, scale_frames=2).aggregator
    rng = torch.Generator().manual_seed(7)
    with torch.no_grad():
        frame = torch.rand((1, 3, size, size), generator=rng)
        stem = Stem(aggregator, frame).eval()
        reference = aggregator.patch_embed.prepare_tokens_with_masks((frame - stem.mean) / stem.std)
        torch.testing.assert_close(stem(frame), reference)
        intermediate = torch.randn(reference.shape, generator=rng)
        special = aggregator._prepare_special_tokens(1, 3, 3, aggregator.embed_dim, 2)
        methods = {"stem": torch.export.export(stem, (frame,))}
        for index, name in enumerate(("first", "scale", "stream")):
            stage = PrepareTokens(aggregator, special[index:index + 1]).eval()
            methods[name] = torch.export.export(stage, (intermediate,))
        program = to_edge_transform_and_lower(methods).to_executorch()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "stem.pte").open("wb") as file:
        program.write_to_file(file)
    (args.output / "export.json").write_text(json.dumps({
        "image_size": size, "tokens_per_frame": special.shape[1] + (size // 14) ** 2,
        "dino_tokens": reference.shape[1], "channels": aggregator.embed_dim,
    }, indent=2) + "\n")
    frame.numpy().tofile(args.output / "input.f32")
    reference.numpy().tofile(args.output / "expected.f32")
    positions = aggregator._get_3d_positions_streaming(6, size, size, frame.device, 0, 6)
    torch.view_as_real(positions[:, 0]).flatten(-2).numpy().astype("<f4").tofile(args.output / "rope.f32")
    print("Exported the stem and token preparation at 224 px")


if __name__ == "__main__":
    main()
