"""Export the causal camera head with its key/value history as an explicit input."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from executorch.exir import to_edge_transform_and_lower

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lingbot_android import load_model
from lingbot_map.heads.head_act import activate_pose
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri


class CameraWithHistory(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        self.source = source

    def forward(self, tokens, history, mask):
        head = self.source
        pose_tokens = head.token_norm(tokens)
        base = head.adaln_norm(pose_tokens)
        prediction = head.empty_pose_tokens.expand(1, tokens.shape[1], -1)
        updated = []
        for iteration in range(head.num_iterations):
            shift, scale, gate = head.poseLN_modulation(head.embed_pose(prediction)).chunk(3, dim=-1)
            current = pose_tokens + gate * (base * (1 + scale) + shift)
            for index, block in enumerate(head.trunk):
                attn = block.attn
                normalized = block.norm1(current)
                shape = (1, tokens.shape[1], attn.num_heads, attn.head_dim)
                q, k, v = attn.qkv(normalized).reshape(1, tokens.shape[1], 3, *shape[2:]).unbind(2)
                q, k = attn.q_norm(q), attn.k_norm(k)
                updated.append(torch.cat((k.flatten(2), v.flatten(2)), dim=-1))
                cached = history[iteration * head.trunk_depth + index]
                k_prev, v_prev = cached.reshape(1, cached.shape[0], 2, *shape[2:]).unbind(2)
                keys = torch.cat((k_prev, k), dim=1).transpose(1, 2)
                values = torch.cat((v_prev, v), dim=1).transpose(1, 2)
                score = (q.transpose(1, 2) * attn.scale) @ keys.transpose(-2, -1) + mask
                context = (score.softmax(dim=-1) @ values).transpose(1, 2).reshape_as(current)
                if attn.gate_proj is not None:
                    context = context * torch.sigmoid(attn.gate_proj(normalized))
                current = current + block.ls1(attn.proj(context))
                current = current + block.ls2(block.mlp(block.norm2(current)))
            delta = head.pose_branch(head.trunk_norm(current))
            prediction = delta if iteration == 0 else prediction + delta
        encoded = activate_pose(prediction, trans_act=head.trans_act, quat_act=head.quat_act, fl_act=head.fl_act)
        return encoded, torch.cat(updated, dim=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=16)
    args = parser.parse_args()
    size, capacity = 224, args.capacity
    if capacity < 4:
        parser.error("--capacity must be at least 4")
    settings = SimpleNamespace(weights=args.weights, image_size=size, max_frames=6,
                               rope_capacity=6, cache_frames=4, camera_iterations=4)
    torch.set_num_threads(4)
    camera = load_model(settings, scale_frames=2).camera_head
    assert not camera.enable_3d_rope
    channels = camera.token_norm.normalized_shape[0]
    method = CameraWithHistory(camera).eval()
    history = torch.zeros(camera.num_iterations * camera.trunk_depth, capacity, channels * 2)
    rng = torch.Generator().manual_seed(7)
    with torch.no_grad():
        count = 0
        for frames, keep in ((2, True), (1, True), (1, False), (1, True)):
            features = torch.randn((1, 2, channels), generator=rng)
            mask = torch.zeros((1, 1, 1, capacity + 2))
            mask[..., count:capacity] = -10000
            mask[..., capacity + frames:] = -10000
            for block_cache in camera.kv_cache or ():
                block_cache["_skip_append"] = not keep
            reference = camera([features[:, :frames].unsqueeze(2)], causal_inference=True,
                               num_frame_per_block=frames, num_frame_for_scale=2)[-1]
            actual, updated = method(features, history, mask)
            torch.testing.assert_close(actual[:, :frames], reference, rtol=2e-4, atol=2e-4)
            if keep:
                history[:, count:count + frames] = updated[:, :frames]
                count += frames

        class Export(torch.nn.Module):
            def __init__(self, source):
                super().__init__()
                self.camera = source

            def forward(self, features, history, mask):
                encoded, updated = self.camera(features, history, mask)
                pose, intrinsics = pose_encoding_to_extri_intri(encoded, (size, size))
                return pose, intrinsics, updated

        exported = torch.export.export(Export(method), (features, history, mask))
        program = to_edge_transform_and_lower(exported).to_executorch()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "camera.pte").open("wb") as file:
        program.write_to_file(file)
    (args.output / "export.json").write_text(json.dumps({"history_frames": capacity}) + "\n")
    print(f"Exported the camera head with {count} reference frames in the cache")


if __name__ == "__main__":
    main()
