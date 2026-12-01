#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from mlx_lm.models.inkling2.config import VisionArgs
from mlx_lm.models.inkling2.processor import Processor
from mlx_lm.models.inkling2.vision import VisionModel, _grid_positions, _precise_gelu, _apply_rotary_pos_emb_vision


def make_fixtures(output: Path) -> list[Path]:
    fixtures = output / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    square = np.zeros((40, 40, 3), dtype=np.uint8)
    square[:20, :20] = (220, 30, 30)
    square[:20, 20:] = (30, 200, 60)
    square[20:, :20] = (30, 70, 220)
    square[20:, 20:] = (235, 235, 235)
    rectangular = np.zeros((34, 79, 3), dtype=np.uint8)
    y, x = np.indices((34, 79))
    rectangular[..., 0] = (x * 3 + y * 5) % 256
    rectangular[..., 1] = (x * 7 + y * 2) % 256
    rectangular[..., 2] = (x + y * 11) % 256
    paths = [fixtures / "square_40x40.png", fixtures / "rect_79x34.png"]
    Image.fromarray(square).save(paths[0])
    Image.fromarray(rectangular).save(paths[1])
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    model_dir = Path(args.model)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((model_dir / "config.json").read_text())
    vision_args = VisionArgs.from_dict(config["vision_config"])
    tower = VisionModel(vision_args, config["text_config"]["hidden_size"])
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    visual = {name: shard for name, shard in index["weight_map"].items() if name.startswith("model.vision_tower.")}
    weights = []
    for shard in sorted(set(visual.values())):
        tensors = mx.load(str(model_dir / shard))
        for name, filename in visual.items():
            if filename == shard:
                weights.append((name.removeprefix("model.vision_tower."), tensors[name]))
    tower.load_weights(weights, strict=True)
    mx.eval(tower.parameters())
    processor = Processor.from_config(config)
    manifest = []
    for image_path in make_fixtures(output):
        image = processor.load_image(str(image_path))
        pixels, tokens = processor.preprocess_image(image)
        name = image_path.stem
        np.save(output / f"{name}_pixels.npy", np.asarray(pixels))
        p, m = vision_args.native_patch_size, vision_args.adapter_merge_size
        channels, height, width = pixels.shape
        rows, cols = height // (p * m), width // (p * m)
        patches = pixels.transpose(1, 2, 0).reshape(rows, m, p, cols, m, p, channels)
        patches = patches.transpose(0, 3, 1, 4, 2, 5, 6).reshape(-1, p * p * channels)
        np.save(output / f"{name}_patches.npy", np.asarray(patches))
        hidden = tower.embeddings(patches.astype(tower.embeddings.patch_embedding.weight.dtype), rows * m, cols * m)
        mx.eval(hidden)
        np.save(output / f"{name}_embedding.npy", np.asarray(hidden.astype(mx.float32)))
        hidden = tower.pre_layernorm(hidden)
        mx.eval(hidden)
        np.save(output / f"{name}_pre_layernorm.npy", np.asarray(hidden.astype(mx.float32)))
        row, col = _grid_positions(rows * m, cols * m, m)
        zero = mx.zeros((1,), dtype=row.dtype)
        cos, sin = tower.rotary_emb(mx.concatenate([zero, row + 1]), mx.concatenate([zero, col + 1]))
        np.save(output / f"{name}_cos.npy", np.asarray(cos))
        np.save(output / f"{name}_sin.npy", np.asarray(sin))
        first = tower.layers[0]
        np.save(output / f"{name}_layer_00_q_weight.npy", np.asarray(first.self_attn.q_proj.weight.astype(mx.float32)))
        np.save(output / f"{name}_layer_00_q_bias.npy", np.asarray(first.self_attn.q_proj.bias.astype(mx.float32)))
        n1 = first.layernorm_before(hidden)
        np.save(output / f"{name}_layer_00_n1.npy", np.asarray(n1.astype(mx.float32)))
        sequence_rows = n1.shape[0]
        head_shape = (sequence_rows, first.self_attn.num_heads, -1)
        q_linear = first.self_attn.q_proj(n1).reshape(head_shape)
        k_linear = first.self_attn.k_proj(n1).reshape(head_shape)
        v_linear = first.self_attn.v_proj(n1).reshape(head_shape)
        np.save(output / f"{name}_layer_00_q_linear.npy", np.asarray(q_linear.astype(mx.float32)))
        np.save(output / f"{name}_layer_00_k_linear.npy", np.asarray(k_linear.astype(mx.float32)))
        np.save(output / f"{name}_layer_00_v_linear.npy", np.asarray(v_linear.astype(mx.float32)))
        q_rot = _apply_rotary_pos_emb_vision(q_linear, cos[:, None], sin[:, None])
        k_rot = _apply_rotary_pos_emb_vision(k_linear, cos[:, None], sin[:, None])
        np.save(output / f"{name}_layer_00_q_rot.npy", np.asarray(q_rot.astype(mx.float32)))
        np.save(output / f"{name}_layer_00_k_rot.npy", np.asarray(k_rot.astype(mx.float32)))
        q_attn, k_attn, v_attn = (state.transpose(1, 0, 2)[None] for state in (q_rot, k_rot, v_linear))
        attn_flat = mx.fast.scaled_dot_product_attention(q_attn, k_attn, v_attn, scale=first.self_attn.scaling)[0].transpose(1, 0, 2).reshape(sequence_rows, -1)
        np.save(output / f"{name}_layer_00_attn_flat.npy", np.asarray(attn_flat.astype(mx.float32)))
        attention = first.self_attn.out_proj(attn_flat)
        np.save(output / f"{name}_layer_00_attention.npy", np.asarray(attention.astype(mx.float32)))
        residual1 = hidden + first.lambda_1 * attention
        np.save(output / f"{name}_layer_00_residual1.npy", np.asarray(residual1.astype(mx.float32)))
        fc1 = first.mlp.fc1(first.layernorm_after(residual1))
        np.save(output / f"{name}_layer_00_fc1.npy", np.asarray(fc1.astype(mx.float32)))
        act = _precise_gelu(fc1)
        np.save(output / f"{name}_layer_00_act.npy", np.asarray(act.astype(mx.float32)))
        fc2 = first.mlp.fc2(act)
        np.save(output / f"{name}_layer_00_fc2.npy", np.asarray(fc2.astype(mx.float32)))
        for layer_index, layer in enumerate(tower.layers):
            hidden = layer(hidden, cos, sin)
            mx.eval(hidden)
            np.save(output / f"{name}_layer_{layer_index:02d}.npy", np.asarray(hidden.astype(mx.float32)))
        features = tower.merger(hidden[1:].reshape(rows * cols, -1)).astype(mx.float32)
        mx.eval(features)
        np.save(output / f"{name}_expected.npy", np.asarray(features))
        manifest.append({
            "name": name,
            "image": str(image_path),
            "tokens": tokens,
            "grid_h": pixels.shape[1] // vision_args.native_patch_size,
            "grid_w": pixels.shape[2] // vision_args.native_patch_size,
            "hidden": features.shape[1],
        })
        print(f"{name}: tokens={tokens} features={features.shape}")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
