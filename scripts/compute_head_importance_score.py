import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Ensure project root on path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.model_utils import get_transformer_layers, tokenize_with_spans
from src.world_score import ScoreNet, load_score_checkpoint, score_predict


def load_hidden(path: Path) -> Dict:
    return torch.load(path, map_location="cpu")


def load_prompts(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def reshape_attn_output(attn_output: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    # attn_output: (batch, seq, hidden) -> (batch, heads, seq, head_dim)
    if attn_output.dim() != 3:
        return attn_output
    batch, seq, hidden = attn_output.shape
    if hidden != num_heads * head_dim:
        return attn_output
    return attn_output.view(batch, seq, num_heads, head_dim).transpose(1, 2)


def collect_head_means(
    model,
    tokenizer,
    prompts: List[Dict],
    world_to_idx: Dict[str, int],
    max_samples: int | None,
) -> Dict[str, torch.Tensor]:
    layers = get_transformer_layers(model)
    num_layers = len(layers)
    num_heads = model.config.num_attention_heads
    head_dim = model.config.hidden_size // num_heads

    sums = {
        w: torch.zeros((num_layers, num_heads, head_dim), dtype=torch.float32)
        for w in world_to_idx.keys()
    }
    counts = {w: 0 for w in world_to_idx.keys()}

    for i, rec in enumerate(prompts):
        if max_samples is not None and i >= max_samples:
            break
        world = str(rec.get("world_label"))
        if world not in world_to_idx:
            continue
        prompt = rec.get("prompt")
        input_ids, spans = tokenize_with_spans(tokenizer, prompt)
        pos = spans["Pques"]

        attn_cache: List[torch.Tensor] = [None] * num_layers
        hooks = []

        for layer_idx, layer in enumerate(layers):
            attn = getattr(layer, "self_attn", layer)

            def hook(module, _, output, layer_idx=layer_idx):
                attn_out = output[0] if isinstance(output, tuple) else output
                attn_out = reshape_attn_output(attn_out, num_heads, head_dim)
                attn_cache[layer_idx] = attn_out.detach().cpu()

            hooks.append(attn.register_forward_hook(hook))

        with torch.no_grad():
            _ = model(
                torch.tensor([input_ids], device=next(model.parameters()).device),
                output_hidden_states=False,
                use_cache=False,
            )

        for h in hooks:
            h.remove()

        for layer_idx in range(num_layers):
            attn_out = attn_cache[layer_idx]
            if attn_out is None:
                continue
            vecs = attn_out[0, :, pos, :]  # (heads, head_dim)
            sums[world][layer_idx] += vecs
        counts[world] += 1

    means = {}
    for w, total in counts.items():
        if total == 0:
            continue
        means[w] = sums[w] / float(total)
    return means


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden_path", type=Path, required=True)
    parser.add_argument("--prompts_path", type=Path, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--score_model_path", type=Path, required=True)
    parser.add_argument("--out_path", type=Path, required=True)
    parser.add_argument("--max_prompts", type=int, default=None, help="Cap total prompts after filtering")
    parser.add_argument(
        "--prompt_slice",
        type=str,
        default="head",
        choices=["head", "tail"],
        help="Whether to keep the first or last N prompts",
    )
    parser.add_argument("--max_samples", type=int, default=64, help="Cap samples for importance calculation")
    parser.add_argument("--mean_samples", type=int, default=256, help="Samples used to estimate head means")
    parser.add_argument(
        "--patch_mode",
        type=str,
        default="mean",
        choices=["mean", "zero"],
        help="Head replacement mode: same-world mean or zero vector",
    )
    parser.add_argument(
        "--importance_mode",
        type=str,
        default="norm",
        choices=["norm", "signed"],
        help="Importance metric: L2 norm (non-negative) or signed projection onto base_dir",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)

    ckpt = load_score_checkpoint(args.score_model_path, device=torch.device("cpu"))
    world_to_idx = ckpt.world_to_idx

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()

    prompts = [r for r in load_prompts(args.prompts_path) if r.get("condition") == "SWC"]
    if args.max_prompts is not None:
        if args.prompt_slice == "tail":
            prompts = prompts[-args.max_prompts :]
        else:
            prompts = prompts[: args.max_prompts]
    obj = load_hidden(args.hidden_path)
    if ckpt.pos not in obj["states"]:
        raise KeyError(f"Position {ckpt.pos} not in {args.hidden_path}")
    hidden_states = obj["states"][ckpt.pos].float()
    meta = obj["meta"]

    # Collect same-world head means (replacement baseline)
    head_means = None
    if args.patch_mode == "mean":
        head_means = collect_head_means(
            model, tokenizer, prompts, world_to_idx, max_samples=args.mean_samples
        )

    layers = get_transformer_layers(model)
    num_layers = len(layers)
    num_heads = model.config.num_attention_heads
    head_dim = model.config.hidden_size // num_heads

    importance = {
        w: torch.zeros((num_layers, num_heads), dtype=torch.float32)
        for w in world_to_idx.keys()
    }
    counts = {w: 0 for w in world_to_idx.keys()}

    indices = np.arange(len(prompts))
    if args.max_samples is not None:
        indices = indices[: min(len(indices), args.max_samples)]

    device = next(model.parameters()).device
    score_model = ScoreNet(
        dim=ckpt.dim,
        num_worlds=len(world_to_idx),
        hidden_dim=ckpt.hidden_dim,
        time_dim=ckpt.time_dim,
    ).to(device)
    score_model.load_state_dict(ckpt.state_dict)
    score_model.eval()

    for idx in indices:
        rec = prompts[int(idx)]
        world = str(rec.get("world_label"))
        if world not in world_to_idx:
            continue
        if args.patch_mode == "mean" and (head_means is None or world not in head_means):
            continue
        counts[world] += 1
        prompt = rec.get("prompt")
        input_ids, spans = tokenize_with_spans(tokenizer, prompt)
        pos = spans["Pques"]

        input_tensor = torch.tensor([input_ids], device=device)
        with torch.no_grad():
            outputs = model(input_tensor, output_hidden_states=True, use_cache=False)
        h = outputs.hidden_states[ckpt.layer][0, pos, :]

        t = torch.full((1, 1), 0.5, device=device)
        sigma = ckpt.sigma_min * (ckpt.sigma_max / ckpt.sigma_min) ** t
        eps = torch.randn_like(h).unsqueeze(0)
        h_noisy = h.unsqueeze(0) + sigma * eps
        w_idx = torch.tensor([world_to_idx[world]], device=device)
        base_eps = score_predict(score_model, h_noisy, t, w_idx, ckpt.mean, ckpt.scale)
        base_dir = (-base_eps / sigma).squeeze(0)

        for layer_idx in range(num_layers):
            layer = layers[layer_idx]
            attn = getattr(layer, "self_attn", layer)

            for head_idx in range(num_heads):
                if args.patch_mode == "mean":
                    patch_vec = head_means[world][layer_idx, head_idx].to(device)
                else:
                    patch_vec = torch.zeros((head_dim,), device=device, dtype=h.dtype)

                def hook(module, _, output, layer_idx=layer_idx, head_idx=head_idx, patch_vec=patch_vec):
                    attn_out = output[0] if isinstance(output, tuple) else output
                    attn_out = reshape_attn_output(attn_out, num_heads, head_dim)
                    if attn_out.dim() != 4:
                        return output
                    attn_out = attn_out.clone()
                    attn_out[0, head_idx, pos, :] = patch_vec
                    attn_out = attn_out.transpose(1, 2).contiguous().view(1, attn_out.size(2), -1)
                    if isinstance(output, tuple):
                        return (attn_out,) + output[1:]
                    return attn_out

                handle = attn.register_forward_hook(hook)
                with torch.no_grad():
                    patched = model(input_tensor, output_hidden_states=True, use_cache=False)
                handle.remove()

                h_p = patched.hidden_states[ckpt.layer][0, pos, :]
                h_noisy_p = h_p.unsqueeze(0) + sigma * eps
                eps_p = score_predict(score_model, h_noisy_p, t, w_idx, ckpt.mean, ckpt.scale)
                dir_p = (-eps_p / sigma).squeeze(0)
                delta = base_dir - dir_p
                if args.importance_mode == "signed":
                    denom = base_dir.norm().clamp_min(1e-6)
                    score = torch.dot(base_dir, delta) / denom
                    importance[world][layer_idx, head_idx] += score.item()
                else:
                    importance[world][layer_idx, head_idx] += delta.norm().item()

    worlds = sorted([w for w in importance.keys() if counts[w] > 0])
    if not worlds:
        raise ValueError("No worlds matched for importance computation.")
    importance_stack = np.stack(
        [(importance[w] / float(counts[w])).cpu().numpy() for w in worlds], axis=0
    )

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out_path,
        worlds=np.array(worlds),
        importance=importance_stack,
        pos=ckpt.pos,
        label_key=ckpt.label_key,
        layer=ckpt.layer,
    )
    print(f"Saved head importance -> {args.out_path}")


if __name__ == "__main__":
    main()
