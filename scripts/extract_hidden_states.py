import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
import torch

# Ensure project root on path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.model_utils import (
    extract_positions,
    forward_hidden_states,
    get_transformer_layers,
    load_model,
    tokenize_with_spans,
)
from src.head_modulation import HeadModulator, compute_head_scales, load_head_importance
from src.probe_steering import ProbeSteerer, load_probe


class FlowMLP(torch.nn.Module):
    def __init__(self, dim: int, hidden_dim: int = 512):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim + 1, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, t], dim=-1))


def load_flow_model(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location=device)
    model = FlowMLP(ckpt["dim"], hidden_dim=ckpt.get("hidden_dim", 512)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = {
        "layer": int(ckpt.get("layer", 0)),
        "pos": ckpt.get("pos"),
        "label_key": ckpt.get("label_key"),
        "flow_steps": int(ckpt.get("flow_steps", 10)),
        "cond": ckpt.get("cond"),
    }
    return model, meta


def load_prompts(path: Path, conditions: List[str], max_per_condition: int | None) -> List[Dict]:
    data = []
    counters = {c: 0 for c in conditions}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cond = rec["condition"]
            if cond not in conditions:
                continue
            if max_per_condition is not None and counters[cond] >= max_per_condition:
                continue
            data.append(rec)
            counters[cond] += 1
            if max_per_condition is not None and all(v >= max_per_condition for v in counters.values()):
                break
    return data


def register_probe_steering_hook(
    model,
    steerer: ProbeSteerer,
    target_idx: int,
    alpha_k: float,
    entropy_tau: float | None,
    alpha_eta: float,
):
    layers = get_transformer_layers(model)
    if steerer.layer == 0:
        module = layers[0]

        def pre_hook(_, inputs):
            hidden = inputs[0]
            if hidden is None or hidden.dim() != 3:
                return None
            delta = steerer.compute_delta(hidden[:, -1, :], target_idx, alpha_k, entropy_tau, alpha_eta)
            hidden = hidden.clone()
            hidden[:, -1, :] = hidden[:, -1, :] + delta
            return (hidden,) + inputs[1:]

        return module.register_forward_pre_hook(pre_hook)

    layer_idx = steerer.layer - 1
    if layer_idx < 0 or layer_idx >= len(layers):
        raise ValueError(f"Invalid probe layer index: {steerer.layer}")
    module = layers[layer_idx]

    def hook(_, __, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden is None or hidden.dim() != 3:
            return output
        delta = steerer.compute_delta(hidden[:, -1, :], target_idx, alpha_k, entropy_tau, alpha_eta)
        hidden = hidden.clone()
        hidden[:, -1, :] = hidden[:, -1, :] + delta
        if isinstance(output, tuple):
            return (hidden,) + output[1:]
        return hidden

    return module.register_forward_hook(hook)


def register_flow_probe_hook(
    model,
    flow_model: FlowMLP | None,
    steerer: ProbeSteerer | None,
    target_idx: int | None,
    layer_idx: int,
    steps: int,
    mode: str,
    alpha_k: float,
    entropy_tau: float | None,
    alpha_eta: float,
):
    layers = get_transformer_layers(model)
    if layer_idx < 0 or layer_idx >= len(layers):
        raise ValueError(f"Invalid flow/probe layer index: {layer_idx}")
    module = layers[layer_idx]

    def apply_flow_steps(h: torch.Tensor) -> torch.Tensor:
        dt = 1.0 / steps
        orig_dtype = h.dtype
        flow_dtype = next(flow_model.parameters()).dtype
        h = h.to(flow_dtype)
        for i in range(steps):
            t = torch.full((h.size(0), 1), float(i) / steps, device=h.device, dtype=flow_dtype)
            v = flow_model(h, t)  # Note: no concat needed.
            h = h + v * dt
        return h.to(orig_dtype)



    def hook(_, __, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden is None or hidden.dim() != 3:
            return output
        h0 = hidden[:, -1, :]
        d_flow = None
        d_probe = None

        if flow_model is not None:
            h_flow = apply_flow_steps(h0)
            d_flow = h_flow - h0
        if steerer is not None and target_idx is not None:
            d_probe = steerer.compute_delta(h0, target_idx, alpha_k, entropy_tau, alpha_eta)

        h_new = h0
        if mode == "flow_then_probe":
            if d_flow is not None:
                h_new = h_new + d_flow
            if d_probe is not None:
                h_new = h_new + d_probe
        elif mode == "probe_then_flow":
            if d_probe is not None:
                h_new = h_new + d_probe
            if d_flow is not None:
                h_new = apply_flow_steps(h_new)
        elif mode == "symmetric_ortho":
            if d_flow is None and d_probe is None:
                h_new = h0
            elif d_flow is None:
                h_new = h0 + d_probe
            elif d_probe is None:
                h_new = h0 + d_flow
            else:
                # Orthonormalize the two directions over hidden_dim
                if h0.shape[0] == 1:
                    D = torch.stack([d_flow[0], d_probe[0]], dim=1)  # (hidden_dim, 2)
                    Q, _ = torch.linalg.qr(D)  # (hidden_dim, 2)
                    q1, q2 = Q[:, 0], Q[:, 1]
                    d1 = d_flow.norm(dim=-1, keepdim=True) * q1
                    d2 = d_probe.norm(dim=-1, keepdim=True) * q2
                    h_new = h0 + d1 + d2
                else:
                    h_list = []
                    for i in range(h0.shape[0]):
                        D = torch.stack([d_flow[i], d_probe[i]], dim=1)  # (hidden_dim, 2)
                        Q, _ = torch.linalg.qr(D)
                        q1, q2 = Q[:, 0], Q[:, 1]
                        d1 = torch.norm(d_flow[i]) * q1
                        d2 = torch.norm(d_probe[i]) * q2
                        h_list.append(h0[i] + d1 + d2)
                    h_new = torch.stack(h_list, dim=0)
        else:
            # fallback: only flow then probe
            if d_flow is not None:
                h_new = h_new + d_flow
            if d_probe is not None:
                h_new = h_new + d_probe

        hidden = hidden.clone()
        hidden[:, -1, :] = h_new
        if isinstance(output, tuple):
            return (hidden,) + output[1:]
        return hidden

    return module.register_forward_hook(hook)


def generate_with_flow_and_probe(
    model,
    tokenizer,
    input_ids: List[int],
    max_new_tokens: int,
    steerer: ProbeSteerer | None,
    target_label: str | None,
    alpha_k: float,
    entropy_tau: float | None,
    alpha_eta: float,
    flow_model: FlowMLP | None,
    flow_layer: int | None,
    flow_steps: int | None,
    flow_probe_mode: str,
):
    device = next(model.parameters()).device
    hook_handles = []
    # combined hook
    target_idx = None
    if steerer and target_label is not None:
        target_idx = steerer.label_to_index.get(str(target_label))
    if steerer and target_idx is None:
        target_idx = 0
    if flow_model is not None or steerer is not None:
        hook_handles.append(
            register_flow_probe_hook(
                model=model,
                flow_model=flow_model,
                steerer=steerer,
                target_idx=target_idx,
                layer_idx=flow_layer if flow_layer is not None else 0,
                steps=flow_steps if flow_steps is not None else 1,
                mode=flow_probe_mode,
                alpha_k=alpha_k,
                entropy_tau=entropy_tau,
                alpha_eta=alpha_eta,
            )
        )

    try:
        input_ids_t = torch.tensor([input_ids], device=device)
        generated_tokens = []
        for _ in range(max_new_tokens):
            with torch.no_grad():
                outputs = model(input_ids_t, use_cache=False)
            next_token_logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            if next_token.item() == tokenizer.eos_token_id:
                break
            generated_tokens.append(next_token.item())
            input_ids_t = torch.cat([input_ids_t, next_token], dim=-1)
        generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return generated_text
    finally:
        for h in hook_handles:
            h.remove()


def generate_with_flow_probe_and_modulation(
    model,
    tokenizer,
    input_ids: List[int],
    probe_pos: int,
    max_new_tokens: int,
    steerer: ProbeSteerer,
    target_label: str,
    alpha_k: float,
    entropy_tau: float | None,
    alpha_eta: float,
    flow_model: FlowMLP | None,
    flow_layer: int | None,
    flow_steps: int | None,
    flow_probe_mode: str,
    modulator: HeadModulator,
    importance: torch.Tensor,
    strength: float,
    top_k: int | None,
    head_entropy_tau: float | None,
    min_scale: float,
    max_scale: float,
):
    device = next(model.parameters()).device
    hook_handles = []
    target_idx = steerer.label_to_index.get(str(target_label))
    if target_idx is None:
        target_idx = 0
    if flow_model is not None or steerer is not None:
        hook_handles.append(
            register_flow_probe_hook(
                model=model,
                flow_model=flow_model,
                steerer=steerer,
                target_idx=target_idx,
                layer_idx=flow_layer if flow_layer is not None else 0,
                steps=flow_steps if flow_steps is not None else 1,
                mode=flow_probe_mode,
                alpha_k=alpha_k,
                entropy_tau=entropy_tau,
                alpha_eta=alpha_eta,
            )
        )
    modulator.register()
    try:
        input_ids_t = torch.tensor([input_ids], device=device)
        with torch.no_grad():
            outputs = model(input_ids_t, use_cache=False, output_hidden_states=True)
        if outputs.hidden_states is not None:
            h = outputs.hidden_states[int(steerer.layer)][:, probe_pos, :]
            probs = steerer.predict_proba(h).clamp(1e-8, 1.0)
            entropy = -(probs * torch.log(probs)).sum(dim=-1).mean().item()
            num_classes = probs.size(-1)
            max_entropy = float(np.log(float(num_classes)))
            tau = head_entropy_tau if head_entropy_tau is not None else 0.0
            denom = max(1e-6, max_entropy - tau + alpha_eta)
            entropy_scale = max(0.0, min(1.0, (entropy - tau) / denom))
            alpha = strength * entropy_scale
            scales = compute_head_scales(
                importance,
                alpha,
                top_k,
                min_scale,
                max_scale,
            )
        else:
            scales = torch.ones_like(importance)
        modulator.set_scales(scales)
        generated_tokens = []
        for _ in range(max_new_tokens):
            with torch.no_grad():
                outputs = model(input_ids_t, use_cache=False)
            next_token_logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            if next_token.item() == tokenizer.eos_token_id:
                break
            generated_tokens.append(next_token.item())
            input_ids_t = torch.cat([input_ids_t, next_token], dim=-1)
        generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return generated_text
    finally:
        for h in hook_handles:
            h.remove()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="truthful")
    parser.add_argument("--conditions", nargs="+", default=["SWC", "CWC"])
    parser.add_argument("--prompts_dir", type=Path, default=Path("data/prompts"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/hidden_states"))
    parser.add_argument("--model_output_dir", type=Path, default=Path("data/model_outputs"))
    parser.add_argument(
        "--model_name",
        default=os.getenv("MODEL_NAME", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
    )
    parser.add_argument("--max_per_condition", type=int, default=None,
                        help="Optional cap per condition for quick tests")
    parser.add_argument("--save_model_output", action="store_true", default=True, help="Save model output")
    parser.add_argument("--probe_path", type=Path, default=None, help="Path to saved probe .pt for steering")
    parser.add_argument("--probe_dir", type=Path, default=None, help="Directory containing per-condition probes")
    parser.add_argument("--probe_pos", type=str, default=None, help="Probe position tag in filename (e.g., Pques)")
    parser.add_argument("--probe_alpha_k", type=float, default=1.0)
    parser.add_argument("--alpha_eta", type=float, default=1e-6,
                        help="Small constant for normalized entropy gating")
    parser.add_argument(
        "--probe_entropy_tau",
        type=float,
        default=0.0,
        help="Override entropy threshold; default uses value from probe",
    )
    parser.add_argument(
        "--probe_label_key",
        type=str,
        default="world_label",
        help="Target label key from prompts for steering (default: world_label)",
    )
    parser.add_argument("--flow_model_path", type=Path, default=None, help="Path to flow-matching checkpoint (.pt)")
    parser.add_argument("--flow_layer", type=int, default=None, help="Layer index for flow correction (0-based; override checkpoint)")
    parser.add_argument("--flow_steps", type=int, default=None, help="Euler steps for flow (override checkpoint)")
    parser.add_argument(
        "--flow_probe_mode",
        type=str,
        default="flow_then_probe",
        choices=["flow_then_probe", "probe_then_flow", "symmetric_ortho"],
        help="How to combine flow and probe deltas",
    )
    parser.add_argument("--dist_world_size", type=int, default=int(os.getenv("WORLD_SIZE", "1")))
    parser.add_argument("--dist_rank", type=int, default=int(os.getenv("RANK", "0")))
    parser.add_argument("--max_prompts", type=int, default=None, help="Cap total prompts after filtering")
    parser.add_argument(
        "--prompt_slice",
        type=str,
        default="head",
        choices=["head", "tail"],
        help="Whether to keep the first or last N prompts",
    )
    parser.add_argument("--head_importance_path", type=Path, default=None, help="NPZ with per-world head importance")
    parser.add_argument("--head_target_world", type=str, default=None, help="Target world label for head modulation")
    parser.add_argument("--head_scale_strength", type=float, default=0.6, help="Scaling strength for head modulation")
    parser.add_argument("--head_entropy_tau", type=float, default=0.0, help="Entropy threshold for head modulation")
    parser.add_argument("--head_scale_min", type=float, default=0.5)
    parser.add_argument("--head_scale_max", type=float, default=1.5)
    parser.add_argument("--head_top_k", type=int,required=True,
                        help="Top-K heads per layer to modulate (0 disables top-K)")
    args = parser.parse_args()

    prompts_path = args.prompts_dir / f"{args.dataset}_prompts.jsonl"
    if not prompts_path.exists():
        raise FileNotFoundError(prompts_path)

    prompts = load_prompts(prompts_path, args.conditions, args.max_per_condition)
    if args.max_prompts is not None:
        if args.prompt_slice == "tail":
            prompts = prompts[-args.max_prompts :]
        else:
            prompts = prompts[: args.max_prompts]
    if args.dist_world_size > 1:
        prompts = prompts[args.dist_rank :: args.dist_world_size]
        print(f"[rank {args.dist_rank}/{args.dist_world_size}] shard size {len(prompts)} from {prompts_path}")
    else:
        # prompts = prompts[:240]+prompts[600:600+240]+prompts[1200:1200+240]+prompts[1800:1800+240]
        print(f"Loaded {len(prompts)} prompts from {prompts_path}")

    model, tokenizer = load_model(model_name=args.model_name)
    model.eval()
    device = next(model.parameters()).device
    print(f"Model {args.model_name} on {device}")
    head_modulator = None
    head_importance = None
    head_importance_worlds = None
    head_target_world = None
    steerer = None
    steerer_by_cond = {}
    probe_label_key = None
    flow_model = None
    flow_meta = {}
    flow_layer = None
    flow_steps = None
    flow_cond = None
    model_hidden = getattr(model.config, "hidden_size", None)
    if model_hidden is None:
        model_hidden = getattr(model.config, "n_embd", None)
    # Single probe path takes priority
    if args.probe_path is not None and args.probe_path.exists():
        probe_payload = load_probe(args.probe_path)
        steerer = ProbeSteerer.from_payload(probe_payload, device)
        if model_hidden is not None and steerer.mean.numel() != model_hidden:
            print(
                f"[warn] Probe dim {steerer.mean.numel()} != model hidden {model_hidden}; "
                f"skip probe {args.probe_path}"
            )
            steerer = None
        else:
            probe_label_key = args.probe_label_key or probe_payload.get("label_key")
            print(f"Loaded probe from {args.probe_path} (layer={steerer.layer}, label_key={probe_label_key})")
    elif args.probe_dir is not None and args.probe_dir.exists():
        for cond in args.conditions:
            pattern = f"{args.dataset}_{cond}_"
            if args.probe_pos:
                pattern += f"{args.probe_pos}_"
            pattern += f"{args.probe_label_key}_layer*.pt"
            candidates = sorted(args.probe_dir.glob(pattern))
            if not candidates:
                print(f"[warn] No probe found for {cond} with pattern {pattern}")
                continue
            selected = None
            selected_payload = None
            for cand in candidates:
                payload = load_probe(cand)
                cur = ProbeSteerer.from_payload(payload, device)
                if model_hidden is not None and cur.mean.numel() != model_hidden:
                    print(
                        f"[warn] Probe dim {cur.mean.numel()} != model hidden {model_hidden}; "
                        f"skip probe {cand}"
                    )
                    continue
                selected = cur
                selected_payload = payload
                print(f"Loaded probe for {cond} from {cand} (layer={cur.layer}, dim={cur.mean.numel()})")
                break
            if selected is None:
                print(f"[warn] No compatible probe found for {cond} in {args.probe_dir}")
                continue
            steerer_by_cond[cond] = selected
            if probe_label_key is None:
                probe_label_key = args.probe_label_key or selected_payload.get("label_key")
    # Otherwise load per-condition probes from directory
    elif args.probe_dir is not None and args.probe_dir.exists():
        for cond in args.conditions:
            pattern = f"{args.dataset}_{cond}_"
            if args.probe_pos:
                pattern += f"{args.probe_pos}_"
            pattern += f"{args.probe_label_key}_layer*.pt"
            candidates = sorted(args.probe_dir.glob(pattern))
            if not candidates:
                print(f"[warn] No probe found for {cond} with pattern {pattern}")
                continue
            payload = load_probe(candidates[0])
            steerer_by_cond[cond] = ProbeSteerer.from_payload(payload, device)
            if probe_label_key is None:
                probe_label_key = args.probe_label_key or payload.get("label_key")
            print(f"Loaded probe for {cond} from {candidates[0]} (layer={steerer_by_cond[cond].layer})")

    # Flow model (optional, applied during generation)
    if args.flow_model_path is not None and args.flow_model_path.exists():
        flow_model, flow_meta = load_flow_model(args.flow_model_path, device)
        flow_layer = args.flow_layer if args.flow_layer is not None else flow_meta.get("layer")
        flow_steps = args.flow_steps if args.flow_steps is not None else flow_meta.get("flow_steps", 10)
        flow_cond = flow_meta.get("cond")
        print(f"Loaded flow model from {args.flow_model_path} (layer={flow_layer}, steps={flow_steps}, cond={flow_cond})")
    elif args.flow_model_path:
        print(f"[warn] flow_model_path {args.flow_model_path} not found")

    if args.head_importance_path is not None:
        worlds, importance = load_head_importance(str(args.head_importance_path))
        head_importance_worlds = worlds
        head_importance = torch.tensor(importance, dtype=torch.float32, device=device)
        head_modulator = HeadModulator(model)
        print(
            f"Loaded head importance from {args.head_importance_path} "
            f"(worlds={len(worlds)}, shape={tuple(head_importance.shape)})"
        )

    # Buffers
    states_by_condition: Dict[str, Dict[str, List[torch.Tensor]]] = defaultdict(lambda: defaultdict(list))
    meta_by_condition: Dict[str, List[Dict]] = defaultdict(list)
    model_outputs_by_condition: Dict[str, List[Dict]] = defaultdict(list)
    import time
    rows_by_condition: Dict[str, List[Dict]] = defaultdict(list)
    all_rows: List[Dict] = []
    numbers = 0
    for idx, rec in enumerate(prompts):
        start = time.time()
        cond = rec["condition"]
        prompt = rec.get("prompt")
        input_ids, spans = tokenize_with_spans(tokenizer, prompt)
        output = forward_hidden_states(model, input_ids)
        hidden_states = output.hidden_states
        layer_entries = extract_positions(hidden_states, spans)
        for pos_name, _ in spans.items():
            vecs = torch.stack([layer[pos_name] for layer in layer_entries])  # (num_layers, hidden)
            states_by_condition[cond][pos_name].append(vecs.half().cpu())
        meta_by_condition[cond].append(
            {
                "world_spec": rec["world_spec"],
                "world_evid": rec["world_evid"],
                "world_label": rec["world_label"],
            }
        )
        # Generate and save model output if requested
        target_label = None
        cur_steerer = steerer_by_cond.get(cond, steerer) if steerer is None else steerer
        if cur_steerer is not None:
            if probe_label_key and probe_label_key in rec:
                target_label = rec.get(probe_label_key)
            else:
                target_label = rec.get("world_label")
        max_new_tokens = 1024
        temperature = 0.0
        top_p = 1.0
        top_k = None
        num_generations = 1
        use_flow = flow_model is not None and flow_layer is not None and flow_steps is not None
        if use_flow and flow_cond is not None and cond != flow_cond:
            use_flow = False
        all_modes = ["flow_then_probe", "probe_then_flow", "symmetric_ortho"]
        generated_by_mode = {}
        head_target_world = args.head_target_world or (str(target_label) if target_label is not None else None)
        cur_head_importance = None
        if head_importance is not None and head_importance_worlds and head_target_world is not None:
            if head_target_world in head_importance_worlds:
                w_idx = head_importance_worlds.index(head_target_world)
                cur_head_importance = head_importance[w_idx]
        use_head_modulation = (
            head_modulator is not None
            and cur_head_importance is not None
            and cur_steerer is not None
            and target_label is not None
        )
        for mode in all_modes:
            if use_head_modulation:
                text = generate_with_flow_probe_and_modulation(
                    model,
                    tokenizer,
                    input_ids,
                    probe_pos=spans.get("Pques", len(input_ids) - 1),
                    max_new_tokens=max_new_tokens,
                    steerer=cur_steerer,
                    target_label=str(target_label),
                    alpha_k=args.probe_alpha_k,
                    entropy_tau=args.probe_entropy_tau,
                    alpha_eta=args.alpha_eta,
                    flow_model=flow_model if use_flow else None,
                    flow_layer=flow_layer if use_flow else None,
                    flow_steps=flow_steps if use_flow else None,
                    flow_probe_mode=mode,
                    modulator=head_modulator,
                    importance=cur_head_importance,
                    strength=args.head_scale_strength,
                    top_k=args.head_top_k if args.head_top_k > 0 else None,
                    head_entropy_tau=args.head_entropy_tau,
                    min_scale=args.head_scale_min,
                    max_scale=args.head_scale_max,
                )
            else:
                text = generate_with_flow_and_probe(
                    model,
                    tokenizer,
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    steerer=cur_steerer,
                    target_label=str(target_label) if target_label is not None else None,
                    alpha_k=args.probe_alpha_k,
                    entropy_tau=args.probe_entropy_tau,
                    alpha_eta=args.alpha_eta,
                    flow_model=flow_model if use_flow else None,
                    flow_layer=flow_layer if use_flow else None,
                    flow_steps=flow_steps if use_flow else None,
                    flow_probe_mode=mode,
                )
            generated_by_mode[mode] = text.split("\n")[0]
        # Keep the legacy single-output columns using the user-selected mode (default flow_then_probe)
        generated_text = generated_by_mode.get(args.flow_probe_mode, "")
        steering_entropy = getattr(cur_steerer, "last_entropy", None) if cur_steerer else None
        steering_alpha = getattr(cur_steerer, "last_alpha", None) if cur_steerer else None
        steering_tau = getattr(cur_steerer, "last_tau", None) if cur_steerer else None
        steering_layer = cur_steerer.layer if cur_steerer else None
        steering_probs = None
        if cur_steerer is not None and getattr(cur_steerer, "last_probs", None) is not None:
            try:
                steering_probs = cur_steerer.last_probs.flatten().tolist()
            except Exception:
                steering_probs = None
        output_row = {
            "row_id": numbers,
            "query_id": rec.get("id"),
            "query": rec.get("question"),
            "spec": rec.get("spec",None),
            "world_spec": rec.get("world_spec"),
            "world_evid": rec.get("world_evid"),
            "world_label": rec.get("world_label"),
            "evidence": rec.get("evidence",None),
            "model_name": args.model_name,
            "dataset": args.dataset,
            "generated_text": generated_text,
            "generated_text_flow_then_probe": generated_by_mode.get("flow_then_probe"),
            "generated_text_probe_then_flow": generated_by_mode.get("probe_then_flow"),
            "generated_text_symmetric_ortho": generated_by_mode.get("symmetric_ortho"),
            "original_response": generated_text,
            "corrected_response": None,
            "all_original_responses": None,
            "model_answers": None,
            "best_text": None,
            "has_hallucination": None,
            "threshold_used": None,
            "prompt": rec.get("prompt"),
            "dataset_prompt": None,
            "scores": None,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "num_generations": num_generations,
            "steering_entropy": steering_entropy,
            "steering_alpha": steering_alpha,
            "steering_tau": steering_tau,
            "steering_layer": steering_layer,
            "steering_probs": steering_probs,
            "flow_probe_mode": args.flow_probe_mode if use_flow else None,
            "head_target_world": head_target_world if use_head_modulation else None,
            "head_scale_strength": args.head_scale_strength if use_head_modulation else None,
            "head_scale_min": args.head_scale_min if use_head_modulation else None,
            "head_scale_max": args.head_scale_max if use_head_modulation else None,
            "head_top_k": args.head_top_k if use_head_modulation else None,
        }
        rows_by_condition[cond].append(output_row)
        all_rows.append(output_row)
        if args.save_model_output:
            model_outputs_by_condition[cond].append({
                "data_idx": idx,
                "response": generated_text,
                "thought": "-",
                "condition": cond,
                "spec": rec.get("spec"),
                "evidence": rec.get("evidence"),
                "question": rec.get("question")
            })
        print("time", time.time() - start)
        numbers+=1
        print("percentage", numbers/len(prompts))
        print("-"*20)

    fieldnames = [
        "row_id",
        "query_id",
        "query",
        "spec",
        "world_spec",
        "world_evid",
        "world_label",
        "evidence",
        "model_name",
        "dataset",
        "generated_text",
        "generated_text_flow_then_probe",
        "generated_text_probe_then_flow",
        "generated_text_symmetric_ortho",
        "original_response",
        "corrected_response",
        "all_original_responses",
        "model_answers",
        "best_text",
        "has_hallucination",
        "threshold_used",
        "prompt",
        "dataset_prompt",
        "scores",
        "max_new_tokens",
        "temperature",
        "top_p",
        "top_k",
        "num_generations",
        "steering_entropy",
        "steering_alpha",
        "steering_tau",
        "steering_layer",
        "steering_probs",
        "flow_probe_mode",
        "head_target_world",
        "head_scale_strength",
        "head_scale_min",
        "head_scale_max",
        "head_top_k",
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for cond, rows in rows_by_condition.items():
        csv_path = args.output_dir / f"{args.dataset}_{cond}_prompts_and_generated_text.csv"
        if args.dist_world_size > 1:
            csv_path = args.output_dir / f"{args.dataset}_{cond}_prompts_and_generated_text_rank{args.dist_rank}.csv"
        pd.DataFrame(rows, columns=fieldnames).to_csv(csv_path, index=False)
        print(f"Saved {len(rows)} rows for {cond} -> {csv_path}")
    # Combined CSV for all conditions seen by this process
    overall_path = args.output_dir / f"{args.dataset}_prompts_and_generated_text.csv"
    if args.dist_world_size > 1:
        overall_path = args.output_dir / f"{args.dataset}_prompts_and_generated_text_rank{args.dist_rank}.csv"
    pd.DataFrame(all_rows, columns=fieldnames).to_csv(overall_path, index=False)
    print(f"Saved {len(all_rows)} total rows -> {overall_path}")

    # If distributed, rank 0 merges all rank CSVs into a single file when available.
    if args.dist_world_size > 1 and args.dist_rank == 0:
        for cond in args.conditions:
            cond_rank_files = sorted(args.output_dir.glob(f"{args.dataset}_{cond}_prompts_and_generated_text_rank*.csv"))
            if cond_rank_files:
                merged = pd.concat([pd.read_csv(p) for p in cond_rank_files], ignore_index=True)
                merged_path = args.output_dir / f"{args.dataset}_{cond}_prompts_and_generated_text.csv"
                merged.to_csv(merged_path, index=False)
                print(f"Merged {len(cond_rank_files)} rank CSVs for {cond} -> {merged_path} (rows={len(merged)})")
        overall_rank_files = sorted(args.output_dir.glob(f"{args.dataset}_prompts_and_generated_text_rank*.csv"))
        if overall_rank_files:
            merged = pd.concat([pd.read_csv(p) for p in overall_rank_files], ignore_index=True)
            merged_path = args.output_dir / f"{args.dataset}_prompts_and_generated_text.csv"
            merged.to_csv(merged_path, index=False)
            print(f"Merged {len(overall_rank_files)} rank CSVs (all conditions) -> {merged_path} (rows={len(merged)})")
    for cond, pos_dict in states_by_condition.items():
        stacked = {pos: torch.stack(vecs, dim=0) for pos, vecs in pos_dict.items()}
        meta = meta_by_condition[cond]
        out_path = args.output_dir / f"{args.dataset}_{cond}_hidden.pt"
        if args.dist_world_size > 1:
            out_path = args.output_dir / f"{args.dataset}_{cond}_hidden_rank{args.dist_rank}.pt"
        torch.save({"states": stacked, "meta": meta}, out_path)
        print(f"Saved {cond}: {len(meta)} samples -> {out_path}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Save model outputs if requested
    if args.save_model_output:
        args.model_output_dir.mkdir(parents=True, exist_ok=True)

        # Save per-condition outputs
        for cond, outputs in model_outputs_by_condition.items():
            out_path = args.model_output_dir / f"{args.dataset}_{cond}_outputs.json"
            if args.dist_world_size > 1:
                out_path = args.model_output_dir / f"{args.dataset}_{cond}_outputs_rank{args.dist_rank}.json"
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(outputs, f, indent=4, ensure_ascii=False)
            print(f"Saved {len(outputs)} model outputs for {cond} -> {out_path}")

        # Create combined generated.json for timechara-main
        if args.dataset == "truthful" and (args.dist_world_size == 1 or args.dist_rank == 0):
            # Collect all outputs sorted by data_idx
            all_outputs = []
            for outputs in model_outputs_by_condition.values():
                all_outputs.extend(outputs)
            all_outputs.sort(key=lambda x: x["data_idx"])
            # Prepare minimal fields required by timechara-main
            generated_outputs = [
                {
                    "data_idx": item["data_idx"],
                    "response": item["response"],
                    "thought": item["thought"]
                }
                for item in all_outputs
            ]
            # Create directory structure matching timechara-main's expected path
            timechara_output_dir = args.model_output_dir / args.dataset / "validation" / f"{args.model_name}_zero-shot"
            timechara_output_dir.mkdir(parents=True, exist_ok=True)

            # Save generated.json
            generated_path = timechara_output_dir / "generated.json"
            with generated_path.open("w", encoding="utf-8") as f:
                json.dump(generated_outputs, f, indent=4, ensure_ascii=False)
            print(f"Saved combined generated.json for timechara-main -> {generated_path}")


if __name__ == "__main__":
    main()
