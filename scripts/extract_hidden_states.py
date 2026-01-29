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
    load_model,
    tokenize_with_spans,
)
from src.head_modulation import HeadModulator, compute_head_scales, load_head_importance
from src.probe_steering import ProbeSteerer, load_probe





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


def _greedy_generate(model, tokenizer, input_ids: List[int], max_new_tokens: int) -> str:
    device = next(model.parameters()).device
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
    return tokenizer.decode(generated_tokens, skip_special_tokens=True)


def generate_with_head_modulation(
    model,
    tokenizer,
    input_ids: List[int],
    probe_pos: int,
    max_new_tokens: int,
    probe: ProbeSteerer | None,
    alpha_eta: float,
    modulator: HeadModulator,
    importance: torch.Tensor,
    strength: float,
    top_k: int | None,
    head_entropy_tau: float | None,
    min_scale: float,
    max_scale: float,
) -> str:
    device = next(model.parameters()).device
    modulator.register()
    input_ids_t = torch.tensor([input_ids], device=device)
    with torch.no_grad():
        outputs = model(input_ids_t, use_cache=False, output_hidden_states=True)

    scales = torch.ones_like(importance)
    if probe is not None and outputs.hidden_states is not None:
        h = outputs.hidden_states[int(probe.layer)][:, probe_pos, :]
        probs = probe.predict_proba(h).clamp(1e-8, 1.0)
        p_hat = probs.max(dim=-1).values
        p_hat = torch.clamp(p_hat, 1e-8, 1.0 - 1e-8)
        entropy = -(p_hat * torch.log(p_hat) + (1.0 - p_hat) * torch.log(1.0 - p_hat))
        entropy = float(entropy.mean().item())
        max_entropy = float(np.log(2.0))
        tau = head_entropy_tau if head_entropy_tau is not None else 0.0
        denom = max(1e-6, max_entropy - tau + alpha_eta)
        alpha = max(0.0, min(1.0, (entropy - tau) / denom))
        scales = compute_head_scales(
            importance,
            strength * alpha,
            top_k,
            min_scale,
            max_scale,
        )
    modulator.set_scales(scales)
    return _greedy_generate(model, tokenizer, input_ids, max_new_tokens)


def _load_probes(
    *,
    dataset: str,
    conditions: list[str],
    probe_path: Path | None,
    probe_dir: Path | None,
    probe_pos: str | None,
    probe_label_key_arg: str,
    model_hidden: int | None,
    device: torch.device,
):
    probe_label_key = None
    probe_default: ProbeSteerer | None = None
    probe_by_cond: dict[str, ProbeSteerer] = {}

    if probe_path is not None and probe_path.exists():
        probe_payload = load_probe(probe_path)
        probe_default = ProbeSteerer.from_payload(probe_payload, device)
        if model_hidden is not None and probe_default.mean.numel() != model_hidden:
            print(
                f"[warn] Probe dim {probe_default.mean.numel()} != model hidden {model_hidden}; "
                f"skip probe {probe_path}"
            )
            probe_default = None
        else:
            probe_label_key = probe_label_key_arg or probe_payload.get("label_key")
            print(f"Loaded probe from {probe_path} (layer={probe_default.layer}, label_key={probe_label_key})")
        return probe_default, probe_by_cond, probe_label_key

    if probe_dir is None or not probe_dir.exists():
        return probe_default, probe_by_cond, probe_label_key

    for cond in conditions:
        pattern = f"{dataset}_{cond}_"
        if probe_pos:
            pattern += f"{probe_pos}_"
        pattern += f"{probe_label_key_arg}_layer*.pt"
        candidates = sorted(probe_dir.glob(pattern))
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
            print(f"[warn] No compatible probe found for {cond} in {probe_dir}")
            continue
        probe_by_cond[cond] = selected
        if probe_label_key is None:
            probe_label_key = probe_label_key_arg or selected_payload.get("label_key")

    return probe_default, probe_by_cond, probe_label_key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="timechara")
    parser.add_argument("--conditions", nargs="+", default=["SWC", "CWC"])
    parser.add_argument("--prompts_dir", type=Path, default=Path("data/prompts"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/hidden_states"))
    parser.add_argument("--model_output_dir", type=Path, default=Path("data/model_outputs"))
    parser.add_argument(
        "--model_name",
        default=os.getenv("MODEL_NAME", "meta-llama/Llama-3.1-8B"),
    )
    parser.add_argument("--max_per_condition", type=int, default=None,
                        help="Optional cap per condition for quick tests")
    parser.add_argument("--max_new_tokens", type=int, default=0, help="Greedy generation length; 0 disables generation")
    parser.add_argument("--save_model_output", action="store_true", default=False, help="Save model output JSON (requires generation)")
    parser.add_argument("--probe_path", type=Path, default=None, help="Path to saved probe .pt (entropy monitor)")
    parser.add_argument("--probe_dir", type=Path, default=None, help="Directory containing per-condition probes")
    parser.add_argument("--probe_pos", type=str, default=None, help="Probe position tag in filename (e.g., Pques)")
    parser.add_argument("--alpha_eta", type=float, default=1e-6,
                        help="Small constant for normalized entropy gating")
    parser.add_argument(
        "--probe_label_key",
        type=str,
        default="world_label",
        help="Target label key in prompts (default: world_label)",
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
    parser.add_argument("--head_top_k", type=int, default=0, help="Top-K heads per layer to modulate (0 disables top-K)")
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
        print(f"Loaded {len(prompts)} prompts from {prompts_path}")

    model, tokenizer = load_model(model_name=args.model_name)
    model.eval()
    device = next(model.parameters()).device
    print(f"Model {args.model_name} on {device}")
    head_modulator = None
    head_importance = None
    head_importance_worlds = None
    head_target_world = None
    model_hidden = getattr(model.config, "hidden_size", None)
    if model_hidden is None:
        model_hidden = getattr(model.config, "n_embd", None)
    probe_default, probe_by_cond, probe_label_key = _load_probes(
        dataset=args.dataset,
        conditions=args.conditions,
        probe_path=args.probe_path,
        probe_dir=args.probe_dir,
        probe_pos=args.probe_pos,
        probe_label_key_arg=args.probe_label_key,
        model_hidden=model_hidden,
        device=device,
    )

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
        generated_text = ""
        if args.max_new_tokens > 0:
            # Target world label (for selecting per-world head importance)
            target_world = args.head_target_world
            if target_world is None:
                if probe_label_key and probe_label_key in rec:
                    target_world = str(rec.get(probe_label_key))
                else:
                    target_world = str(rec.get("world_label"))

            cur_head_importance = None
            if head_importance is not None and head_importance_worlds and target_world is not None:
                if target_world in head_importance_worlds:
                    w_idx = head_importance_worlds.index(target_world)
                    cur_head_importance = head_importance[w_idx]

            cur_probe = probe_default if probe_default is not None else probe_by_cond.get(cond)
            use_head_modulation = head_modulator is not None and cur_head_importance is not None
            if use_head_modulation:
                generated_text = generate_with_head_modulation(
                    model,
                    tokenizer,
                    input_ids,
                    probe_pos=spans.get("Pques", len(input_ids) - 1),
                    max_new_tokens=args.max_new_tokens,
                    probe=cur_probe,
                    alpha_eta=args.alpha_eta,
                    modulator=head_modulator,
                    importance=cur_head_importance,
                    strength=args.head_scale_strength,
                    top_k=args.head_top_k if args.head_top_k > 0 else None,
                    head_entropy_tau=args.head_entropy_tau,
                    min_scale=args.head_scale_min,
                    max_scale=args.head_scale_max,
                )
            else:
                generated_text = _greedy_generate(model, tokenizer, input_ids, args.max_new_tokens)
            generated_text = generated_text.split("\n")[0]
        output_row = {
            "query_id": rec.get("id"),
            "query": rec.get("question"),
            "spec": rec.get("spec"),
            "world_spec": rec.get("world_spec"),
            "world_evid": rec.get("world_evid"),
            "world_label": rec.get("world_label"),
            "evidence": rec.get("evidence"),
            "generated_text": generated_text,
            "prompt": rec.get("prompt"),
        }
        rows_by_condition[cond].append(output_row)
        all_rows.append(output_row)
        if args.save_model_output and args.max_new_tokens > 0:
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

    if args.max_new_tokens > 0:
        fieldnames = [
            "query_id",
            "query",
            "spec",
            "world_spec",
            "world_evid",
            "world_label",
            "evidence",
            "generated_text",
            "prompt",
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

    if args.max_new_tokens > 0:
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
    if args.save_model_output and args.max_new_tokens > 0:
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
        if args.dataset and (args.dist_world_size == 1 or args.dist_rank == 0):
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
