from __future__ import annotations

import os
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _detect_local_rank() -> int | None:
    for key in ("LOCAL_RANK", "RANK"):
        if key in os.environ:
            try:
                return int(os.environ[key])
            except ValueError:
                continue
    return None


def load_model(model_name: str = "meta-llama/Llama-3.1-8B", device: str = "cuda"):
    """
    Load causal LM with hidden_states enabled (dtype fp16 by default).
    """
    local_rank = _detect_local_rank()
    if local_rank is not None and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # If running under torchrun/SLURM, pin this rank to one GPU; otherwise auto-shard.
    if torch.cuda.is_available():
        device_map = {"": local_rank} if local_rank is not None else "auto"
        torch_dtype = torch.float16
    else:
        device_map = None
        torch_dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    return model, tokenizer


#def tokenize_with_spans(
#    tokenizer,
#    prompt: str,
#) -> Tuple[List[int], Dict[str, int]]:

    """
    Tokenize prompt while recording the end-token index of the sentinel tokens
    (</SPEC_END>, </EVID_END>, </Q_END>).
    """
    """
    Tokenize the raw prompt and record the </Q_END> position as Pques.
    """
#    print("prompt:",repr(prompt))
#    def enc(text: str) -> List[int]:
#        return tokenizer.encode(text, add_special_tokens=Fals#e)

#    def find_subseq(haystack: List[int], needle: List[int]) -> #int | None:
#        for i in range(len(haystack) - len(needle) + 1):
#            if haystack[i : i + len(needle)] == needle:
#                return i
#        return None

#    input_ids: List[int] = []
#    spans: Dict[str, int] = {}

#    if tokenizer.bos_token_id is not None:
#        input_ids.append(tokenizer.bos_token_id)

#    prompt_ids = enc(prompt)
#    input_ids.extend(prompt_ids)

#    qend_ids = enc("\n</Q_END>\n")
#    qend_start = find_subseq(input_ids, qend_ids)
#    if qend_start is None:
#        raise ValueError("Could not find </Q_END> in promp#t.")
#    spans["Pques"] = qend_start + len(qend_ids) - 1

#    return input_ids, spans

def tokenize_with_spans(tokenizer, prompt: str):
    enc_out = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = enc_out["input_ids"]
    offsets = enc_out["offset_mapping"]

    if tokenizer.bos_token_id is not None:
        input_ids = [tokenizer.bos_token_id] + input_ids
        offset_shift = 1
    else:
        offset_shift = 0

    qpos = prompt.find("</Q_END>")
    if qpos == -1:
        raise ValueError("Could not find </Q_END> in prompt.")

    qend = qpos + len("</Q_END>")
    for i, (s, e) in enumerate(offsets):
        if e >= qend:
            spans = {"Pques": i + offset_shift}
            break

    return input_ids, spans

def forward_hidden_states(model, input_ids: List[int]):
    """
    Run a forward pass to collect hidden_states (no generation).
    Returns model_output.hidden_states (tuple of layers).
    """
    device = next(model.parameters()).device
    with torch.no_grad():
        outputs = model(
            torch.tensor([input_ids], device=device),
            output_hidden_states=True,
            use_cache=False,
        )
    return outputs  # tuple: (emb, layer1, layer2, ...)


def extract_positions(hidden_states, spans: Dict[str, int]):
    """
    Slice hidden_states at the specified positions for every layer.
    Returns list of dicts: one per layer (including embedding layer at idx 0).
    """
    layers = []
    for layer_idx, hs in enumerate(hidden_states):
        layer_entry = {}
        for name, pos in spans.items():
            layer_entry[name] = hs[0, pos].detach().cpu()
        layers.append(layer_entry)
    return layers


def get_transformer_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    raise ValueError("Unsupported model architecture for layer hooks")


__all__ = [
    "load_model",
    "tokenize_with_spans",
    "forward_hidden_states",
    "extract_positions",
    "get_transformer_layers",
]
