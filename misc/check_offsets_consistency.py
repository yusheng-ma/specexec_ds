#!/usr/bin/env python3
"""
Quick test: check if MoE layers in DeepSeek-V2-Lite have consistent storage offsets.
"""

import torch
from transformers import AutoModelForCausalLM, AutoConfig
from itertools import chain

def get_storage_offsets(module):
    """Your original offset computation logic."""
    offsets = {}
    edge_offset = 0
    for name, param_or_buf in chain(module.named_parameters(), module.named_buffers()):
        assert isinstance(param_or_buf, torch.Tensor)
        nbytes = param_or_buf.nbytes
        offsets[name] = (edge_offset, edge_offset + nbytes)
        edge_offset += nbytes
    return offsets

def compare_offsets(offsets1, offsets2):
    if set(offsets1.keys()) != set(offsets2.keys()):
        print("❌ Key sets differ!")
        return False
    for k in offsets1:
        if offsets1[k] != offsets2[k]:
            print(f"❌ Offset mismatch for '{k}': {offsets1[k]} vs {offsets2[k]}")
            return False
    return True

def main():
    model_name = "deepseek-ai/DeepSeek-V2-Lite"
    print(f"Loading {model_name}...")

    # Load full model on CPU
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="cpu",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )

    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    print(f"Total layers: {config.num_hidden_layers}")

    # Check MoE layers: 1 and 2 (you can extend to more)
    layer1_moe = model.model.layers[1].mlp
    layer2_moe = model.model.layers[2].mlp

    print("\n=== Checking MoE layer 1 ===")
    offsets1 = get_storage_offsets(layer1_moe)
    print(f"Number of tensors: {len(offsets1)}")
    print(f"Total storage size: {max(v[1] for v in offsets1.values())} bytes")

    print("\n=== Checking MoE layer 2 ===")
    offsets2 = get_storage_offsets(layer2_moe)
    print(f"Number of tensors: {len(offsets2)}")
    print(f"Total storage size: {max(v[1] for v in offsets2.values())} bytes")

    print("\n=== Comparing offsets ===")
    if compare_offsets(offsets1, offsets2):
        print("✅ Offsets are identical across layers.")
    else:
        print("❌ Offsets differ! Do NOT share offsets across layers.")

if __name__ == "__main__":
    main()