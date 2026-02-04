#!/usr/bin/env python3
"""
Minimal test to check if offloaded MoE layer runs at full GPU speed.
Assumes DeepSeek-V2-Lite model is available.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from copy import deepcopy

# --- Paste your classes here (or import from modules) ---
# We assume: ModuleWithStorage, ExpertOffloadingCache, MoELayerWithOffload are available
from offloading.storage_wrapper import ModuleWithStorage
from offloading.offload_engine import ExpertOffloadingCache, MoELayerWithOffload

def deepcopy_module(module: nn.Module) -> nn.Module:
    original_device = next(module.parameters()).device
    cpu_copy = deepcopy(module.to("cpu"))
    return cpu_copy.to(original_device)

def main():
    model_name = "deepseek-ai/DeepSeek-V2-Lite"
    device = torch.device("cuda:0")
    dtype = torch.float16

    print("Loading full model...")
    full_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="cpu",
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # Use layer 1 (MoE layer)
    layer_id = 1
    real_moe_layer = full_model.model.layers[layer_id].mlp
    num_experts = len(real_moe_layer.experts)
    print(f"MoE layer {layer_id}: {num_experts} experts")

    # === Test 1: Full GPU baseline ===
    print("\n[TEST 1] Full GPU MoE layer")
    gpu_layer = deepcopy(real_moe_layer).to(device=device, dtype=dtype).eval()
    x = torch.randn(1, 8, 2048, device=device, dtype=dtype)  # 8 tokens

    # Warmup
    with torch.no_grad():
        _ = gpu_layer(x)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(100):
        with torch.no_grad():
            y1 = gpu_layer(x)
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    print(f"GPU time (100 runs): {gpu_time:.4f}s → {gpu_time/100*1000:.2f} ms/forward")

    # === Test 2: Offloaded MoE layer (with perfect prefetch) ===
    print("\n[TEST 2] Offloaded MoE layer (with prefetch)")

    def make_device_module():
        mod = deepcopy(real_moe_layer.experts[0]).to(device=device, dtype=dtype)
        return ModuleWithStorage(mod)

    cache = ExpertOffloadingCache(
        make_device_module=make_device_module,
        device_buffer_size=num_experts,  # enough to hold all
        device=device,
    )

    # Register all experts (on CPU)
    for eid in range(num_experts):
        expert_mod = deepcopy(real_moe_layer.experts[eid]).to(dtype=dtype)
        uid = (layer_id, eid)
        cache.add_module(uid, ModuleWithStorage(expert_mod))

    # Wrap layer
    offload_layer = MoELayerWithOffload(
        real_moe_layer=real_moe_layer,
        layer_id=layer_id,
        expert_cache=cache,
        device=device,
        dtype=dtype,
    ).eval()

    # Prefetch ALL experts (simulate perfect trace)
    all_uids = [(layer_id, eid) for eid in range(num_experts)]
    cache.prefetch_experts(all_uids)
    torch.cuda.synchronize()  # ensure copy done
    
    # Warmup
    with torch.no_grad():
        _ = offload_layer(x)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(100):
        with torch.no_grad():
            y2 = offload_layer(x)
    torch.cuda.synchronize()
    offload_time = time.time() - start
    print(f"Offload time (100 runs): {offload_time:.4f}s → {offload_time/100*1000:.2f} ms/forward")

    # Compare outputs
    diff = torch.abs(y1 - y2).max().item()
    print(f"Max output diff: {diff:.2e}")

    # Speed ratio
    ratio = offload_time / gpu_time
    print(f"\nSpeed ratio (offload / GPU): {ratio:.2f}x")
    if ratio > 1.2:
        print("⚠️  Significant overhead detected!")
    else:
        print("✅ Near-zero overhead achieved!")

    # In your test script, add:
    print("\n[TEST 3] Single expert forward overhead")

    # Get one expert from GPU baseline
    orig_expert = gpu_layer.experts[0]
    x_small = torch.randn(8, 2048, device=device, dtype=dtype)  # 8 tokens

    # Warmup
    with torch.no_grad():
        _ = orig_expert(x_small)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(1000):
        with torch.no_grad():
            y_orig = orig_expert(x_small)
    torch.cuda.synchronize()
    orig_time = time.time() - start

    # Get offloaded version of same expert
    uid = (layer_id, 0)
    loaded_expert = cache.get_experts([uid])[uid]  # should be in buffer

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(1000):
        with torch.no_grad():
            y_loaded = loaded_expert(x_small)
    torch.cuda.synchronize()
    loaded_time = time.time() - start

    expert_ratio = loaded_time / orig_time
    print(f"Single expert ratio: {expert_ratio:.2f}x")


if __name__ == "__main__":
    import time
    main()