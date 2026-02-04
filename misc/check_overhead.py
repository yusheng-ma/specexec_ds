#!/usr/bin/env python3
"""
Minimal test to check if offloaded MoE layer runs at full GPU speed.
Focuses on both prefill (seq>1) and decode (seq=1) scenarios.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from copy import deepcopy

# --- Import your classes ---
from offloading.storage_wrapper import ModuleWithStorage
from offloading.offload_engine import ExpertOffloadingCache, MoELayerWithOffload

def benchmark_layer(layer, x, num_runs=100, label=""):
    """Benchmark a layer with input x."""
    device = x.device
    # Warmup
    with torch.no_grad():
        _ = layer(x)

    if device.type == "cuda":
        torch.cuda.synchronize()
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        start_evt.record()
        for _ in range(num_runs):
            with torch.no_grad():
                _ = layer(x)
        end_evt.record()
        torch.cuda.synchronize()
        total_time = start_evt.elapsed_time(end_evt) / 1000.0  # seconds
    else:
        import time
        t0 = time.perf_counter()
        for _ in range(num_runs):
            with torch.no_grad():
                _ = layer(x)
        total_time = time.perf_counter() - t0

    avg_time_ms = total_time / num_runs * 1000
    print(f"[{label}] {num_runs} runs: {total_time:.4f}s → {avg_time_ms:.2f} ms/forward")
    return total_time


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

    layer_id = 1
    real_moe_layer = full_model.model.layers[layer_id].mlp
    num_experts = len(real_moe_layer.experts)
    print(f"MoE layer {layer_id}: {num_experts} experts")

    # === Prepare offload cache ===
    def make_device_module():
        mod = deepcopy(real_moe_layer.experts[0]).to(device=device, dtype=dtype)
        return ModuleWithStorage(mod)

    cache = ExpertOffloadingCache(
        make_device_module=make_device_module,
        device_buffer_size=num_experts,
        device=device,
    )

    for eid in range(num_experts):
        expert_mod = deepcopy(real_moe_layer.experts[eid]).to(dtype=dtype)
        uid = (layer_id, eid)
        cache.add_module(uid, ModuleWithStorage(expert_mod))

    offload_layer = MoELayerWithOffload(
        real_moe_layer=real_moe_layer,
        layer_id=layer_id,
        expert_cache=cache,
        device=device,
        dtype=dtype,
    ).eval()

    # Prefetch all experts
    all_uids = [(layer_id, eid) for eid in range(num_experts)]
    cache.prefetch_experts(all_uids)
    torch.cuda.synchronize()

    # === Test 1: Prefill-like (seq_len=8) ===
    print("\n" + "="*50)
    print("TEST 1: Prefill scenario (seq_len=8)")
    print("="*50)
    x_prefill = torch.randn(1, 8, 2048, device=device, dtype=dtype)

    gpu_layer = deepcopy(real_moe_layer).to(device=device, dtype=dtype).eval()
    gpu_time = benchmark_layer(gpu_layer, x_prefill, num_runs=100, label="GPU (prefill)")
    offload_time = benchmark_layer(offload_layer, x_prefill, num_runs=100, label="Offload (prefill)")

    ratio_prefill = offload_time / gpu_time
    print(f"Speed ratio (prefill): {ratio_prefill:.2f}x")

    # === Test 2: Decode scenario (seq_len=1) ===
    print("\n" + "="*50)
    print("TEST 2: Decode scenario (seq_len=1) ← THIS IS THE CRITICAL ONE")
    print("="*50)
    x_decode = torch.randn(1, 1, 2048, device=device, dtype=dtype)

    gpu_time_dec = benchmark_layer(gpu_layer, x_decode, num_runs=100, label="GPU (decode)")
    offload_time_dec = benchmark_layer(offload_layer, x_decode, num_runs=100, label="Offload (decode)")

    ratio_decode = offload_time_dec / gpu_time_dec
    print(f"Speed ratio (decode): {ratio_decode:.2f}x")

    # === Output correctness check (prefill) ===
    with torch.no_grad():
        y_gpu = gpu_layer(x_prefill)
        y_off = offload_layer(x_prefill)
    diff = torch.abs(y_gpu - y_off).max().item()
    print(f"\nMax output diff (prefill): {diff:.2e}")

    # === Summary ===
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Prefill (seq=8) overhead: {ratio_prefill:.2f}x")
    print(f"Decode (seq=1) overhead:  {ratio_decode:.2f}x")
    if ratio_decode > 2.0:
        print("\n⚠️  DECODE OVERHEAD IS TOO HIGH! Likely due to .cpu() calls in routing.")
        print("   Check: unique_eids = sorted(set(topk_idx.cpu().flatten().tolist()))")
        print("   And: tokens_per_expert_cpu = ... .cpu().tolist()")
    else:
        print("\n✅ Decode overhead is acceptable.")


if __name__ == "__main__":
    main()