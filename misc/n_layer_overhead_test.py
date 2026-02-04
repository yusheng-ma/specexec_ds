#!/usr/bin/env python3
"""
Test how MoE overhead scales with number of layers.
Run with: python n_layer_overhead_test.py --n-layers 4
"""

import os
import sys
import argparse
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM
from copy import deepcopy

from offloading.storage_wrapper import ModuleWithStorage
from offloading.offload_engine import ExpertOffloadingCache, MoELayerWithOffload

def build_offload_cache(real_moe_layer, layer_id, device, dtype, num_experts):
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
    
    # Prefetch all
    all_uids = [(layer_id, eid) for eid in range(num_experts)]
    cache.prefetch_experts(all_uids)
    torch.cuda.synchronize()
    return cache

class MoEStack(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

def benchmark_stack(stack, x, num_runs=50, label=""):
    stack.eval()
    with torch.no_grad():
        _ = stack(x)  # warmup

    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    start_evt.record()
    for _ in range(num_runs):
        with torch.no_grad():
            _ = stack(x)
    end_evt.record()
    torch.cuda.synchronize()
    total_time = start_evt.elapsed_time(end_evt) / 1000.0
    avg_ms = total_time / num_runs * 1000
    print(f"[{label}] {num_runs} runs: {total_time:.4f}s → {avg_ms:.2f} ms/forward")
    return total_time

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-layers", type=int, required=True, help="Number of MoE layers to test")
    args = parser.parse_args()

    model_name = "deepseek-ai/DeepSeek-V2-Lite"
    device = torch.device("cuda:0")
    dtype = torch.float16

    print(f"Loading full model... (testing {args.n_layers} MoE layers)")
    full_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="cpu",
        torch_dtype=dtype,
        trust_remote_code=True,
    )

    real_moe_layer = full_model.model.layers[1].mlp
    num_experts = len(real_moe_layer.experts)
    print(f"MoE layer has {num_experts} experts")

    x = torch.randn(1, 1, 2048, device=device, dtype=dtype)

    # Build native stack
    native_layers = [deepcopy(real_moe_layer).to(device, dtype) for _ in range(args.n_layers)]
    native_stack = MoEStack(native_layers)

    # Build offload stack
    offload_layers = []
    for i in range(args.n_layers):
        layer_id = i + 1
        cache = build_offload_cache(real_moe_layer, layer_id, device, dtype, num_experts)
        wrapped_layer = MoELayerWithOffload(
            real_moe_layer=real_moe_layer,
            layer_id=layer_id,
            expert_cache=cache,
            device=device,
            dtype=dtype,
        ).to(device)
        offload_layers.append(wrapped_layer)
    offload_stack = MoEStack(offload_layers)

    # Benchmark
    native_time = benchmark_stack(native_stack, x, num_runs=50, label=f"Native ({args.n_layers} layers)")
    offload_time = benchmark_stack(offload_stack, x, num_runs=50, label=f"Offload ({args.n_layers} layers)")

    ratio = offload_time / native_time
    print(f"\n✅ Final Result for N={args.n_layers}:")
    print(f"   Native:   {native_time/50*1000:.2f} ms/step")
    print(f"   Offload:  {offload_time/50*1000:.2f} ms/step")
    print(f"   Ratio:    {ratio:.2f}x")

if __name__ == "__main__":
    main()