#!/usr/bin/env python3
"""
Microbenchmark: Measure get_experts() latency vs buffer_size.
Focuses ONLY on ExpertOffloadingCache.get_experts overhead.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import time
from offloading.storage_wrapper import ModuleWithStorage
from offloading.offload_engine import ExpertOffloadingCache

# === Helper: Create a dummy expert module with known size ===
def create_dummy_expert(expert_size_bytes: int, dtype=torch.float16) -> nn.Module:
    """
    Create a simple nn.Module whose total param size ≈ expert_size_bytes.
    We use a single Linear layer for simplicity.
    """
    # float16: 2 bytes per element
    numel = expert_size_bytes // (2 if dtype == torch.float16 else 4)
    # Make it a valid Linear: in_features=1024 is arbitrary
    in_features = 1024
    out_features = max(1, numel // in_features)
    # Adjust to hit exact size
    actual_numel = in_features * out_features
    linear = nn.Linear(in_features, out_features, bias=False, dtype=dtype)
    # Zero out to avoid noise
    with torch.no_grad():
        linear.weight.zero_()
    return linear

def run_benchmark(buffer_size: int, num_trials: int = 50, num_requests: int = 2):
    device = torch.device("cuda:0")
    dtype = torch.float16

    # Estimate expert size from DeepSeek-V2-Lite
    # Each expert ≈ 2.7M params × 2 bytes = ~5.4 MB
    expert_size_bytes = 5_400_000  # ~5.4 MB

    # Create a real ModuleWithStorage (as done in your other code)
    def make_device_module():
        dummy_mod = create_dummy_expert(expert_size_bytes, dtype).to(device)
        return ModuleWithStorage(dummy_mod)

    # Initialize cache
    cache = ExpertOffloadingCache(
        make_device_module=make_device_module,
        device_buffer_size=buffer_size,
        device=device,
    )

    # Pre-populate offloaded_storages with 1024 experts
    all_uids = [f"expert_{i}" for i in range(1024)]
    for uid in all_uids:
        dummy_cpu_mod = create_dummy_expert(expert_size_bytes, dtype).cpu()
        cache.add_module(uid, ModuleWithStorage(dummy_cpu_mod))

    # Warmup
    for _ in range(10):
        uids = all_uids[:num_requests]
        cache.get_experts(uids)
    torch.cuda.synchronize()

    # Benchmark
    latencies = []
    for _ in range(num_trials):
        # Pick random unique uids
        indices = torch.randperm(len(all_uids))[:num_requests]
        uids = [all_uids[i] for i in indices.tolist()]
        
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        cache.get_experts(uids)
        torch.cuda.synchronize()
        end = time.perf_counter_ns()
        latencies.append((end - start) / 1_000_000)  # ms

    return sum(latencies) / len(latencies)

if __name__ == "__main__":
    buffer_sizes = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    print("buffer_size\tavg_latency_ms")
    for bs in buffer_sizes:
        try:
            avg_lat = run_benchmark(bs, num_trials=30, num_requests=2)
            print(f"{bs}\t\t{avg_lat:.4f}")
        except Exception as e:
            print(f"{bs}\t\tERROR: {e}")
            break