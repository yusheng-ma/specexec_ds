#!/usr/bin/env python3
"""
Minimal test to check if offloaded MoE layer runs at full GPU speed.
Matches the single-token decode phase of the main script.
Uses simple expert cache (no ModuleWithStorage).
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from copy import deepcopy

def deepcopy_module(module: nn.Module) -> nn.Module:
    original_device = next(module.parameters()).device
    cpu_copy = deepcopy(module.to("cpu"))
    return cpu_copy.to(original_device)


class SimpleExpertCache:
    """Simple expert cache without ModuleWithStorage complexity."""
    def __init__(self, experts_cpu, device):
        self.experts_cpu = experts_cpu
        self.device = device
        self.buffer = {}  # eid -> GPU expert
    
    def prefetch_all(self):
        """Prefetch all experts to GPU."""
        for eid in range(len(self.experts_cpu)):
            if eid not in self.buffer:
                self.buffer[eid] = deepcopy(self.experts_cpu[eid]).to(self.device)
    
    def get_expert(self, eid):
        return self.buffer[eid]


class MoELayerWithOffload(nn.Module):
    """
    MoE layer wrapper using simple expert cache.
    """
    def __init__(
        self,
        real_moe_layer: nn.Module,
        expert_cache: SimpleExpertCache,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        # Copy non-expert components to GPU
        self.gate = deepcopy(real_moe_layer.gate).to(device=device, dtype=dtype)
        if hasattr(real_moe_layer, "shared_experts") and real_moe_layer.shared_experts is not None:
            self.shared_experts = deepcopy(real_moe_layer.shared_experts).to(device=device, dtype=dtype)
        else:
            self.shared_experts = None
        
        # Store reference to cache
        self.expert_cache = expert_cache
        self.moe_infer = real_moe_layer.moe_infer
        self.config = getattr(real_moe_layer, "config", None)

    @torch.no_grad()
    def forward(self, hidden_states):
        # Directly use official moe_infer!
        orig_shape = hidden_states.shape
        topk_idx, topk_weight, _ = self.gate(hidden_states)
        
        # Monkey-patch experts list temporarily
        original_experts = self.moe_infer.__self__.experts
        self.moe_infer.__self__.experts = self  # Make self act as experts list
        
        y = self.moe_infer(hidden_states, topk_idx, topk_weight).view(*orig_shape)
        
        # Restore original experts
        self.moe_infer.__self__.experts = original_experts
        
        if self.shared_experts is not None:
            y = y + self.shared_experts(hidden_states)
            
        return y
    
    def __getitem__(self, eid):
        return self.expert_cache.get_expert(eid)
    
    def __len__(self):
        return len(self.expert_cache.experts_cpu)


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

    # === Test 1: Full GPU baseline (single token) ===
    print("\n[TEST 1] Full GPU MoE layer (single token)")
    gpu_layer = deepcopy(real_moe_layer).to(device=device, dtype=dtype).eval()
    x = torch.randn(1, 1, 2048, device=device, dtype=dtype)  # ← MATCH DECODE PHASE

    # Warmup
    with torch.no_grad():
        _ = gpu_layer(x)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(1000):  # more iterations for stable timing
        with torch.no_grad():
            y1 = gpu_layer(x)
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    print(f"GPU time (1000 runs): {gpu_time:.4f}s → {gpu_time/1000*1000:.2f} ms/forward")

    # === Test 2: Offloaded MoE layer (with perfect prefetch) ===
    print("\n[TEST 2] Offloaded MoE layer (with prefetch)")

    # Create expert cache
    experts_cpu = [deepcopy(real_moe_layer.experts[eid]).to(device="cpu", dtype=dtype) 
                   for eid in range(num_experts)]
    cache = SimpleExpertCache(experts_cpu, device)
    cache.prefetch_all()

    # Wrap layer
    offload_layer = MoELayerWithOffload(
        real_moe_layer=real_moe_layer,
        expert_cache=cache,
        device=device,
        dtype=dtype,
    ).eval()

    # Warmup
    with torch.no_grad():
        _ = offload_layer(x)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(1000):
        with torch.no_grad():
            y2 = offload_layer(x)
    torch.cuda.synchronize()
    offload_time = time.time() - start
    print(f"Offload time (1000 runs): {offload_time:.4f}s → {offload_time/1000*1000:.2f} ms/forward")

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

    # === Test 3: Single expert forward (single token) ===
    print("\n[TEST 3] Single expert forward overhead (single token)")

    orig_expert = gpu_layer.experts[0]
    x_small = torch.randn(1, 2048, device=device, dtype=dtype)  # ← (1, hidden_size)

    # Warmup
    with torch.no_grad():
        _ = orig_expert(x_small)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(5000):
        with torch.no_grad():
            y_orig = orig_expert(x_small)
    torch.cuda.synchronize()
    orig_time = time.time() - start

    # Get offloaded version
    loaded_expert = cache.get_expert(0)
    print(f"Loaded expert device: {next(loaded_expert.parameters()).device}")

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(5000):
        with torch.no_grad():
            y_loaded = loaded_expert(x_small)
    torch.cuda.synchronize()
    loaded_time = time.time() - start

    expert_ratio = loaded_time / orig_time
    print(f"Single expert ratio: {expert_ratio:.2f}x")


if __name__ == "__main__":
    import time
    main()