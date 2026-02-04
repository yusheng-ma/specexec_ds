#!/usr/bin/env python3
"""
Microbenchmark: Full DeepSeek-V2-Lite layer (with self-attention + MoE)
Uses safe dummy inputs with valid position_ids.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoConfig
from copy import deepcopy

from offloading.storage_wrapper import ModuleWithStorage
from offloading.offload_engine import ExpertOffloadingCache, MoELayerWithOffload

def build_offload_cache_for_moe(real_moe_layer, layer_id, device, dtype, num_experts):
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
    
    all_uids = [(layer_id, eid) for eid in range(num_experts)]
    cache.prefetch_experts(all_uids)
    torch.cuda.synchronize()
    return cache

class OffloadedDeepseekLayer(nn.Module):
    def __init__(self, native_layer, layer_id, device, dtype):
        super().__init__()
        self.device = device
        self.dtype = dtype
        
        self.input_layernorm = deepcopy(native_layer.input_layernorm).to(device, dtype)
        self.self_attn = deepcopy(native_layer.self_attn).to(device, dtype)
        self.post_attention_layernorm = deepcopy(native_layer.post_attention_layernorm).to(device, dtype)
        
        real_moe_layer = native_layer.mlp
        num_experts = len(real_moe_layer.experts)
        cache = build_offload_cache_for_moe(real_moe_layer, layer_id, device, dtype, num_experts)
        
        self.mlp = MoELayerWithOffload(
            real_moe_layer=real_moe_layer,
            layer_id=layer_id,
            expert_cache=cache,
            device=device,
            dtype=dtype,
        ).to(device)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None, use_cache=False):
        # Self-Attention
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        
        attn_outputs = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=False,
            use_cache=use_cache,
        )
        
        if use_cache:
            hidden_states = attn_outputs[0]
            new_past_key_value = attn_outputs[1]
        else:
            hidden_states = attn_outputs[0]
            new_past_key_value = None
            
        hidden_states = residual + hidden_states

        # MoE
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        if use_cache:
            return hidden_states, new_past_key_value
        return hidden_states

def benchmark_layer(layer, inputs_dict, num_runs=50, label=""):
    layer.eval()
    with torch.no_grad():
        _ = layer(**inputs_dict)

    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    start_evt.record()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = layer(**inputs_dict)
    end_evt.record()
    torch.cuda.synchronize()
    total_time = start_evt.elapsed_time(end_evt) / 1000.0
    avg_ms = total_time / num_runs * 1000
    print(f"[{label}] {num_runs} runs: {total_time:.4f}s → {avg_ms:.2f} ms/forward")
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

    # Get config to know max_position_embeddings
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    max_pos = config.max_position_embeddings
    print(f"Model max_position_embeddings: {max_pos}")

    layer_id = 1
    native_layer = full_model.model.layers[layer_id]

    # ✅ SAFE DUMMY INPUTS
    batch_size = 1
    seq_len = 1
    hidden_dim = 2048
    
    # Use position_id = 0 (always safe)
    position_ids = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    
    # Attention mask: [1, 1, 1, total_seq_len] but we only need causal for current token
    # For decode step, total context length can be set to 1 (minimal)
    total_context_len = 1
    attention_mask = torch.ones(1, total_context_len, dtype=dtype, device=device)
    attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, 1, total_context_len]

    x = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)

    inputs_dict = {
        "hidden_states": x,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "past_key_value": None,
        "use_cache": False,
    }

    print(f"Using dummy input: hidden={x.shape}, pos_id={position_ids.item()}, context_len={total_context_len}")

    # === Native Full Layer ===
    print("\n[TEST] Native full layer (with attention + MoE)")
    native_full_layer = deepcopy(native_layer).to(device, dtype)
    native_time = benchmark_layer(native_full_layer, inputs_dict, num_runs=50, label="Native Full Layer")

    # === Offloaded Full Layer ===
    print("\n[TEST] Offloaded full layer (attn on GPU, MoE offloaded)")
    offloaded_layer = OffloadedDeepseekLayer(native_layer, layer_id, device, dtype)
    offload_time = benchmark_layer(offloaded_layer, inputs_dict, num_runs=50, label="Offloaded Full Layer")

    ratio = offload_time / native_time
    print(f"\n✅ Final Result:")
    print(f"   Native:   {native_time/50*1000:.2f} ms/step")
    print(f"   Offload:  {offload_time/50*1000:.2f} ms/step")
    print(f"   Ratio:    {ratio:.2f}x")

if __name__ == "__main__":
    main()