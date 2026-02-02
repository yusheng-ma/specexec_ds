#!/usr/bin/env python3
"""
Multi-layer Expert Offloading for DeepSeek-V2-Lite (fixed MoE layers: 1~26).
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer
from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional

# --- Import your offloading components ---
from offloading.storage_wrapper import ModuleWithStorage
from offloading.offload_engine import ExpertOffloadingCache, MoELayerWithOffload

# ======================
# Main Script
# ======================

def main():
    model_name = "deepseek-ai/DeepSeek-V2-Lite"
    main_device = torch.device("cuda:0")
    main_dtype = torch.float16

    print("Loading full model to extract real weights...")
    full_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="cpu",
        low_cpu_mem_usage=True,
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )

    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    num_layers = config.num_hidden_layers  # should be 50

    # === Hard-coded MoE layers for DeepSeek-V2-Lite ===
    moe_layer_ids = list(range(1, 27))  # layers 1 to 26 inclusive
    print(f"Using hard-coded MoE layers: {moe_layer_ids} (total: {len(moe_layer_ids)})")

    # === Load main model with CPU init ===
    device_map = {
        "model.embed_tokens": str(main_device),
        "model.norm": str(main_device),
        "lm_head": str(main_device),
    }
    for i in range(num_layers):
        device_map[f"model.layers.{i}"] = "cpu"

    print("Loading model with CPU initialization...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        low_cpu_mem_usage=True,
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )

    # === Prepare shared expert cache ===
    sample_moe_layer = full_model.model.layers[moe_layer_ids[0]].mlp
    num_experts = len(sample_moe_layer.experts)
    num_experts_per_tok = getattr(sample_moe_layer, 'num_experts_per_tok', 2)

    def make_device_module():
        module = deepcopy(sample_moe_layer.experts[0])
        return ModuleWithStorage(module.to(device=main_device, dtype=main_dtype))

    # Estimate buffer size: assume worst-case unique experts across all MoE layers
    estimated_unique_per_forward = len(moe_layer_ids) * num_experts_per_tok * 2
    device_buffer_size = max(64, min(num_experts, estimated_unique_per_forward))
    print(f"Using device_buffer_size = {device_buffer_size}")

    cache = ExpertOffloadingCache(
        make_device_module=make_device_module,
        device_buffer_size=device_buffer_size,
        device=main_device,
    )

    # Register all experts from all MoE layers
    for layer_id in moe_layer_ids:
        real_moe_layer = full_model.model.layers[layer_id].mlp
        for eid in range(num_experts):
            expert_module = deepcopy(real_moe_layer.experts[eid]).to(dtype=main_dtype)
            uid = (layer_id, eid)
            cache.add_module(uid=uid, module=ModuleWithStorage(expert_module))

    # Replace all MoE layers
    for layer_id in moe_layer_ids:
        real_moe_layer = full_model.model.layers[layer_id].mlp
        model.model.layers[layer_id].mlp = MoELayerWithOffload(
            real_moe_layer=real_moe_layer,
            layer_id=layer_id,
            expert_cache=cache,
            device=main_device,
            dtype=main_dtype,
        ).to(main_device)
        print(f"Replaced MoE layer {layer_id}")

    model.eval()
    print("✅ All MoE layers (1-26) replaced with offload wrappers.")

    # === Generation ===
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    prompt = """[INST] <<SYS>>
You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.
If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.
<</SYS>


What is a Dyson Sphere? [\INST]
"""

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(main_device)
    prompt_len = input_ids.shape[1]
    max_new_tokens = 20

    print(f"✅ Prompt length: {prompt_len}")
    print("📝 Starting generation with multi-layer expert offload...\n")

    position_ids = torch.arange(prompt_len, device=main_device).unsqueeze(0)
    attention_mask = torch.tril(torch.ones(prompt_len, prompt_len, dtype=main_dtype, device=main_device))
    attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
        )

    generated_ids = input_ids.clone()
    past_key_values = outputs.past_key_values
    total_len = prompt_len

    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
    generated_ids = torch.cat([generated_ids, next_token], dim=1)
    total_len += 1
    print(tokenizer.decode([next_token.item()], skip_special_tokens=True), end="", flush=True)

    for step in range(1, max_new_tokens):
        new_token_id = generated_ids[:, -1:]
        new_position_id = torch.tensor([[total_len - 1]], device=main_device)
        incremental_mask = torch.ones(1, total_len, dtype=main_dtype, device=main_device)
        attention_mask = incremental_mask.unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            outputs = model(
                input_ids=new_token_id,
                attention_mask=attention_mask,
                position_ids=new_position_id,
                past_key_values=past_key_values,
                use_cache=True,
            )

        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        generated_ids = torch.cat([generated_ids, next_token], dim=1)
        past_key_values = outputs.past_key_values
        total_len += 1

        token_str = tokenizer.decode([next_token.item()], skip_special_tokens=True)
        print(token_str, end="", flush=True)

        if next_token.item() == tokenizer.eos_token_id:
            break

    print("\n\n✅ Done.")


if __name__ == "__main__":
    main()