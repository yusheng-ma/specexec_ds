#!/usr/bin/env python3
"""
DeepSeek-V2-Lite: Compare 3 modes with device map and hit rate reporting.
FIXED: Only MoE layers (1-26) are offloaded to CPU; layer 0 and others stay on GPU.
"""

import sys
import os
import time
import argparse
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer
from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional

def build_prefetch_plan(trace_path: str):
    import json
    from collections import defaultdict
    with open(trace_path, 'r') as f:
        trace = json.load(f)
    
    plan = defaultdict(set)
    prefill_done = False
    decode_step = 0

    for event in trace:
        layer_id = event["layer_id"]
        step_type = event["step_type"]
        topk_idx = event["topk_idx"]

        if step_type == "prefill":
            if not prefill_done:
                for token_experts in topk_idx:
                    for eid in token_experts:
                        plan[0].add((layer_id, eid))
                prefill_done = True
        else:
            for token_experts in topk_idx:
                for eid in token_experts:
                    plan[1 + decode_step].add((layer_id, eid))
            decode_step += 1

    return {step: experts for step, experts in plan.items()}


def run_auto_baseline(model_name, tokenizer, prompt, max_new_tokens, main_dtype):
    """Run with device_map='auto' — no offload, ideal baseline."""
    print("Loading model with device_map='auto' (ideal baseline)...")
    max_memory = {0: "23GiB", 1: "23GiB"}
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        max_memory=max_memory,
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )
    model.eval()
    print(f"{model.hf_device_map=}")

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    prompt_len = input_ids.shape[1]

    print(f"✅ Prompt length: {prompt_len}")
    print("📝 Running with device_map='auto' (no offload)...\n")

    # Prefill
    position_ids = torch.arange(prompt_len, device=input_ids.device).unsqueeze(0)
    attention_mask = torch.tril(torch.ones(prompt_len, prompt_len, dtype=main_dtype, device=input_ids.device))
    attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)

    torch.cuda.synchronize()
    start_time = time.time()
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
        )
    torch.cuda.synchronize()
    prefill_time = time.time() - start_time
    print(f"⏱️  Prefill time: {prefill_time:.3f}s")

    generated_ids = input_ids.clone()
    past_key_values = outputs.past_key_values
    total_len = prompt_len

    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
    generated_ids = torch.cat([generated_ids, next_token], dim=1)
    total_len += 1
    print(tokenizer.decode([next_token.item()], skip_special_tokens=True), end="", flush=True)

    # Decode
    decode_times = []
    for step in range(1, max_new_tokens + 1):
        new_token_id = generated_ids[:, -1:]
        new_position_id = torch.tensor([[total_len - 1]], device=input_ids.device)
        incremental_mask = torch.ones(1, total_len, dtype=main_dtype, device=input_ids.device)
        attention_mask = incremental_mask.unsqueeze(0).unsqueeze(0)

        torch.cuda.synchronize()
        step_start = time.time()
        with torch.no_grad():
            outputs = model(
                input_ids=new_token_id,
                attention_mask=attention_mask,
                position_ids=new_position_id,
                past_key_values=past_key_values,
                use_cache=True,
            )
        torch.cuda.synchronize()
        step_time = time.time() - step_start
        decode_times.append(step_time)

        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        generated_ids = torch.cat([generated_ids, next_token], dim=1)
        past_key_values = outputs.past_key_values
        total_len += 1

        token_str = tokenizer.decode([next_token.item()], skip_special_tokens=True)
        print(token_str, end="", flush=True)

        if next_token.item() == tokenizer.eos_token_id:
            break

    total_decode_time = sum(decode_times)
    avg_decode_time = total_decode_time / len(decode_times) if decode_times else 0
    total_time = prefill_time + total_decode_time

    print("\n\n📊 Timing Report (device_map='auto'):")
    print(f"   Prefill time:     {prefill_time:.3f}s")
    print(f"   Total decode time: {total_decode_time:.3f}s")
    print(f"   Avg decode time:   {avg_decode_time:.3f}s per token")
    print(f"   Total time:        {total_time:.3f}s")
    print(f"   Tokens generated:  {len(decode_times)}")
    print("\n✅ Done.")


def run_cpu_baseline(model_name, tokenizer, prompt, max_new_tokens, main_dtype):
    """Run with entire model on CPU — pure CPU baseline."""
    print("Loading model with device_map='cpu' (pure CPU baseline)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="cpu",
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )
    model.eval()
    print(f"{model.hf_device_map=}")

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cpu")
    prompt_len = input_ids.shape[1]

    print(f"✅ Prompt length: {prompt_len}")
    print("📝 Running with device_map='cpu' (pure CPU inference)...\n")

    # Prefill
    position_ids = torch.arange(prompt_len, device="cpu").unsqueeze(0)
    attention_mask = torch.tril(torch.ones(prompt_len, prompt_len, dtype=main_dtype, device="cpu"))
    attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)

    start_time = time.time()
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
        )
    prefill_time = time.time() - start_time
    print(f"⏱️  Prefill time: {prefill_time:.3f}s")

    generated_ids = input_ids.clone()
    past_key_values = outputs.past_key_values
    total_len = prompt_len

    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
    generated_ids = torch.cat([generated_ids, next_token], dim=1)
    total_len += 1
    print(tokenizer.decode([next_token.item()], skip_special_tokens=True), end="", flush=True)

    # Decode
    decode_times = []
    for step in range(1, max_new_tokens + 1):
        new_token_id = generated_ids[:, -1:]
        new_position_id = torch.tensor([[total_len - 1]], device="cpu")
        incremental_mask = torch.ones(1, total_len, dtype=main_dtype, device="cpu")
        attention_mask = incremental_mask.unsqueeze(0).unsqueeze(0)

        step_start = time.time()
        with torch.no_grad():
            outputs = model(
                input_ids=new_token_id,
                attention_mask=attention_mask,
                position_ids=new_position_id,
                past_key_values=past_key_values,
                use_cache=True,
            )
        step_time = time.time() - step_start
        decode_times.append(step_time)

        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        generated_ids = torch.cat([generated_ids, next_token], dim=1)
        past_key_values = outputs.past_key_values
        total_len += 1

        token_str = tokenizer.decode([next_token.item()], skip_special_tokens=True)
        print(token_str, end="", flush=True)

        if next_token.item() == tokenizer.eos_token_id:
            break

    total_decode_time = sum(decode_times)
    avg_decode_time = total_decode_time / len(decode_times) if decode_times else 0
    total_time = prefill_time + total_decode_time

    print("\n\n📊 Timing Report (device_map='cpu'):")
    print(f"   Prefill time:     {prefill_time:.3f}s")
    print(f"   Total decode time: {total_decode_time:.3f}s")
    print(f"   Avg decode time:   {avg_decode_time:.3f}s per token")
    print(f"   Total time:        {total_time:.3f}s")
    print(f"   Tokens generated:  {len(decode_times)}")
    print("\n✅ Done.")


def run_offload_mode(args, model_name, tokenizer, prompt, main_device, main_dtype):
    """Run with expert offloading (with or without prefetch)."""
    from offloading.storage_wrapper import ModuleWithStorage
    from offloading.offload_engine import ExpertOffloadingCache, MoELayerWithOffload

    full_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="cpu",
        low_cpu_mem_usage=True,
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )

    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    num_layers = config.num_hidden_layers
    moe_layer_ids_set = set(range(1, 27))  # ONLY layers 1-26 are MoE

    # 精細 device map 設定 (hard-coded for 27-layer model with MoE layers 1-26)
    device_map = {
        "model.embed_tokens": 0,
        "model.norm": 0,
        "lm_head": 0,
        "model.layers.0": 0,  # 整個 layer 0 放 GPU
    }

    # 處理 MoE layers (1-26): 拆分 GPU/CPU 子模組
    for i in range(1, 27):  # layers 1 to 26 inclusive
        layer_prefix = f"model.layers.{i}"
        
        # GPU 子模組 (self-attention + shared components)
        device_map[f"{layer_prefix}.self_attn"] = 0
        device_map[f"{layer_prefix}.mlp.gate"] = 0
        device_map[f"{layer_prefix}.mlp.shared_experts"] = 0
        device_map[f"{layer_prefix}.input_layernorm"] = 0  # 修正拼寫: input_layernorm (非 nput_layernorm)
        device_map[f"{layer_prefix}.post_attention_layernorm"] = 0
        
        # CPU 子模組 (MoE experts)
        device_map[f"{layer_prefix}.mlp.experts"] = "cpu"

    # 驗證: 總共應有 1 (embed) + 1 (norm) + 1 (lm_head) + 1 (layer0) + 26*6 = 161 個 mapping 項目
    print(f"Generated device_map with {len(device_map)} entries")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        low_cpu_mem_usage=True,
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )
    print(model.hf_device_map)

    sample_moe_layer = full_model.model.layers[1].mlp  # layer 1 is MoE
    num_experts = len(sample_moe_layer.experts)
    num_experts_per_tok = getattr(sample_moe_layer, 'num_experts_per_tok', 2)

    def make_device_module():
        module = deepcopy(sample_moe_layer.experts[0])
        return ModuleWithStorage(module.to(device=main_device, dtype=main_dtype))

    estimated_unique_per_forward = len(moe_layer_ids_set) * num_experts_per_tok * 2
    device_buffer_size = max(64, min(num_experts, estimated_unique_per_forward))

    cache = ExpertOffloadingCache(
        make_device_module=make_device_module,
        device_buffer_size=device_buffer_size,
        device=main_device,
    )

    # Initialize hit counters
    if args.report_hit_rate:
        cache.total_requests = 0
        cache.cache_hits = 0

        # Monkey-patch get_experts to count hits
        original_get_experts = cache.get_experts
        def get_experts_with_stats(uids):
            cache.total_requests += len(uids)
            result = original_get_experts(uids)
            # Count how many were already in buffer (hit)
            uid_to_buffer_idx = {
                uid: i for i, uid in enumerate(cache.buffer_uids) if uid is not None
            }
            hits = sum(1 for uid in uids if uid in uid_to_buffer_idx)
            cache.cache_hits += hits
            return result
        cache.get_experts = get_experts_with_stats

    # Register all MoE experts
    for layer_id in moe_layer_ids_set:
        real_moe_layer = full_model.model.layers[layer_id].mlp
        for eid in range(num_experts):
            expert_module = deepcopy(real_moe_layer.experts[eid]).to(dtype=main_dtype)
            uid = (layer_id, eid)
            cache.add_module(uid=uid, module=ModuleWithStorage(expert_module))

    # Replace MoE layers with offload wrapper
    for layer_id in moe_layer_ids_set:
        real_moe_layer = full_model.model.layers[layer_id].mlp
        model.model.layers[layer_id].mlp = MoELayerWithOffload(
            real_moe_layer=real_moe_layer,
            layer_id=layer_id,
            expert_cache=cache,
            device=main_device,
            dtype=main_dtype,
        ).to(main_device)

    model.eval()

    prefetch_plan = {}
    if args.prefetch:
        trace_path = "./misc/routing_trace.json"
        if not os.path.exists(trace_path):
            raise FileNotFoundError(f"Routing trace not found at {trace_path}.")
        prefetch_plan = build_prefetch_plan(trace_path)

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(main_device)
    prompt_len = input_ids.shape[1]

    mode_str = "with OFFLINE PREFETCH" if args.prefetch else "WITHOUT prefetch"
    print(f"✅ Prompt length: {prompt_len}")
    print(f"📝 Starting generation {mode_str}...\n")

    # Prefill
    if args.prefetch and 0 in prefetch_plan:
        cache.prefetch_experts(list(prefetch_plan[0]))

    position_ids = torch.arange(prompt_len, device=main_device).unsqueeze(0)
    attention_mask = torch.tril(torch.ones(prompt_len, prompt_len, dtype=main_dtype, device=main_device))
    attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)

    torch.cuda.synchronize()
    start_time = time.time()
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
        )
    torch.cuda.synchronize()
    prefill_time = time.time() - start_time
    print(f"⏱️  Prefill time: {prefill_time:.3f}s")

    generated_ids = input_ids.clone()
    past_key_values = outputs.past_key_values
    total_len = prompt_len

    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
    generated_ids = torch.cat([generated_ids, next_token], dim=1)
    total_len += 1
    print(tokenizer.decode([next_token.item()], skip_special_tokens=True), end="", flush=True)

    # Decode
    decode_times = []
    for step in range(1, args.max_new_tokens + 1):
        if args.prefetch and step in prefetch_plan:
            cache.prefetch_experts(list(prefetch_plan[step]))

        new_token_id = generated_ids[:, -1:]
        new_position_id = torch.tensor([[total_len - 1]], device=main_device)
        incremental_mask = torch.ones(1, total_len, dtype=main_dtype, device=main_device)
        attention_mask = incremental_mask.unsqueeze(0).unsqueeze(0)

        torch.cuda.synchronize()
        step_start = time.time()
        with torch.no_grad():
            outputs = model(
                input_ids=new_token_id,
                attention_mask=attention_mask,
                position_ids=new_position_id,
                past_key_values=past_key_values,
                use_cache=True,
            )
        torch.cuda.synchronize()
        step_time = time.time() - step_start
        decode_times.append(step_time)

        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        generated_ids = torch.cat([generated_ids, next_token], dim=1)
        past_key_values = outputs.past_key_values
        total_len += 1

        token_str = tokenizer.decode([next_token.item()], skip_special_tokens=True)
        print(token_str, end="", flush=True)

        if next_token.item() == tokenizer.eos_token_id:
            break

    total_decode_time = sum(decode_times)
    avg_decode_time = total_decode_time / len(decode_times) if decode_times else 0
    total_time = prefill_time + total_decode_time

    # Report hit rate if enabled
    if args.report_hit_rate:
        hit_rate = cache.cache_hits / cache.total_requests if cache.total_requests > 0 else 0
        print(f"\n🔍 Expert Cache Hit Rate: {cache.cache_hits}/{cache.total_requests} = {hit_rate:.2%}")

    mode_label = " (with prefetch)" if args.prefetch else " (without prefetch)"
    print("\n\n📊 Timing Report" + mode_label + ":")
    print(f"   Prefill time:     {prefill_time:.3f}s")
    print(f"   Total decode time: {total_decode_time:.3f}s")
    print(f"   Avg decode time:   {avg_decode_time:.3f}s per token")
    print(f"   Total time:        {total_time:.3f}s")
    print(f"   Tokens generated:  {len(decode_times)}")
    print("\n✅ Done.")


def main():
    parser = argparse.ArgumentParser(description="Compare DeepSeek-V2-Lite inference modes.")
    parser.add_argument("--prefetch", action="store_true", help="Enable offline expert prefetch")
    parser.add_argument("--baseline", choices=["auto", "cpu"], help="Run baseline: 'auto' for GPU-only, 'cpu' for pure CPU")
    parser.add_argument("--report-hit-rate", action="store_true", help="Report expert cache hit rate (offload mode only)")
    parser.add_argument("--max-new-tokens", type=int, default=20, help="Max tokens to generate")
    args = parser.parse_args()

    if args.prefetch and args.baseline:
        raise ValueError("Cannot use --prefetch and --baseline together.")

    model_name = "deepseek-ai/DeepSeek-V2-Lite"
    main_device = torch.device("cuda:0")
    main_dtype = torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    prompt = """[INST] <<SYS>>
You are a helpful, respectful and honest assistant.
<</SYS>>

What is a Dyson Sphere? [\INST]
"""

    if args.baseline == "auto":
        run_auto_baseline(model_name, tokenizer, prompt, args.max_new_tokens, main_dtype)
    elif args.baseline == "cpu":
        run_cpu_baseline(model_name, tokenizer, prompt, args.max_new_tokens, main_dtype)
    else:
        if args.report_hit_rate and not args.prefetch:
            print("⚠️  Note: --report-hit-rate works in both prefetch and non-prefetch offload modes.")
        run_offload_mode(args, model_name, tokenizer, prompt, main_device, main_dtype)


if __name__ == "__main__":
    main()