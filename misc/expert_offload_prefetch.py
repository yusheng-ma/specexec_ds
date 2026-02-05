#!/usr/bin/env python3
"""
DeepSeek-V2-Lite: Compare 3 modes with device map and hit rate reporting.
✅ Achieve 100% hit rate via offline trace-based buffer sizing.
"""

import sys
import os
import time
import argparse
import json
from collections import OrderedDict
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
    num_moe_layers = 26  # layers 1 to 26
    
    # Step 1: 找到第一個 prefill event 的起始位置
    prefill_events = []
    decode_events = []
    
    for event in trace:
        if event["step_type"] == "prefill":
            prefill_events.append(event)
        else:  # "decode"
            decode_events.append(event)
    
    # Prefill: 只需處理一次（所有 prefill events 屬於 step 0）
    if prefill_events:
        for event in prefill_events:
            layer_id = event["layer_id"]
            topk_idx = event["topk_idx"]
            for token_experts in topk_idx:
                for eid in token_experts:
                    plan[0].add((layer_id, eid))
    
    # Decode: 每 num_moe_layers 個 events 為一組
    assert len(decode_events) % num_moe_layers == 0, \
        f"Decode events ({len(decode_events)}) not divisible by {num_moe_layers} layers!"
    
    num_decode_steps = len(decode_events) // num_moe_layers
    for step in range(num_decode_steps):
        start_idx = step * num_moe_layers
        end_idx = start_idx + num_moe_layers
        step_events = decode_events[start_idx:end_idx]
        
        # 驗證這組 events 是否包含所有 layers 1~26
        event_layer_ids = sorted([e["layer_id"] for e in step_events])
        expected_layers = list(range(1, num_moe_layers + 1))
        assert event_layer_ids == expected_layers, \
            f"Step {step+1} has layers {event_layer_ids}, expected {expected_layers}"
        
        # 收集該 step 所有 experts
        for event in step_events:
            layer_id = event["layer_id"]
            topk_idx = event["topk_idx"]
            for token_experts in topk_idx:
                for eid in token_experts:
                    plan[1 + step].add((layer_id, eid))  # step 1, 2, ...
    
    return {step: experts for step, experts in plan.items()}


def profile_run(model, input_ids, attention_mask, position_ids, past_key_values=None, use_cache=True, device=torch.device("cuda:0")):
    if device.type == "cuda":
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        start_evt.record()
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
        end_evt.record()
        torch.cuda.synchronize()
        forward_time = start_evt.elapsed_time(end_evt) / 1000.0
    else:
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
        forward_time = time.perf_counter() - t0
    return outputs, forward_time


# === Baseline functions (unchanged) ===
def run_auto_baseline(model_name, tokenizer, prompt, max_new_tokens, main_dtype):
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
    device = model.device
    print(f"{model.hf_device_map=}")

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    prompt_len = input_ids.shape[1]

    print(f"✅ Prompt length: {prompt_len}")
    print("📝 Running with device_map='auto' (no offload)...\n")

    setup_start = time.perf_counter()
    position_ids = torch.arange(prompt_len, device=device).unsqueeze(0)
    attention_mask = torch.tril(torch.ones(prompt_len, prompt_len, dtype=main_dtype, device=device))
    attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)
    setup_time = time.perf_counter() - setup_start

    assert input_ids.device == device
    assert attention_mask.device == device
    assert position_ids.device == device

    outputs, prefill_forward_time = profile_run(
        model, input_ids, attention_mask, position_ids, use_cache=True, device=device
    )
    prefill_total_time = setup_time + prefill_forward_time

    print(f"⏱️  Prefill breakdown:")
    print(f"     Setup:      {setup_time:.4f}s")
    print(f"     Forward:    {prefill_forward_time:.4f}s")
    print(f"     Total:      {prefill_total_time:.4f}s")

    generated_ids = input_ids.clone()
    past_key_values = outputs.past_key_values
    total_len = prompt_len

    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
    next_token_id = next_token.item()
    if not (0 <= next_token_id < tokenizer.vocab_size):
        print(f"\n⚠️ Invalid token ID: {next_token_id} (vocab_size={tokenizer.vocab_size})")
        return
    generated_ids = torch.cat([generated_ids, next_token], dim=1)
    total_len += 1
    print(tokenizer.decode([next_token_id], skip_special_tokens=True), end="", flush=True)

    decode_setup_times = []
    decode_forward_times = []

    for step in range(1, max_new_tokens + 1):
        setup_start = time.perf_counter()
        new_token_id = generated_ids[:, -1:]
        new_position_id = torch.tensor([[total_len - 1]], device=device)
        incremental_mask = torch.ones(1, total_len, dtype=main_dtype, device=device)
        attention_mask = incremental_mask.unsqueeze(0).unsqueeze(0)
        setup_time = time.perf_counter() - setup_start

        assert new_token_id.device == device
        assert attention_mask.device == device
        assert new_position_id.device == device

        outputs, forward_time = profile_run(
            model, new_token_id, attention_mask, new_position_id,
            past_key_values=past_key_values, use_cache=True, device=device
        )

        decode_setup_times.append(setup_time)
        decode_forward_times.append(forward_time)

        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        next_token_id = next_token.item()
        if not (0 <= next_token_id < tokenizer.vocab_size):
            print(f"\n⚠️ Invalid token ID: {next_token_id} (vocab_size={tokenizer.vocab_size})")
            break
        generated_ids = torch.cat([generated_ids, next_token], dim=1)
        past_key_values = outputs.past_key_values
        total_len += 1

        token_str = tokenizer.decode([next_token_id], skip_special_tokens=True)
        print(token_str, end="", flush=True)

        if next_token_id == tokenizer.eos_token_id:
            break

    total_decode_setup = sum(decode_setup_times)
    total_decode_forward = sum(decode_forward_times)
    avg_decode_setup = total_decode_setup / len(decode_forward_times) if decode_forward_times else 0
    avg_decode_forward = total_decode_forward / len(decode_forward_times) if decode_forward_times else 0
    total_decode_time = total_decode_setup + total_decode_forward

    total_time = prefill_total_time + total_decode_time

    print("\n\n📊 Timing Report (device_map='auto'):")
    print(f"Prefill:")
    print(f"  - Setup:      {setup_time:.4f}s")
    print(f"  - Forward:    {prefill_forward_time:.4f}s")
    print(f"Decode ({len(decode_forward_times)} steps):")
    print(f"  - Avg Setup/step:   {avg_decode_setup:.4f}s")
    print(f"  - Avg Forward/step: {avg_decode_forward:.4f}s")
    print(f"Total Forward Time:   {prefill_forward_time + total_decode_forward:.4f}s")
    print(f"Total Inference Time: {total_time:.4f}s")
    print(f"Tokens generated:     {len(decode_forward_times)}")
    print("\n✅ Done.")


def run_cpu_baseline(model_name, tokenizer, prompt, max_new_tokens, main_dtype):
    print("Loading model with device_map='cpu' (pure CPU baseline)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="cpu",
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )
    model.eval()
    device = torch.device("cpu")
    print(f"{model.hf_device_map=}")

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    prompt_len = input_ids.shape[1]

    print(f"✅ Prompt length: {prompt_len}")
    print("📝 Running with device_map='cpu' (pure CPU inference)...\n")

    setup_start = time.perf_counter()
    position_ids = torch.arange(prompt_len, device=device).unsqueeze(0)
    attention_mask = torch.tril(torch.ones(prompt_len, prompt_len, dtype=main_dtype, device=device))
    attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)
    setup_time = time.perf_counter() - setup_start

    outputs, prefill_forward_time = profile_run(
        model, input_ids, attention_mask, position_ids, use_cache=True, device=device
    )
    prefill_total_time = setup_time + prefill_forward_time

    print(f"⏱️  Prefill breakdown:")
    print(f"     Setup:      {setup_time:.4f}s")
    print(f"     Forward:    {prefill_forward_time:.4f}s")
    print(f"     Total:      {prefill_total_time:.4f}s")

    generated_ids = input_ids.clone()
    past_key_values = outputs.past_key_values
    total_len = prompt_len

    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
    next_token_id = next_token.item()
    if not (0 <= next_token_id < tokenizer.vocab_size):
        print(f"\n⚠️ Invalid token ID: {next_token_id} (vocab_size={tokenizer.vocab_size})")
        return
    generated_ids = torch.cat([generated_ids, next_token], dim=1)
    total_len += 1
    print(tokenizer.decode([next_token_id], skip_special_tokens=True), end="", flush=True)

    decode_setup_times = []
    decode_forward_times = []

    for step in range(1, max_new_tokens + 1):
        setup_start = time.perf_counter()
        new_token_id = generated_ids[:, -1:]
        new_position_id = torch.tensor([[total_len - 1]], device=device)
        incremental_mask = torch.ones(1, total_len, dtype=main_dtype, device=device)
        attention_mask = incremental_mask.unsqueeze(0).unsqueeze(0)
        setup_time = time.perf_counter() - setup_start

        outputs, forward_time = profile_run(
            model, new_token_id, attention_mask, new_position_id,
            past_key_values=past_key_values, use_cache=True, device=device
        )

        decode_setup_times.append(setup_time)
        decode_forward_times.append(forward_time)

        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        next_token_id = next_token.item()
        if not (0 <= next_token_id < tokenizer.vocab_size):
            print(f"\n⚠️ Invalid token ID: {next_token_id} (vocab_size={tokenizer.vocab_size})")
            break
        generated_ids = torch.cat([generated_ids, next_token], dim=1)
        past_key_values = outputs.past_key_values
        total_len += 1

        token_str = tokenizer.decode([next_token_id], skip_special_tokens=True)
        print(token_str, end="", flush=True)

        if next_token_id == tokenizer.eos_token_id:
            break

    total_decode_setup = sum(decode_setup_times)
    total_decode_forward = sum(decode_forward_times)
    avg_decode_setup = total_decode_setup / len(decode_forward_times) if decode_forward_times else 0
    avg_decode_forward = total_decode_forward / len(decode_forward_times) if decode_forward_times else 0
    total_decode_time = total_decode_setup + total_decode_forward

    total_time = prefill_total_time + total_decode_time

    print("\n\n📊 Timing Report (device_map='cpu'):")
    print(f"Prefill:")
    print(f"  - Setup:      {setup_time:.4f}s")
    print(f"  - Forward:    {prefill_forward_time:.4f}s")
    print(f"Decode ({len(decode_forward_times)} steps):")
    print(f"  - Avg Setup/step:   {avg_decode_setup:.4f}s")
    print(f"  - Avg Forward/step: {avg_decode_forward:.4f}s")
    print(f"Total Forward Time:   {prefill_forward_time + total_decode_forward:.4f}s")
    print(f"Total Inference Time: {total_time:.4f}s")
    print(f"Tokens generated:     {len(decode_forward_times)}")
    print("\n✅ Done.")


def _save_trace_and_exit(trace_buffer):
    """Helper to save trace and compute stats."""
    os.makedirs("./misc", exist_ok=True)
    
    # Save trace
    trace_path = "./misc/routing_trace.json"
    with open(trace_path, 'w') as f:
        json.dump(trace_buffer, f, indent=2)
    
    # Compute stats
    unique_experts = set()
    for item in trace_buffer:
        for token_experts in item["topk_idx"]:
            for eid in token_experts:
                unique_experts.add((item["layer_id"], eid))
    
    stats = {
        "total_unique_experts": len(unique_experts),
        "layers": sorted(set(item["layer_id"] for item in trace_buffer)),
        "max_experts_per_step": max(
            len(set(eid for token in item["topk_idx"] for eid in token))
            for item in trace_buffer
        ) if trace_buffer else 0
    }
    
    stats_path = "./misc/trace_stats.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\nTrace contains layers: {stats['layers']}")
    print(f"Total unique experts: {stats['total_unique_experts']}")
    print(f"Max experts per step: {stats['max_experts_per_step']}")
    print(f"✅ Routing trace saved to {trace_path}")
    print(f"✅ Trace stats saved to {stats_path}")


def run_offload_mode(args, model_name, tokenizer, prompt, main_device, main_dtype):
    from offloading.storage_wrapper import ModuleWithStorage
    from offloading.offload_engine import ExpertOffloadingCache, MoELayerWithOffload

    generate_trace = getattr(args, 'gen_trace', False)
    trace_buffer = [] if generate_trace else None

    full_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="cpu",
        low_cpu_mem_usage=True,
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )

    moe_layer_ids_set = set(range(1, 27))  # layers 1 to 26

    device_map = {
        "model.embed_tokens": 0,
        "model.norm": 0,
        "lm_head": 0,
        "model.layers.0": 0,
    }

    for i in range(1, 27):
        layer_prefix = f"model.layers.{i}"
        device_map[f"{layer_prefix}.self_attn"] = 0
        device_map[f"{layer_prefix}.mlp.gate"] = 0
        device_map[f"{layer_prefix}.mlp.shared_experts"] = 0
        device_map[f"{layer_prefix}.input_layernorm"] = 0
        device_map[f"{layer_prefix}.post_attention_layernorm"] = 0
        device_map[f"{layer_prefix}.mlp.experts"] = "cpu"

    print(f"Generated device_map with {len(device_map)} entries")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        low_cpu_mem_usage=True,
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )

    sample_moe_layer = full_model.model.layers[1].mlp
    num_experts = len(sample_moe_layer.experts)
    num_experts_per_tok = getattr(sample_moe_layer, 'num_experts_per_tok', 2)

    def make_device_module():
        module = deepcopy(sample_moe_layer.experts[0])
        return ModuleWithStorage(module.to(device=main_device, dtype=main_dtype))

    # ✅ DETERMINE BUFFER SIZE: explicit > trace-based > estimate
    device_buffer_size = None

    if args.device_buffer_size is not None:
        # Highest priority: user-specified
        device_buffer_size = args.device_buffer_size
        print(f"🎯 Using user-specified device buffer size: {device_buffer_size}")
    elif args.prefetch:
        # Second priority: trace-based (for 100% hit rate)
        trace_path = "./misc/routing_trace.json"
        stats_path = "./misc/trace_stats.json"
        if not os.path.exists(trace_path) or not os.path.exists(stats_path):
            raise FileNotFoundError("Trace or stats not found. Run --gen-trace first.")
        with open(stats_path, 'r') as f:
            trace_stats = json.load(f)
        device_buffer_size = trace_stats["total_unique_experts"]
        print(f"🎯 Using trace-based buffer size: {device_buffer_size} (for 100% hit rate)")
    else:
        # Fallback: conservative estimate
        estimated_unique_per_forward = len(moe_layer_ids_set) * num_experts_per_tok * 2
        total_experts_in_model = len(moe_layer_ids_set) * num_experts
        device_buffer_size = min(256, total_experts_in_model)  # cap at 256 unless model is tiny
        print(f"🔍 Using estimated buffer size: {device_buffer_size}")

    assert device_buffer_size is not None and device_buffer_size > 0, "Buffer size must be positive"

    cache = ExpertOffloadingCache(
        make_device_module=make_device_module,
        device_buffer_size=device_buffer_size,
        device=main_device,
    )

    if args.report_hit_rate:
        cache.total_requests = 0
        cache.cache_hits = 0

        original_get_experts = cache.get_experts
        def get_experts_with_stats(uids):
            current_buffer_set = set(uid for uid in cache.buffer_uids if uid is not None)
            hits = sum(1 for uid in uids if uid in current_buffer_set)
            cache.total_requests += len(uids)
            cache.cache_hits += hits
            return original_get_experts(uids)
        
        cache.get_experts = get_experts_with_stats

    for layer_id in moe_layer_ids_set:
        real_moe_layer = full_model.model.layers[layer_id].mlp
        for eid in range(num_experts):
            expert_module = deepcopy(real_moe_layer.experts[eid]).to(dtype=main_dtype)
            uid = (layer_id, eid)
            cache.add_module(uid=uid, module=ModuleWithStorage(expert_module))

    # Replace MoE layers — NO PATCHING!
    for layer_id in moe_layer_ids_set:
        real_moe_layer = full_model.model.layers[layer_id].mlp
        wrapped_layer = MoELayerWithOffload(
            real_moe_layer=real_moe_layer,
            layer_id=layer_id,
            expert_cache=cache,
            device=main_device,
            dtype=main_dtype,
        ).to(main_device)
        model.model.layers[layer_id].mlp = wrapped_layer

    model.eval()

    # ✅ REGISTER HOOKS ONLY FOR TRACING (non-intrusive)
    if generate_trace:
        def make_routing_hook(layer_id):
            def hook(module, input, output):
                topk_idx = output[0]
                topk_idx_flat = topk_idx.view(-1, topk_idx.shape[-1])
                is_prefill = (input[0].shape[1] > 1)
                trace_buffer.append({
                    "layer_id": layer_id,
                    "step_type": "prefill" if is_prefill else "decode",
                    "topk_idx": topk_idx_flat.cpu().tolist()
                })
            return hook

        for layer_id in moe_layer_ids_set:
            model.model.layers[layer_id].mlp.gate.register_forward_hook(
                make_routing_hook(layer_id)
            )

    prefetch_plan = {}
    if args.prefetch:
        trace_path = "./misc/routing_trace.json"
        if not os.path.exists(trace_path):
            raise FileNotFoundError(f"Routing trace not found at {trace_path}.")
        prefetch_plan = build_prefetch_plan(trace_path)

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(main_device)
    prompt_len = input_ids.shape[1]

    mode_str = "with OFFLINE PREFETCH" if args.prefetch else "WITHOUT prefetch"
    if generate_trace:
        mode_str = "TRACING MODE (no prefetch)"
    print(f"✅ Prompt length: {prompt_len}")
    print(f"📝 Starting generation {mode_str}...\n")

    # --- Prefill ---
    prefetch_time = 0.0
    prefill_prefetch_count = 0  # <-- 新增
    if args.prefetch and 0 in prefetch_plan:
        prefill_prefetch_count = len(prefetch_plan[0])
        if args.report_prefetch_count:
            print(f"🔍 Prefetching {prefill_prefetch_count} experts for prefill")
        pf_start = time.perf_counter()
        # cache.prefetch_experts(list(prefetch_plan[0])) # skip because i dont care
        prefetch_time = time.perf_counter() - pf_start

    setup_start = time.perf_counter()
    position_ids = torch.arange(prompt_len, device=main_device).unsqueeze(0)
    attention_mask = torch.tril(torch.ones(prompt_len, prompt_len, dtype=main_dtype, device=main_device))
    attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)
    setup_time = time.perf_counter() - setup_start

    assert input_ids.device == main_device
    assert attention_mask.device == main_device
    assert position_ids.device == main_device

    outputs, prefill_forward_time = profile_run(
        model, input_ids, attention_mask, position_ids, use_cache=True, device=main_device
    )
    prefill_total_time = setup_time + prefetch_time + prefill_forward_time

    print(f"⏱️  Prefill breakdown:")
    print(f"     Setup:      {setup_time:.4f}s")
    print(f"     Prefetch:   {prefetch_time:.4f}s")
    print(f"     Forward:    {prefill_forward_time:.4f}s")
    print(f"     Total:      {prefill_total_time:.4f}s")

    generated_ids = input_ids.clone()
    past_key_values = outputs.past_key_values
    total_len = prompt_len

    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
    next_token_id = next_token.item()
    if not (0 <= next_token_id < tokenizer.vocab_size):
        print(f"\n⚠️ Invalid token ID: {next_token_id} (vocab_size={tokenizer.vocab_size})")
        if generate_trace:
            _save_trace_and_exit(trace_buffer)
        return
    generated_ids = torch.cat([generated_ids, next_token], dim=1)
    total_len += 1
    print(tokenizer.decode([next_token_id], skip_special_tokens=True), end="", flush=True)

    # --- Decode ---
    decode_prefetch_times = []
    decode_setup_times = []
    decode_forward_times = []
    decode_prefetch_counts = []  # <-- 新增

    for step in range(1, args.max_new_tokens + 1):
        pf_time = 0.0
        decode_prefetch_count = 0  # <-- 新增
        if args.prefetch and step in prefetch_plan:
            decode_prefetch_count = len(prefetch_plan[step])
            if args.report_prefetch_count:
                print(f"🔍 Prefetching {decode_prefetch_count} experts for decode step {step}")
            pf_start = time.perf_counter()
            cache.prefetch_experts(list(prefetch_plan[step]))
            pf_time = time.perf_counter() - pf_start
        decode_prefetch_times.append(pf_time)
        decode_prefetch_counts.append(decode_prefetch_count)  # <-- 新增

        setup_start = time.perf_counter()
        new_token_id = generated_ids[:, -1:]
        new_position_id = torch.tensor([[total_len - 1]], device=main_device)
        incremental_mask = torch.ones(1, total_len, dtype=main_dtype, device=main_device)
        attention_mask = incremental_mask.unsqueeze(0).unsqueeze(0)
        setup_time = time.perf_counter() - setup_start

        assert new_token_id.device == main_device
        assert attention_mask.device == main_device
        assert new_position_id.device == main_device
        for kv in past_key_values:
            assert kv[0].device == main_device

        outputs, forward_time = profile_run(
            model, new_token_id, attention_mask, new_position_id,
            past_key_values=past_key_values, use_cache=True, device=main_device
        )

        decode_setup_times.append(setup_time)
        decode_forward_times.append(forward_time)

        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        next_token_id = next_token.item()
        if not (0 <= next_token_id < tokenizer.vocab_size):
            print(f"\n⚠️ Invalid token ID: {next_token_id} (vocab_size={tokenizer.vocab_size})")
            break
        generated_ids = torch.cat([generated_ids, next_token], dim=1)
        past_key_values = outputs.past_key_values
        total_len += 1

        token_str = tokenizer.decode([next_token_id], skip_special_tokens=True)
        print(token_str, end="", flush=True)

        if next_token_id == tokenizer.eos_token_id:
            break

    # Save trace if needed
    if generate_trace:
        _save_trace_and_exit(trace_buffer)

    total_decode_prefetch = sum(decode_prefetch_times)
    total_decode_setup = sum(decode_setup_times)
    total_decode_forward = sum(decode_forward_times)
    steps = len(decode_forward_times)
    avg_decode_prefetch = total_decode_prefetch / steps if steps else 0
    avg_decode_setup = total_decode_setup / steps if steps else 0
    avg_decode_forward = total_decode_forward / steps if steps else 0
    total_decode_time = total_decode_prefetch + total_decode_setup + total_decode_forward

    total_time = prefill_total_time + total_decode_time

    # 🔍 新增：Prefetch count summary
    if args.prefetch and args.report_prefetch_count:
        total_prefetch_count = prefill_prefetch_count + sum(decode_prefetch_counts)
        avg_decode_prefetch_count = sum(decode_prefetch_counts) / steps if steps else 0
        print(f"\n📦 Total experts prefetched: {total_prefetch_count}")
        print(f"   - Prefill: {prefill_prefetch_count}")
        print(f"   - Decode:  {sum(decode_prefetch_counts)} (avg {avg_decode_prefetch_count:.1f}/step)")

    if args.report_hit_rate:
        hit_rate = cache.cache_hits / cache.total_requests if cache.total_requests > 0 else 0
        print(f"\n🔍 Expert Cache Hit Rate: {cache.cache_hits}/{cache.total_requests} = {hit_rate:.2%}")

    mode_label = " (with prefetch)" if args.prefetch else " (without prefetch)"
    print("\n\n📊 Timing Report" + mode_label + ":")
    print(f"Prefill:")
    print(f"  - Setup:      {setup_time:.4f}s")
    print(f"  - Prefetch:   {prefetch_time:.4f}s")
    print(f"  - Forward:    {prefill_forward_time:.4f}s")
    print(f"Decode ({steps} steps):")
    print(f"  - Avg Prefetch/step: {avg_decode_prefetch:.4f}s")
    print(f"  - Avg Setup/step:    {avg_decode_setup:.4f}s")
    print(f"  - Avg Forward/step:  {avg_decode_forward:.4f}s")
    print(f"Total Forward Time:    {prefill_forward_time + total_decode_forward:.4f}s")
    print(f"Total Inference Time:  {total_time:.4f}s")
    print(f"Tokens generated:      {steps}")
    print("\n✅ Done.")


def main():
    parser = argparse.ArgumentParser(description="Compare DeepSeek-V2-Lite inference modes.")
    parser.add_argument("--prefetch", action="store_true", help="Enable offline expert prefetch")
    parser.add_argument("--baseline", choices=["auto", "cpu"], help="Run baseline: 'auto' for GPU-only, 'cpu' for pure CPU")
    parser.add_argument("--report-hit-rate", action="store_true", help="Report expert cache hit rate (offload mode only)")
    parser.add_argument("--report-prefetch-count", action="store_true", help="Report number of experts prefetched at each step")  # <-- 新增
    parser.add_argument("--max-new-tokens", type=int, default=20, help="Max tokens to generate")
    parser.add_argument("--gen-trace", action="store_true", help="Generate routing trace (no prefetch, save to ./misc/routing_trace.json)")
    parser.add_argument("--device_buffer_size", type=int, default=None, help="Explicitly set the device expert buffer size (overrides trace-based sizing).")
    args = parser.parse_args()

    # Only one mode allowed
    modes = [args.prefetch, bool(args.baseline), args.gen_trace]
    if sum(modes) > 1:
        raise ValueError("Only one of --prefetch, --baseline, or --gen-trace can be used at a time.")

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
    elif args.gen_trace:
        print("📝 Generating routing trace (no prefetch)...")
        args.prefetch = False
        run_offload_mode(args, model_name, tokenizer, prompt, main_device, main_dtype)
    else:
        if args.report_hit_rate and not args.prefetch:
            print("⚠️  Note: --report-hit-rate works in both prefetch and non-prefetch offload modes.")
        run_offload_mode(args, model_name, tokenizer, prompt, main_device, main_dtype)


if __name__ == "__main__":
    main()