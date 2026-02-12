#!/usr/bin/env python3
"""
Speculative Decoding with DeepSeek-V2-Lite.
FINAL CORRECT VERSION:
  - AWQ mode: capture routing from draft model gate hooks
  - Golden mode: use offline trace with correct step indexing  
  - Hit rate reporting with proper timing
"""

import os
import sys
import argparse
import torch
import json
import threading
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from specdec import SpecExecBase, utils
from offloading.offload_model import load_ds_offloaded_model_v4
import engine

device = torch.device("cuda:0")
logger = utils.get_logger()
logger.setLevel("DEBUG")

PROMPT = """[INST] <<SYS>>
You are a helpful, respectful and honest assistant.
<</SYS>>

What is a Dyson Sphere? [\INST]
"""


def patch_awq_model_gate_hooks(model):
    """Hook the gate modules to capture routing - CORRECT FORMAT."""
    logger.info("🔧 Hooking AWQ model gate modules for routing capture...")
    hooked_count = 0
    
    for name, module in model.named_modules():
        if "model.layers" in name and hasattr(module, 'gate') and hasattr(module, 'experts'):
            try:
                lid = int(name.split(".")[2])
                module.layer_id = lid
                
                if not hasattr(module.gate, '_original_forward'):
                    module.gate._original_forward = module.gate.forward
                
                def make_hooked_gate_forward(original_forward, layer_id, parent_module):
                    def hooked_gate_forward(hidden_states, *args, **kwargs):
                        result = original_forward(hidden_states, *args, **kwargs)
                        
                        # DeepSeek-V2 gate returns (topk_indices, topk_weights, router_logits)
                        if isinstance(result, tuple) and len(result) >= 3:
                            topk_indices = result[0]
                        elif isinstance(result, tuple) and len(result) >= 2:
                            topk_indices = result[0]
                        else:
                            num_experts_per_tok = getattr(parent_module, 'num_experts_per_tok', 6)
                            _, topk_indices = torch.topk(result, k=num_experts_per_tok, dim=-1)
                        
                        if hasattr(parent_module, '_capture_routing') and parent_module._capture_routing:
                            try:
                                parent_module._last_routing = topk_indices.cpu().tolist()
                                logger.debug(f"[Layer {layer_id}] Captured routing from gate hook")
                            except Exception as e:
                                logger.warning(f"[Layer {layer_id}] Failed to capture routing: {e}")
                                parent_module._last_routing = None
                        
                        return result
                    return hooked_gate_forward
                
                module.gate.forward = make_hooked_gate_forward(
                    module.gate._original_forward, lid, module
                )
                module._capture_routing = False
                module._last_routing = None
                hooked_count += 1
                
            except (IndexError, ValueError, AttributeError) as e:
                logger.warning(f"Failed to hook gate in layer {name}: {e}")
                continue
    
    logger.info(f"✅ Hooked gate modules in {hooked_count} MoE layers")
    return hooked_count > 0


def enable_routing_capture(model, enable=True):
    captured_count = 0
    for module in model.modules():
        if hasattr(module, '_capture_routing'):
            module._capture_routing = enable
            captured_count += 1
    return captured_count


def collect_routing_trace(model, is_prefill: bool):
    trace = []
    for module in model.modules():
        if hasattr(module, '_last_routing') and module._last_routing is not None:
            if not hasattr(module, 'layer_id'):
                continue
            trace.append({
                "layer_id": module.layer_id,
                "step_type": "prefill" if is_prefill else "decode",
                "topk_idx": module._last_routing
            })
    return trace


def enable_hit_tracking(cache):
    """Enable hit rate tracking on expert cache."""
    if hasattr(cache, '_original_get_experts'):
        return
    
    cache._original_get_experts = cache.get_experts
    cache.hit_stats = {
        'total_requests': 0,
        'cache_hits': 0,
        'layer_hits': {},
    }
    
    def tracked_get_experts(uids):
        current_buffer_set = set(uid for uid in cache.buffer_uids if uid is not None)
        hits = 0
        layer_hits = {}
        
        for uid in uids:
            layer_id, eid = uid
            is_hit = uid in current_buffer_set
            hits += int(is_hit)
            
            if layer_id not in layer_hits:
                layer_hits[layer_id] = {'hits': 0, 'requests': 0}
            layer_hits[layer_id]['requests'] += 1
            layer_hits[layer_id]['hits'] += int(is_hit)
        
        cache.hit_stats['total_requests'] += len(uids)
        cache.hit_stats['cache_hits'] += hits
        
        for lid, stats in layer_hits.items():
            if lid not in cache.hit_stats['layer_hits']:
                cache.hit_stats['layer_hits'][lid] = {'hits': 0, 'requests': 0}
            cache.hit_stats['layer_hits'][lid]['hits'] += stats['hits']
            cache.hit_stats['layer_hits'][lid]['requests'] += stats['requests']
        
        return cache._original_get_experts(uids)
    
    cache.get_experts = tracked_get_experts


class FullFeatureSpecExec(SpecExecBase):
    def __init__(self, *args, 
                 prefetch_mode="none", 
                 golden_trace=None, 
                 report=False, 
                 gen_trace=False, 
                 **kwargs):
        self.prefetch_mode = prefetch_mode
        self.golden_trace = golden_trace
        self.report = report
        self.gen_trace = gen_trace
        super().__init__(*args, **kwargs)
        self.prefetch_thread = None
        self.current_step = 0
        self.target_trace_buffer = []
        self.awq_trace_buffer = []
        self.validation_count = 0
        
        # Assign layer_id to target model MoE layers
        self._assign_layer_ids(self.target_engine.model, "target")
        
        # Patch AWQ model for routing capture
        if self.prefetch_mode == "awq" or self.gen_trace:
            patch_success = patch_awq_model_gate_hooks(self.draft_engine.model)
            if not patch_success:
                logger.error("❌ Failed to hook any AWQ gate modules!")
        
        # Enable hit tracking if reporting
        if self.report:
            cache = self._get_target_cache()
            if cache:
                enable_hit_tracking(cache)
        
        # Prepare golden trace
        if self.prefetch_mode == "golden" and self.golden_trace:
            self.step_experts = self._group_golden_trace_by_step(self.golden_trace)
        else:
            self.step_experts = {}

    def _assign_layer_ids(self, model, model_type="target"):
        assigned_count = 0
        for name, module in model.named_modules():
            if "model.layers" in name and hasattr(module, 'gate') and hasattr(module, 'experts'):
                try:
                    lid = int(name.split(".")[2])
                    module.layer_id = lid
                    assigned_count += 1
                except (IndexError, ValueError):
                    continue
        logger.info(f"Assigned layer_id to {assigned_count} MoE layers in {model_type} model")

    def _group_golden_trace_by_step(self, trace):
        """Convert flat trace into {step_id: set of (layer,expert)} for layers 1-8 ONLY."""
        from collections import defaultdict
        steps = defaultdict(set)
        prefill_events = []
        decode_events = []
        
        for event in trace:
            if event["step_type"] == "prefill":
                prefill_events.append(event)
            else:
                decode_events.append(event)
        
        def add_events_to_step(events, step_id):
            for event in events:
                layer_id = event["layer_id"]
                if 1 <= layer_id <= 8:
                    for token_experts in event["topk_idx"]:
                        for eid in token_experts:
                            steps[step_id].add((layer_id, eid))
        
        # Step 0: prefill
        add_events_to_step(prefill_events, 0)
        
        # Decode steps
        if decode_events:
            num_moe_layers = len(set(e["layer_id"] for e in decode_events))
            assert len(decode_events) % num_moe_layers == 0
            num_steps = len(decode_events) // num_moe_layers
            for step in range(num_steps):
                start = step * num_moe_layers
                step_events = decode_events[start:start + num_moe_layers]
                add_events_to_step(step_events, step + 1)
        
        return dict(steps)

    def _get_target_cache(self):
        for module in self.target_engine.model.modules():
            if hasattr(module, 'expert_cache'):
                return module.expert_cache
        return None

    def _prefetch_experts_async(self, uids):
        """Async prefetch function."""
        if not uids:
            return
            
        cache = self._get_target_cache()
        if cache is None:
            return
            
        def _prefetch_task():
            try:
                cache.prefetch_experts(list(uids))
                if self.report:
                    logger.info(f"✅ Async prefetch completed for {len(uids)} experts")
            except Exception as e:
                logger.warning(f"Prefetch failed: {e}")
                
        self.prefetch_thread = threading.Thread(target=_prefetch_task)
        self.prefetch_thread.start()

    def _prefetch_experts_sync(self, uids):
        """Synchronous prefetch using get_experts."""
        if not uids:
            return
            
        cache = self._get_target_cache()
        if cache is None:
            return
            
        try:
            _ = cache.get_experts(list(uids))
            if self.report:
                logger.info(f"✅ Prefetched {len(uids)} experts")
        except Exception as e:
            logger.warning(f"Prefetch failed: {e}")

    def grow_tree(self, **kwargs):
        logger.info("🌱 Starting grow_tree...")
        
        # Handle AWQ routing capture
        if self.prefetch_mode == "awq" or self.gen_trace:
            enable_routing_capture(self.draft_engine.model, enable=True)
            for m in self.draft_engine.model.modules():
                if hasattr(m, '_last_routing'):
                    m._last_routing = None
        
        # Handle prefetching based on mode
        if self.prefetch_mode == "golden":
            # GOLDEN: prefetch the correct step (current_step)
            next_step = self.current_step
            if next_step in self.step_experts:
                uids = self.step_experts[next_step]
                logger.info(f"🚀 Launching async prefetch for golden trace step {next_step}")
                self._prefetch_experts_async(uids)
        
        # Run original grow_tree
        stats = super().grow_tree(**kwargs)
        logger.info("🌱 Completed grow_tree")
        
        # Handle AWQ routing collection and prefetching
        if self.prefetch_mode == "awq" or self.gen_trace:
            awq_routing = collect_routing_trace(self.draft_engine.model, is_prefill=False)
            
            # Collect tracing
            if self.gen_trace:
                self.awq_trace_buffer.extend(awq_routing)
                logger.info(f"✅ Collected {len(awq_routing)} AWQ routing events")
            
            # Handle AWQ prefetching
            if self.prefetch_mode == "awq":
                uids = set()
                for event in awq_routing:
                    layer_id = event["layer_id"]
                    if 1 <= layer_id <= 8:
                        for token_experts in event["topk_idx"]:
                            for eid in token_experts:
                                uids.add((layer_id, eid))
                if uids:
                    logger.info(f"📤 Prefetching {len(uids)} experts based on AWQ routing")
                    self._prefetch_experts_sync(uids)
                else:
                    logger.warning("📤 No AWQ routing for prefetch")
            
            enable_routing_capture(self.draft_engine.model, enable=False)
        
        # Wait for async prefetch to complete (for golden mode)
        if self.prefetch_thread is not None:
            self.prefetch_thread.join()
            self.prefetch_thread = None
            logger.info("📥 Prefetch completed")
        
        return stats

    def validate_tree(self, **kwargs):
        logger.info(f"🎯 Starting validate_tree (step {self.current_step})...")
        
        # Handle target model tracing
        if self.gen_trace:
            self.validation_count += 1
            is_prefill = (self.validation_count == 1)
            enable_routing_capture(self.target_engine.model, enable=True)
            for m in self.target_engine.model.modules():
                if hasattr(m, '_last_routing'):
                    m._last_routing = None
        
        result = super().validate_tree(**kwargs)
        logger.info("🎯 Completed validate_tree")
        
        # Collect target routing trace
        if self.gen_trace:
            target_routing = collect_routing_trace(self.target_engine.model, is_prefill=is_prefill)
            self.target_trace_buffer.extend(target_routing)
            enable_routing_capture(self.target_engine.model, enable=False)
        
        # Report hit rates
        if self.report:
            cache = self._get_target_cache()
            if cache and hasattr(cache, 'hit_stats'):
                stats = cache.hit_stats
                total_requests = stats['total_requests']
                total_hits = stats['cache_hits']
                overall_hit_rate = total_hits / total_requests if total_requests > 0 else 0
                
                logger.info(f"\n📊 HIT RATE REPORT (after validation):")
                logger.info(f"   Overall: {total_hits}/{total_requests} = {overall_hit_rate:.2%}")
                
                layer_hit_rates = []
                for lid in range(1, 9):
                    if lid in stats['layer_hits']:
                        layer_stats = stats['layer_hits'][lid]
                        layer_hit_rate = layer_stats['hits'] / layer_stats['requests']
                        layer_hit_rates.append(layer_hit_rate)
                        logger.info(f"   Layer {lid}: {layer_stats['hits']}/{layer_stats['requests']} = {layer_hit_rate:.2%}")
                    else:
                        logger.info(f"   Layer {lid}: No requests")
                
                if layer_hit_rates:
                    avg_layer_hit = sum(layer_hit_rates) / len(layer_hit_rates)
                    logger.info(f"   Avg layers 1-8: {avg_layer_hit:.2%}")
        
        self.current_step += 1
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--tree_max_len", type=int, default=4096)
    parser.add_argument("--prefetch", choices=["awq", "golden"], 
                        help="Prefetch strategy: 'awq' for online, 'golden' for offline")
    parser.add_argument("--golden-trace", 
                        help="Path to golden routing trace (required for --prefetch golden)")
    parser.add_argument("--report", action="store_true", 
                        help="Report prefetch and hit rate statistics")
    parser.add_argument("--gen-trace", action="store_true", 
                        help="Generate both AWQ and full model routing traces")
    args = parser.parse_args()

    if args.prefetch == "golden" and not args.golden_trace:
        parser.error("--golden-trace is required when --prefetch golden")

    # DRAFT_MODEL = "TechxGenus/DeepSeek-V2-Lite-AWQ"
    # TARGET_MODEL = "deepseek-ai/DeepSeek-V2-Lite"
    # TARGET_MODEL = "TechxGenus/DeepSeek-V2-Lite-AWQ"
    DRAFT_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    TARGET_MODEL = "meta-llama/Llama-2-7b-chat-hf"

    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info(f"Loading draft model: {DRAFT_MODEL}")
    draft_model = AutoModelForCausalLM.from_pretrained(
        DRAFT_MODEL,
        torch_dtype=torch.float16,
        device_map={"": "cuda:0"},
        trust_remote_code=True,
    )
    draft_engine = engine.EngineRegular(draft_model, max_len=args.tree_max_len)

    buffer_size = 512 if args.prefetch or args.gen_trace else 64
    
    logger.info(f"Loading target model: {TARGET_MODEL} (buffer_size={buffer_size})")
    if TARGET_MODEL == "meta-llama/Llama-2-7b-chat-hf": # no need offload
        target_model = AutoModelForCausalLM.from_pretrained(
            TARGET_MODEL,
            torch_dtype=torch.float16,
            device_map={"": "cuda:0"},
            trust_remote_code=True,
        )
    else:
        target_model = load_ds_offloaded_model_v4(
            model_name="deepseek-ai/DeepSeek-V2-Lite",
            device_buffer_size=buffer_size,
            main_device=torch.device("cuda:0"),
        )
    target_engine = engine.EngineRegular(target_model, max_len=4096)

    golden_trace = None
    if args.prefetch == "golden":
        logger.info(f"🎯 Loading golden trace from: {args.golden_trace}")
        with open(args.golden_trace, 'r') as f:
            golden_trace = json.load(f)

    spec_decoder = FullFeatureSpecExec(
        draft_engine=draft_engine,
        target_engine=target_engine,
        tokenizer=tokenizer,
        prefetch_mode=args.prefetch or "none",
        golden_trace=golden_trace,
        report=args.report,
        gen_trace=args.gen_trace,
    )

    mode_str = f"with {args.prefetch.upper()} prefetch" if args.prefetch else "without prefetch"
    logger.info(f"Starting speculative decoding {mode_str}...")
    
    _ = spec_decoder.generate(
        prompt=PROMPT,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        verbose_output=args.verbose,
        max_budget=4,
        max_beam_len=8,
        max_n_beams=32,
        max_branch_width=16,
        min_log_prob=-15.0,
        decay_factor=0.95,
        temperature=1.0,
        top_p=1.0,
    )
# {"msg_type": "exp", "max_n_beams": 128, "max_beam_len": 32, "min_log_prob": null, "max_budget": 1, "max_branch_width": 32, "gen_rate": 1.8, "gen_rate_micro": 1.79, "gen_speed": 3.34, "gen_speed_micro": 3.298, "t0": 0.3255, "t1": 0.2184, "input_0": 1.0, "input_1": 2.0, "tree_size": 1.0, "tree_w": 1.0, "tree_h": 1.0, "prompt_len": 488.0, "min_CLP": -1.26, "mem_use": 17.1, "exp_time": 125.35}

    generated_ids = spec_decoder.prefix_tokens[spec_decoder.original_num_tokens:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print("\n" + "=" * 80)
    print("✅ Generated Answer:")
    print(generated_text)
    print("=" * 80)

    s = spec_decoder.summary
    print("\n📊 Performance Summary:")
    print(f"  Tokens generated: {s['new_tokens']}")
    print(f"  Iterations:       {s['iters']}")
    print(f"  Gen rate:         {s['gen_rate']} tokens/iter")
    print(f"  Speed:            {s['speed']} tokens/sec")
    print(f"  Avg tree size:    {s['tree_size']}")
    print(f"  VRAM used:        {s['mem_use']} GB")

    # Save traces if requested
    if args.gen_trace:
        os.makedirs("./misc", exist_ok=True)
        
        target_trace_path = "./misc/specdec_routing_trace.json"
        with open(target_trace_path, 'w') as f:
            json.dump(spec_decoder.target_trace_buffer, f, indent=2)
        print(f"\n✅ Target model routing trace saved to {target_trace_path}")
        
        awq_trace_path = "./misc/specdec_awq_routing_trace.json"
        with open(awq_trace_path, 'w') as f:
            json.dump(spec_decoder.awq_trace_buffer, f, indent=2)
        print(f"✅ AWQ draft model routing trace saved to {awq_trace_path}")

    # Final hit rate summary
    if args.report:
        cache = spec_decoder._get_target_cache()
        if cache and hasattr(cache, 'hit_stats'):
            final_stats = cache.hit_stats
            total_requests = final_stats['total_requests']
            total_hits = final_stats['cache_hits']
            final_hit_rate = total_hits / total_requests if total_requests > 0 else 0
            
            print("\n" + "="*60)
            print("FINAL HIT RATE SUMMARY:")
            print(f"Total expert requests: {total_requests}")
            print(f"Total cache hits: {total_hits}")
            print(f"Overall hit rate: {final_hit_rate:.2%}")
            
            layer_hits_1_8 = 0
            layer_requests_1_8 = 0
            for lid in range(1, 9):
                if lid in final_stats['layer_hits']:
                    layer_hits_1_8 += final_stats['layer_hits'][lid]['hits']
                    layer_requests_1_8 += final_stats['layer_hits'][lid]['requests']
            
            if layer_requests_1_8 > 0:
                hit_rate_1_8 = layer_hits_1_8 / layer_requests_1_8
                print(f"Layers 1-8 hit rate: {hit_rate_1_8:.2%} ({layer_hits_1_8}/{layer_requests_1_8})")
            print("="*60)


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    main()