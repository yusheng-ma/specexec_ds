#!/usr/bin/env python3
"""
Speculative Decoding with DeepSeek-V2-Lite.
Features:
  - Offline prefetch from golden trace (ONLY layers 1-8)
  - OVERLAP: Draft computation (grow_tree) + Prefetch I/O
  - Buffer size = 512 (exactly 8 layers × 64 experts)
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
logger.setLevel("INFO")

PROMPT = """[INST] <<SYS>>
You are a helpful, respectful and honest assistant.
<</SYS>>

What is a Dyson Sphere? [\INST]
"""


class OverlapSpecExec(SpecExecBase):
    def __init__(self, *args, golden_trace=None, **kwargs):
        self.golden_trace = golden_trace
        super().__init__(*args, **kwargs)
        self.prefetch_thread = None
        self.current_step = 0
        
        if self.golden_trace:
            self.step_experts = self._group_trace_by_step(self.golden_trace)
        else:
            self.step_experts = {}

    def _group_trace_by_step(self, trace):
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
                # ONLY PREFETCH LAYERS 1-8 TO FIT 512 BUFFER
                if 1 <= layer_id <= 8:
                    for token_experts in event["topk_idx"]:
                        for eid in token_experts:
                            steps[step_id].add((layer_id, eid))
        
        # Step 0: prefill
        add_events_to_step(prefill_events, 0)
        
        # Decode steps
        if decode_events:
            num_moe_layers = len(set(e["layer_id"] for e in decode_events))
            assert len(decode_events) % num_moe_layers == 0, \
                f"Decode events not divisible by {num_moe_layers} layers!"
            num_steps = len(decode_events) // num_moe_layers
            for step in range(num_steps):
                start = step * num_moe_layers
                step_events = decode_events[start:start + num_moe_layers]
                add_events_to_step(step_events, step + 1)
        
        return dict(steps)

    def _get_cache(self):
        for module in self.target_engine.model.modules():
            if hasattr(module, 'expert_cache'):
                return module.expert_cache
        return None

    def _prefetch_step_async(self, step_id):
        """Async prefetch function (layers 1-8 only)."""
        if step_id not in self.step_experts:
            return
        
        uids = list(self.step_experts[step_id])
        # Safety check: should never exceed 512
        if len(uids) > 512:
            logger.warning(f"Step {step_id} has {len(uids)} experts (>512), skipping")
            return
            
        cache = self._get_cache()
        if cache is None:
            return
            
        try:
            cache.prefetch_experts(uids)
            logger.debug(f"✅ Async prefetch completed for step {step_id} ({len(uids)} experts)")
        except Exception as e:
            logger.warning(f"Prefetch failed for step {step_id}: {e}")

    def grow_tree(self, **kwargs):
        # Launch async prefetch for NEXT step BEFORE growing tree
        next_step = self.current_step + 1
        if self.golden_trace and next_step in self.step_experts:
            logger.info(f"🚀 Launching async prefetch for step {next_step} (layers 1-8 only)")
            self.prefetch_thread = threading.Thread(
                target=self._prefetch_step_async,
                args=(next_step,)
            )
            self.prefetch_thread.start()
        
        # Run draft computation (overlaps with prefetch I/O!)
        stats = super().grow_tree(**kwargs)
        
        # Wait for prefetch to complete before validation
        if self.prefetch_thread is not None:
            self.prefetch_thread.join()
            self.prefetch_thread = None
            logger.info(f"📥 Prefetch for step {next_step} completed")
        
        return stats

    def validate_tree(self, **kwargs):
        result = super().validate_tree(**kwargs)
        self.current_step += 1
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--tree_max_len", type=int, default=4096)
    parser.add_argument("--golden-trace", help="Path to golden routing trace for offline prefetch (layers 1-8 only)")
    args = parser.parse_args()

    DRAFT_MODEL = "TechxGenus/DeepSeek-V2-Lite-AWQ"
    TARGET_MODEL = "deepseek-ai/DeepSeek-V2-Lite"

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

    logger.info(f"Loading target model: {TARGET_MODEL}")
    target_model = load_ds_offloaded_model_v4(
        model_name="deepseek-ai/DeepSeek-V2-Lite",
        device_buffer_size=512,  # Exactly 8 layers × 64 experts
        main_device=torch.device("cuda:0"),
    )
    target_engine = engine.EngineRegular(target_model, max_len=4096)

    # Load golden trace if provided
    golden_trace = None
    if args.golden_trace:
        logger.info(f"🎯 Loading golden trace from: {args.golden_trace}")
        with open(args.golden_trace, 'r') as f:
            golden_trace = json.load(f)

    # Create decoder with overlap capability
    spec_decoder = OverlapSpecExec(
        draft_engine=draft_engine,
        target_engine=target_engine,
        tokenizer=tokenizer,
        golden_trace=golden_trace,
    )

    logger.info("Starting speculative decoding with I/O overlap (layers 1-8 prefetch)...")
    _ = spec_decoder.generate(
        prompt=PROMPT,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        verbose_output=args.verbose,
        max_budget=64,
        max_beam_len=8,
        max_n_beams=32,
        max_branch_width=16,
        min_log_prob=-15.0,
        decay_factor=0.95,
        temperature=1.0,
        top_p=1.0,
    )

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


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    main()