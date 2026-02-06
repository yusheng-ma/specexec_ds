#!/usr/bin/env python3
"""
Compute expert sparsity ratio per step:
    (unique experts used in step) / (total possible experts = num_layers * num_experts_per_layer)
"""

import json
import argparse
import os
from collections import defaultdict


def load_trace(trace_path: str):
    with open(trace_path, 'r') as f:
        return json.load(f)


def group_events_by_step(trace):
    prefill_events = []
    decode_events = []
    for event in trace:
        if event["step_type"] == "prefill":
            prefill_events.append(event)
        else:
            decode_events.append(event)
    
    # Get total number of MoE layers from decode events (or prefill if no decode)
    all_events = decode_events or prefill_events
    moe_layer_ids = sorted(set(e["layer_id"] for e in all_events))
    num_moe_layers = len(moe_layer_ids)
    
    step_groups = {0: prefill_events}
    
    if decode_events:
        assert len(decode_events) % num_moe_layers == 0, \
            f"Decode events not divisible by {num_moe_layers} layers!"
        num_steps = len(decode_events) // num_moe_layers
        for step in range(num_steps):
            start = step * num_moe_layers
            step_groups[step + 1] = decode_events[start:start + num_moe_layers]
    
    return step_groups, num_moe_layers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", default="./misc/specdec_routing_trace.json")
    parser.add_argument("--num-experts-per-layer", type=int, default=64,
                        help="Number of experts per MoE layer (default: 64 for DeepSeek-V2)")
    args = parser.parse_args()

    if not os.path.exists(args.trace):
        print(f"❌ Trace file not found: {args.trace}")
        return

    trace = load_trace(args.trace)
    step_groups, num_moe_layers = group_events_by_step(trace)
    total_possible_experts = num_moe_layers * args.num_experts_per_layer

    print("=" * 70)
    print(f"EXPERT SPARSITY ANALYSIS")
    print(f"Total possible experts: {num_moe_layers} layers × {args.num_experts_per_layer} = {total_possible_experts}")
    print("=" * 70)

    total_unique_all_steps = set()

    for step_id in sorted(step_groups.keys()):
        events = step_groups[step_id]
        if not events:
            continue
        
        unique_experts_this_step = set()
        for event in events:
            layer_id = event["layer_id"]
            topk_idx = event["topk_idx"]  # list of lists
            for token_experts in topk_idx:
                for eid in token_experts:
                    unique_experts_this_step.add((layer_id, eid))
        
        num_unique = len(unique_experts_this_step)
        sparsity_ratio = num_unique / total_possible_experts
        step_type = "prefill" if step_id == 0 else "decode"
        
        print(f"Step {step_id:2d} ({step_type:7s}): "
              f"{num_unique:3d} / {total_possible_experts} = {sparsity_ratio:.2%}")
        
        total_unique_all_steps.update(unique_experts_this_step)

    # Overall stats
    overall_unique = len(total_unique_all_steps)
    overall_ratio = overall_unique / total_possible_experts
    print("-" * 70)
    print(f"OVERALL (all steps): {overall_unique} / {total_possible_experts} = {overall_ratio:.2%}")


if __name__ == "__main__":
    main()