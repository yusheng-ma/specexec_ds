#!/usr/bin/env python3
"""
Analyze routing trace from speculative decoding or offload runs.

Input: ./misc/specdec_routing_trace.json or ./misc/routing_trace.json
Output: Per-step, per-layer expert usage statistics.
"""

import json
import argparse
import os
from collections import defaultdict, OrderedDict
from typing import List, Dict, Any


def load_trace(trace_path: str) -> List[Dict[str, Any]]:
    with open(trace_path, 'r') as f:
        return json.load(f)


def group_events_by_step(trace: List[Dict[str, Any]]) -> Dict[int, List[Dict]]:
    """
    Group events into steps:
      - Step 0: prefill (all "prefill" events)
      - Step 1, 2, ...: decode steps (grouped by order)
    """
    prefill_events = []
    decode_events = []
    
    for event in trace:
        if event["step_type"] == "prefill":
            prefill_events.append(event)
        else:  # "decode"
            decode_events.append(event)
    
    # Group decode events by layer order
    # Assume layers appear in fixed order per step (e.g., 1 to 26)
    num_moe_layers = len(set(e["layer_id"] for e in decode_events)) if decode_events else 0
    step_groups = {0: prefill_events}
    
    if decode_events:
        assert len(decode_events) % num_moe_layers == 0, \
            f"Decode events ({len(decode_events)}) not divisible by {num_moe_layers} layers!"
        num_steps = len(decode_events) // num_moe_layers
        for step in range(num_steps):
            start = step * num_moe_layers
            end = start + num_moe_layers
            step_groups[step + 1] = decode_events[start:end]
    
    return step_groups


def analyze_step(step_id: int, events: List[Dict]) -> Dict:
    """Analyze one step (prefill or decode)."""
    layer_experts = {}
    total_tokens = 0
    all_experts = set()
    
    for event in events:
        layer_id = event["layer_id"]
        topk_idx = event["topk_idx"]  # list of lists
        num_tokens = len(topk_idx)
        unique_experts = set(eid for token in topk_idx for eid in token)
        
        layer_experts[layer_id] = {
            "num_tokens": num_tokens,
            "num_unique_experts": len(unique_experts),
            "unique_experts": sorted(unique_experts),
        }
        total_tokens += num_tokens
        all_experts.update((layer_id, eid) for eid in unique_experts)
    
    return {
        "step_id": step_id,
        "step_type": "prefill" if step_id == 0 else "decode",
        "total_tokens": total_tokens,
        "total_unique_expert_invocations": len(all_experts),
        "layers": layer_experts,
    }


def print_analysis(analysis: Dict[int, Dict]):
    """Pretty-print analysis results."""
    print("=" * 80)
    print("EXPERT USAGE ANALYSIS")
    print("=" * 80)
    
    for step_id in sorted(analysis.keys()):
        step = analysis[step_id]
        print(f"\n🔹 STEP {step_id} ({step['step_type']})")
        print(f"   Total tokens: {step['total_tokens']}")
        print(f"   Unique (layer,expert) pairs: {step['total_unique_expert_invocations']}")
        print("   Per-layer breakdown:")
        
        for layer_id in sorted(step["layers"].keys()):
            layer = step["layers"][layer_id]
            print(f"     Layer {layer_id:2d}: {layer['num_tokens']:2d} tokens → "
                  f"{layer['num_unique_experts']:2d} experts {layer['unique_experts']}")


def export_csv(analysis: Dict[int, Dict], output_path: str):
    """Export per-step, per-layer stats to CSV."""
    import csv
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "step_id", "step_type", "layer_id",
            "num_tokens", "num_unique_experts", "unique_experts"
        ])
        for step_id in sorted(analysis.keys()):
            step = analysis[step_id]
            for layer_id in sorted(step["layers"].keys()):
                layer = step["layers"][layer_id]
                writer.writerow([
                    step_id,
                    step["step_type"],
                    layer_id,
                    layer["num_tokens"],
                    layer["num_unique_experts"],
                    " ".join(map(str, layer["unique_experts"]))
                ])
    print(f"\n✅ CSV exported to: {output_path}")


def plot_heatmap(analysis: Dict[int, Dict], output_path: str):
    """Generate expert usage heatmap (optional, requires matplotlib)."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("⚠️ matplotlib not installed. Skipping heatmap.")
        return

    # Collect all layer IDs and expert IDs
    all_layer_ids = sorted({lid for step in analysis.values() for lid in step["layers"]})
    all_expert_ids = set()
    for step in analysis.values():
        for layer in step["layers"].values():
            all_expert_ids.update(layer["unique_experts"])
    all_expert_ids = sorted(all_expert_ids)

    # Create usage matrix: [steps x layers x experts] → too big, so do [steps x (layer,expert)]
    step_ids = sorted(analysis.keys())
    usage_data = []
    labels = []

    for step_id in step_ids:
        step = analysis[step_id]
        step_usage = {}
        for layer_id in all_layer_ids:
            if layer_id in step["layers"]:
                for eid in all_expert_ids:
                    key = (layer_id, eid)
                    used = eid in step["layers"][layer_id]["unique_experts"]
                    step_usage[key] = 1 if used else 0
            else:
                for eid in all_expert_ids:
                    step_usage[(layer_id, eid)] = 0
        usage_data.append([step_usage[(lid, eid)] for lid in all_layer_ids for eid in all_expert_ids])
        labels.append(f"Step {step_id}")

    # Plot
    fig, ax = plt.subplots(figsize=(12, len(step_ids) * 0.5))
    im = ax.imshow(usage_data, cmap="Blues", aspect="auto")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("(Layer, Expert) Pairs")
    ax.set_title("Expert Usage Heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"✅ Heatmap saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze MoE routing trace.")
    parser.add_argument("--trace", default="./misc/specdec_routing_trace.json",
                        help="Path to routing trace JSON file")
    parser.add_argument("--csv", help="Export analysis to CSV")
    parser.add_argument("--heatmap", help="Save heatmap plot (requires matplotlib)")
    args = parser.parse_args()

    if not os.path.exists(args.trace):
        print(f"❌ Trace file not found: {args.trace}")
        return

    print(f"📂 Loading trace from: {args.trace}")
    trace = load_trace(args.trace)
    print(f"📊 Loaded {len(trace)} routing events")

    step_groups = group_events_by_step(trace)
    analysis = {step_id: analyze_step(step_id, events) for step_id, events in step_groups.items()}

    print_analysis(analysis)

    if args.csv:
        export_csv(analysis, args.csv)
    
    if args.heatmap:
        plot_heatmap(analysis, args.heatmap)


if __name__ == "__main__":
    main()