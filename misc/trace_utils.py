# misc/trace_utils.py
import json
from collections import defaultdict
from typing import Dict, Set, Tuple

ModuleUID = Tuple[int, int]  # (layer_id, expert_id)

def build_prefetch_plan(trace_path: str) -> Dict[int, Set[ModuleUID]]:
    """
    Parse routing trace and build a prefetch plan:
    - Step 0: prefill
    - Step 1, 2, ...: decode steps
    """
    with open(trace_path, 'r') as f:
        trace = json.load(f)
    
    plan = defaultdict(set)
    prefill_done = False
    decode_step = 0

    for event in trace:
        layer_id = event["layer_id"]
        step_type = event["step_type"]
        topk_idx = event["topk_idx"]  # List[List[int]]

        if step_type == "prefill":
            if not prefill_done:
                for token_experts in topk_idx:
                    for eid in token_experts:
                        plan[0].add((layer_id, eid))
                prefill_done = True
        else:  # decode
            for token_experts in topk_idx:
                for eid in token_experts:
                    plan[1 + decode_step].add((layer_id, eid))
            decode_step += 1

    return {step: experts for step, experts in plan.items()}